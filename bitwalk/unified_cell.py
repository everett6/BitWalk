"""Unified Recurrent Transformer cell combining a Transformer micro-stack with BitWalk discrete/continuous registers.

Implements Prototype 1 (Design D: ``prelude + K * [middle_stack + UnifiedBitWalkCell] + coda``) and the standalone
``UnifiedBitWalkCell`` with:
- Separated continuous scratchpad ``C`` (m_c slots, gated RMSNorm residual) and discrete registers ``B`` (m_b int64 words,
  exact RoPE embedding + scale-guarded hard STE).
- Strict prefix-causal workspace scoping:
    * Topology 2 (``chunk_size=1``): position ``i`` attends strictly to ``M[:, :i+1]``.
    * Topology 6 (``chunk_size=C > 1``): chunk ``c`` attends strictly to prior chunks ``M[:, :c*C]`` (zero future leak,
      ~4-5x cheaper workspace compute at ``C=16..64``).
- Zero-initialized residual write-back ``alpha = tanh(g_out)`` (exact pretrained identity at ``K=1, g_out=0``).
- Built-in causal intervention flags (disable/swap discrete or continuous streams, disable T->W or W->T).
- Stage B anti-collapse losses (margin guard, full-width tanh decorrelation, scale-invariant alignment),
  Stage D PonderNet+Ouro halting loss, and exact chunked FP32 cross-entropy.

Strictly independent of Version 2 and existing ``SemanticCodec`` experiments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask

from .codec import HALT, RoPEBitWalkCodec, after_halt
from .fsq_language import BITS
from .unified_kernels import (
    fused_bit_margin_loss,
    fused_gated_residual_rmsnorm,
    fused_online_ce_sum,
    fused_online_ce_vec,
    fused_rmsnorm,
    fused_scaled_rope_embed,
    fused_scaled_ste_bitpack,
    rotation_ste_bitpack,
)

CellMode = Literal["hybrid", "continuous", "discrete"]
QuantMode = Literal["ste", "rotation"]


class RMSNorm(nn.Module):
    """Per-token RMSNorm accumulated in FP32 (strictly causal: zero cross-position statistics)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: Tensor) -> Tensor:
        return fused_rmsnorm(x, self.weight, self.eps)


class Interventions(dict):
    """Causal intervention flags for auditing whether each stream is actually used.

    Supported bool keys: ``disable_disc``, ``swap_disc``, ``randomize_disc``, ``disable_cont``, ``swap_cont``,
    ``disable_t2w``, ``disable_w2t``.
    """


class WorkspaceState(tuple):
    """Lightweight immutable tuple ``(C, B_codes)`` carrying continuous and discrete workspace states."""


@dataclass
class CellStepOutput:
    """Outputs and diagnostics from one ``UnifiedBitWalkCell`` iteration."""

    H: Tensor  # (B, n, d_llm)
    C: Tensor  # (B, n_ws, m_c, d_w) or (B, 0, d_w)
    B_codes: Tensor  # (B, n_ws, m_b) int64
    B_bits: Tensor | None  # (B, n_ws, m_b, 64) float with STE grads, or None
    z_logits: Tensor | None  # (B, n_ws, m_b, 64) FP32 pre-quant logits, or None
    p_halt: Tensor  # (B,) per-sequence halt probability in (0, 1)
    M_full: Tensor  # (B, L_seen, d_w) cached workspace memory for future decode tokens
    mem_kv: tuple[Tensor | None, Tensor | None, Tensor | None] = (None, None, None)


class _CrossStreamBlock(nn.Module):
    """Self-attention over slots/registers + optional cross-stream read + SwiGLU-free GELU MLP."""

    def __init__(self, d: int, heads: int, has_ctx: bool):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.norm_own = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out_own = nn.Linear(d, d, bias=False)
        self.has_ctx = has_ctx
        if has_ctx:
            self.norm_q = RMSNorm(d)
            self.norm_ctx = RMSNorm(d)
            self.q_ctx = nn.Linear(d, d, bias=False)
            self.kv_ctx = nn.Linear(d, 2 * d, bias=False)
            self.out_ctx = nn.Linear(d, d, bias=False)
        self.norm_mlp = RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def _attn(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        bsz, lq, _ = q.shape
        lk = k.shape[1]
        qh = q.view(bsz, lq, self.heads, self.dh).transpose(1, 2)
        kh = k.view(bsz, lk, self.heads, self.dh).transpose(1, 2)
        vh = v.view(bsz, lk, self.heads, self.dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(qh, kh, vh)
        return y.transpose(1, 2).reshape(bsz, lq, -1)

    def forward(self, x: Tensor, ctx: Tensor | None = None) -> Tensor:
        # x: (N, m, d), ctx: (N, m_ctx, d)
        q, k, v = self.qkv(self.norm_own(x)).chunk(3, dim=-1)
        x = x + self.out_own(self._attn(q, k, v))
        if self.has_ctx and ctx is not None and ctx.shape[1] > 0:
            qc = self.q_ctx(self.norm_q(x))
            kc, vc = self.kv_ctx(self.norm_ctx(ctx)).chunk(2, dim=-1)
            x = x + self.out_ctx(self._attn(qc, kc, vc))
        return x + self.mlp(self.norm_mlp(x))


def _project_valid(codes: Tensor, bits: Tensor, codec: RoPEBitWalkCodec, project_fn: Callable | None) -> tuple[Tensor, Tensor]:
    """Optional validity retraction ``Pi_B`` (Theorem 2). Unconstrained int64 uses identity."""
    if project_fn is not None:
        return project_fn(codes, bits, codec)
    if codec.halt:
        sym = codec.unpack_int64(codes)
        mask = after_halt(sym)
        clean_codes = codec.pack_int64(sym.masked_fill(mask, HALT))
        # Keep STE gradient path intact on bits matching the projected code.
        clean_sym = codec.unpack_int64(clean_codes)
        low = (clean_sym & 1).float()
        high = ((clean_sym >> 1) & 1).float()
        hard = torch.stack([low, high], dim=-1).flatten(-2).to(bits.dtype)
        return clean_codes, hard + (bits - bits.detach())
    return codes, bits


class UnifiedBitWalkCell(nn.Module):
    """Single time-homogeneous BitWalk workspace exchange + two-stream transition cell.

    Strictly causal under both:
    - ``chunk_size = 1`` (Topology 2: position ``i`` reads ``M[:, :i+1]``).
    - ``chunk_size = C > 1`` (Topology 6: chunk ``c`` reads strictly prior chunks ``M[:, :c*C]``).

    Zero-initialized output gate ``alpha = tanh(g_out)`` preserves the wrapped Transformer exactly at step 0.
    """

    def __init__(
        self,
        d_llm: int,
        d_w: int = 256,
        heads: int = 8,
        m_b: int = 4,
        m_c: int = 4,
        d_code: int = 256,
        mode: CellMode = "hybrid",
        chunk_size: int = 1,
        halt_codec: bool = False,
        logit_scale: float = 3.0,
        project_fn: Callable | None = None,
        quant_mode: QuantMode = "ste",
        use_step_emb: bool = False,
        max_steps: int = 32,
    ):
        super().__init__()
        if mode not in ("hybrid", "continuous", "discrete"):
            raise ValueError(f"Unknown mode {mode!r}")
        if quant_mode not in ("ste", "rotation"):
            raise ValueError(f"Unknown quant_mode {quant_mode!r}")
        if d_w % heads:
            raise ValueError(f"d_w ({d_w}) must be divisible by heads ({heads})")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.d_llm, self.d_w, self.heads = d_llm, d_w, heads
        self.exch_heads = math.gcd(d_llm, heads) or 1
        while d_llm % self.exch_heads:
            self.exch_heads -= 1
        self.dh_w = d_w // heads
        self.dh_llm = d_llm // self.exch_heads
        self.mode, self.chunk_size, self.d_code, self.logit_scale = mode, chunk_size, d_code, logit_scale
        self.project_fn = project_fn
        self.quant_mode = quant_mode
        self.use_step_emb = use_step_emb
        self.max_steps = max_steps

        # Arm C splits m_b+m_c into two pure-continuous streams with matched blocks/FLOPs (no Q, no RoPE).
        # Arm D uses m_b discrete int64 + m_c continuous. Pure discrete uses m_b+m_c discrete.
        if mode == "continuous":
            self.m_b, self.m_c = 0, m_b + m_c
            self.c_split = m_b
        elif mode == "discrete":
            self.m_b, self.m_c = m_b + m_c, 0
            self.c_split = 0
        else:
            self.m_b, self.m_c = m_b, m_c
            self.c_split = 0

        # T -> W memory projection (re-anchors H0 every iteration, no raw-word Contrast shortcut!).
        self.norm_h = RMSNorm(d_llm)
        self.norm_h0 = RMSNorm(d_llm)
        self.W_M = nn.Linear(d_llm, d_w, bias=False)
        self.W_M0 = nn.Linear(d_llm, d_w, bias=False)

        # Separated T -> W cross-attention projections (reads causal prefix of M).
        if self.m_b > 0:
            self.codec = RoPEBitWalkCodec(d_code, BITS // 2, mode="exact", halt=halt_codec)
            self.W_r = nn.Linear(d_code, d_w, bias=False)
            self.E_reg = nn.Parameter(torch.randn(self.m_b, d_w) * 0.02)
            self.norm_d_in = RMSNorm(d_w)
            self.q_d_mem = nn.Linear(d_w, d_w, bias=False)
            self.kv_d_mem = nn.Linear(d_w, 2 * d_w, bias=False)
            self.o_d_mem = nn.Linear(d_w, d_w, bias=False)
            self.block_disc = _CrossStreamBlock(d_w, heads, has_ctx=(self.m_c > 0))
            self.norm_q = RMSNorm(d_w)
            self.W_q = nn.Linear(d_w, BITS)
            self.disc_to_ws = nn.Linear(d_code, d_w, bias=False)
        else:
            self.codec = None

        if self.m_c > 0:
            self.E_slot = nn.Parameter(torch.randn(self.m_c, d_w) * 0.02)
            self.norm_c_in = RMSNorm(d_w)
            self.q_c_mem = nn.Linear(d_w, d_w, bias=False)
            self.kv_c_mem = nn.Linear(d_w, 2 * d_w, bias=False)
            self.o_c_mem = nn.Linear(d_w, d_w, bias=False)
            self.block_cont = _CrossStreamBlock(d_w, heads, has_ctx=(self.m_b > 0 or self.c_split > 0))
            if self.c_split > 0:
                # Matched twin stream for Arm C so params & FLOPs match Arm D within <1% (pure continuous).
                self.norm_ca_in = RMSNorm(d_w)
                self.q_ca_mem = nn.Linear(d_w, d_w, bias=False)
                self.kv_ca_mem = nn.Linear(d_w, 2 * d_w, bias=False)
                self.o_ca_mem = nn.Linear(d_w, d_w, bias=False)
                self.block_cont_aux = _CrossStreamBlock(d_w, heads, has_ctx=True)
                self.c_aux_in = nn.Linear(d_w, d_w, bias=False)
                self.c_aux_out = nn.Linear(d_w, d_w, bias=False)
            # Split gate linear avoids allocating torch.cat([u_cont, s_cont], dim=-1) every step (exact param/math parity).
            self.W_gu = nn.Linear(d_w, d_w, bias=False)
            self.W_gs = nn.Linear(d_w, d_w, bias=True)
            nn.init.constant_(self.W_gs.bias, -2.0)  # conservative initial continuous step
            self.norm_c_out = RMSNorm(d_w)

        # Bounded on-device causal mask cache for _causal_mem_xattn (avoids arange/broadcast allocs & host syncs).
        self._mask_cache: dict[tuple[torch.device, int, int, int, int], tuple[Tensor, Tensor | None]] = {}

        # W -> T zero-initialized gated cross-attention (exact identity at init!).
        self.norm_out = RMSNorm(d_llm)
        self.norm_ws_out = RMSNorm(d_w)
        self.q_out = nn.Linear(d_llm, d_llm, bias=False)
        self.kv_out = nn.Linear(d_w, 2 * d_llm, bias=False)
        self.o_out = nn.Linear(d_llm, d_llm, bias=False)
        self.g_out = nn.Parameter(torch.zeros(1))

        # Per-sequence halting head (used in Stage D, zero extra cost in Stage A-C).
        self.halt_head = nn.Linear(d_w + d_llm, 1)
        nn.init.constant_(self.halt_head.bias, -2.0)

        # Optional zero-initialized loop-step embedding (off by default to preserve param parity & time-homogeneity).
        if self.use_step_emb:
            self.step_emb = nn.Embedding(self.max_steps, d_w)
            nn.init.zeros_(self.step_emb.weight)
        else:
            self.step_emb = None

    def _ws_len(self, total_tokens: int) -> int:
        if self.chunk_size == 1:
            return total_tokens
        return math.ceil(total_tokens / self.chunk_size)

    def _encode_codes(
        self, codes: Tensor, bits: Tensor | None = None, scale: float = 1.0, out_dtype: torch.dtype | None = None
    ) -> Tensor:
        """int64 (..., m_b) -> exact RoPE vector (..., m_b, d_code) scaled by ``scale``."""
        assert self.codec is not None
        return fused_scaled_rope_embed(codes, self.codec, scale=scale, bits=bits, out_dtype=out_dtype)

    def _quantize(self, s_disc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """FP32 scale-guarded hard quantization (sigmoid-STE or SO(N) rotation trick) -> (codes, bits, logits)."""
        assert self.codec is not None
        with torch.autocast(s_disc.device.type, enabled=False):
            raw_z = self.W_q(self.norm_q(s_disc.to(self.norm_q.weight.dtype)))
            if self.quant_mode == "rotation":
                codes, bits, z = rotation_ste_bitpack(raw_z, scale=self.logit_scale)
            else:
                codes, bits, z = fused_scaled_ste_bitpack(raw_z, scale=self.logit_scale, tau=1.0)
            codes, bits = _project_valid(codes, bits, self.codec, self.project_fn)
            return codes, bits, z

    def _get_causal_mask(self, device: torch.device, pos_start: int, n_q: int, l_k: int) -> tuple[Tensor, Tensor | None]:
        key = (device, self.chunk_size, pos_start, n_q, l_k)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        if self.chunk_size == 1:
            q_pos = torch.arange(pos_start, pos_start + n_q, device=device)
            k_pos = torch.arange(l_k, device=device)
            allow = (k_pos[None, :] <= q_pos[:, None])[None, None]  # (1, 1, n_q, l_k)
            val = (allow, None)
        else:
            c0 = pos_start // self.chunk_size
            q_limit = torch.arange(c0, c0 + n_q, device=device) * self.chunk_size
            k_pos = torch.arange(l_k, device=device)
            allow = k_pos[None, :] < q_limit[:, None]  # (n_q, l_k)
            # Chunk 0 has no prior chunks; set dummy key 0 to avoid softmax(-inf) NaN and zero output via has_any.
            has_any_vec = torch.arange(c0, c0 + n_q, device=device) > 0
            if c0 == 0:
                allow = allow.clone()
                allow[0, 0] = True
                has_any: Tensor | None = has_any_vec[None, :, None, None]
            else:
                has_any = None
            val = (allow[None, None], has_any)
        if len(self._mask_cache) >= 64:
            self._mask_cache.pop(next(iter(self._mask_cache)))
        self._mask_cache[key] = val
        return val

    def _build_masked_allow(
        self, device: torch.device, pos_start: int, n_q: int, l_k: int, key_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Builds ``(safe_allow, has_any_scale)`` once per cell step (shared across discrete & continuous reads)."""
        k_pos = torch.arange(l_k, device=device)
        if self.chunk_size == 1:
            causal = k_pos[None, :] <= torch.arange(pos_start, pos_start + n_q, device=device)[:, None]
        else:
            c0 = pos_start // self.chunk_size
            causal = k_pos[None, :] < (torch.arange(c0, c0 + n_q, device=device) * self.chunk_size)[:, None]
        allow = causal[None, None] & key_mask[:, None, None, :]  # (B, 1, n_q, l_k)
        has_any = allow.any(dim=-1)  # (B, 1, n_q)
        safe_allow = allow.clone()
        # Avoid softmax(-inf) NaN on fully masked rows (left-pad queries / chunk 0) and zero output cleanly.
        safe_allow[..., 0] = safe_allow[..., 0] | ~has_any
        return safe_allow, has_any.squeeze(1)[:, :, None, None]

    def _causal_mem_xattn(
        self,
        q_in: Tensor,  # (B, n_q, m, d_w)
        M: Tensor,  # (B, L_seen, d_w)
        q_proj: nn.Linear,
        kv_proj: nn.Linear,
        o_proj: nn.Linear,
        pos_start: int,
        key_mask: Tensor | None = None,  # (B, L_seen) bool
        M_new: Tensor | None = None,
        kv_cached: Tensor | None = None,
        precomputed_key_mask: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Reads strictly causal (and mask-filtered) prefix of ``M`` for each query position/chunk.

        Supports incremental ``kv_cached`` updates (``O(n)`` instead of ``O(L_seen)`` projection per decode token) and
        returns ``(output, kv_full)``.
        """
        bsz, n_q, m, d_w = q_in.shape
        l_k = M.shape[1]
        if kv_cached is not None and M_new is not None:
            kv_full = torch.cat([kv_cached, kv_proj(M_new)], dim=1)
        else:
            kv_full = kv_proj(M)

        if self.chunk_size > 1 and (pos_start // self.chunk_size + n_q - 1) == 0:
            # Always return updated kv_full so later chunks don't miss chunk-0 keys!
            return torch.zeros_like(q_in), kv_full

        k_all, v_all = kv_full.chunk(2, dim=-1)
        # (B, n_q, m, H, dh) -> (B, H, m, n_q, dh) -> (B, H*m, n_q, dh)
        q_h = q_proj(q_in).view(bsz, n_q, m, self.heads, self.dh_w).permute(0, 3, 2, 1, 4).reshape(bsz, self.heads * m, n_q, self.dh_w)
        kh = k_all.view(bsz, l_k, self.heads, self.dh_w).transpose(1, 2)
        vh = v_all.view(bsz, l_k, self.heads, self.dh_w).transpose(1, 2)
        use_gqa = m > 1

        if precomputed_key_mask is not None:
            safe_allow, has_any_scale = precomputed_key_mask
            y = F.scaled_dot_product_attention(q_h, kh, vh, attn_mask=safe_allow, enable_gqa=use_gqa)
            y = y.view(bsz, self.heads, m, n_q, self.dh_w).permute(0, 3, 2, 1, 4).reshape(bsz, n_q, m, d_w)
            return o_proj(y) * has_any_scale.to(y.dtype), kv_full

        if key_mask is not None:
            safe_allow, has_any_scale = self._build_masked_allow(q_in.device, pos_start, n_q, l_k, key_mask)
            y = F.scaled_dot_product_attention(q_h, kh, vh, attn_mask=safe_allow, enable_gqa=use_gqa)
            y = y.view(bsz, self.heads, m, n_q, self.dh_w).permute(0, 3, 2, 1, 4).reshape(bsz, n_q, m, d_w)
            return o_proj(y) * has_any_scale.to(y.dtype), kv_full

        if self.chunk_size == 1 and pos_start == 0 and l_k == n_q:
            y = F.scaled_dot_product_attention(q_h, kh, vh, is_causal=True, enable_gqa=use_gqa)
            has_any = None
        elif self.chunk_size == 1 and n_q == 1 and l_k <= pos_start + 1:
            y = F.scaled_dot_product_attention(q_h, kh, vh, is_causal=False, enable_gqa=use_gqa)
            has_any = None
        else:
            allow, has_any = self._get_causal_mask(q_in.device, pos_start, n_q, l_k)
            y = F.scaled_dot_product_attention(q_h, kh, vh, attn_mask=allow, enable_gqa=use_gqa)

        y = y.view(bsz, self.heads, m, n_q, self.dh_w).permute(0, 3, 2, 1, 4).reshape(bsz, n_q, m, d_w)
        y = o_proj(y)
        return (y if has_any is None else y * has_any.to(y.dtype)), kv_full

    def init_state(self, bsz: int, n_ws: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """Zero-state init guaranteeing ``B^(0) in B`` trivially (Theorem 2)."""
        C0 = torch.zeros((bsz, n_ws, self.m_c, self.d_w), device=device, dtype=dtype)
        B0 = torch.zeros((bsz, n_ws, self.m_b), device=device, dtype=torch.int64)
        return C0, B0

    def forward(
        self,
        H_tilde: Tensor,
        H0: Tensor,
        C_prev: Tensor | None = None,
        B_prev: Tensor | None = None,
        M_past: Tensor | None = None,
        pos_start: int = 0,
        interventions: dict[str, bool] | None = None,
        force_continuous: bool = False,
        m_mask: Tensor | None = None,
        kv_past: tuple[Tensor | None, Tensor | None, Tensor | None] | None = None,
        step_idx: int = 0,
    ) -> CellStepOutput:
        """One unified BitWalk workspace update over ``H_tilde`` (B, n, d_llm).

        Args:
            H_tilde: Transformer micro-stack output for current token(s) ``(B, n, d_llm)``.
            H0: Anchor input hidden state ``(B, n, d_llm)``.
            C_prev, B_prev: Previous iteration state for the active positions/chunks.
            M_past: Cached workspace memory ``(B, pos_start, d_w)`` from earlier tokens (autoregressive decode).
            pos_start: Global sequence index of ``H_tilde[:, 0]``.
            interventions: Optional causal intervention flags (Section 13).
            force_continuous: Stage A bypass of hard quantization (keeps gradients smooth before Stage B).
            m_mask: Optional bool/0-1 mask ``(B, len(M_past) + n)`` marking valid (non-pad) memory positions.
        """
        iv = interventions or {}
        bsz, n, _ = H_tilde.shape
        device, dtype = H_tilde.device, H_tilde.dtype
        past_len = 0 if M_past is None else M_past.shape[1]
        full_mask: Tensor | None = None
        new_mask: Tensor | None = None
        if m_mask is not None:
            if m_mask.ndim != 2 or m_mask.shape != (bsz, past_len + n):
                raise ValueError(f"m_mask must have shape {(bsz, past_len + n)}, got {tuple(m_mask.shape)}")
            full_mask = m_mask.bool()
            new_mask = full_mask[:, -n:]

        if self.chunk_size == 1:
            n_ws = n
            ws_pos_start = pos_start
        else:
            # Align active chunk indices to [pos_start // C .. (pos_start + n - 1) // C].
            c_start = pos_start // self.chunk_size
            c_end = (pos_start + n - 1) // self.chunk_size
            n_ws = c_end - c_start + 1
            ws_pos_start = c_start * self.chunk_size

        if C_prev is None or B_prev is None:
            C0, B0 = self.init_state(bsz, n_ws, device, dtype)
            C_prev = C0 if C_prev is None else C_prev
            B_prev = B0 if B_prev is None else B_prev

        # 2. T -> W memory projection (causal prefix only, padded positions zeroed).
        if iv.get("disable_t2w", False):
            M_new = torch.zeros((bsz, n, self.d_w), device=device, dtype=dtype)
        else:
            M_new = self.W_M(self.norm_h(H_tilde)) + self.W_M0(self.norm_h0(H0))
            if new_mask is not None:
                M_new = M_new * new_mask[:, :, None].to(dtype)
        M_full = M_new if M_past is None else torch.cat([M_past, M_new], dim=1)

        kv_d_past, kv_c_past, kv_ca_past = kv_past if kv_past is not None else (None, None, None)
        kv_d_full: Tensor | None = None
        kv_c_full: Tensor | None = None
        kv_ca_full: Tensor | None = None
        pre_mask = (
            self._build_masked_allow(device, ws_pos_start, n_ws, M_full.shape[1], full_mask)
            if (full_mask is not None and not iv.get("disable_t2w", False))
            else None
        )
        s_bias = (
            self.step_emb.weight[min(max(step_idx, 0), self.max_steps - 1)].to(dtype)
            if self.step_emb is not None
            else None
        )

        # Prepare separated discrete and continuous inputs.
        u_disc = None
        if self.m_b > 0:
            if iv.get("disable_disc", False):
                V_B = torch.zeros((bsz, n_ws, self.m_b, self.d_code), device=device, dtype=dtype)
            else:
                b_in = B_prev
                if iv.get("swap_disc", False) and bsz > 1:
                    b_in = b_in.roll(1, dims=0)
                elif iv.get("randomize_disc", False):
                    b_in = torch.randint(-(2**62), 2**62, b_in.shape, device=device, dtype=torch.int64)
                V_B = self._encode_codes(b_in, scale=math.sqrt(self.d_code), out_dtype=dtype)
            u_disc = self.W_r(V_B) + self.E_reg.to(dtype)
            if s_bias is not None:
                u_disc = u_disc + s_bias
            if not iv.get("disable_t2w", False):
                d_read, kv_d_full = self._causal_mem_xattn(
                    self.norm_d_in(u_disc), M_full, self.q_d_mem, self.kv_d_mem, self.o_d_mem, ws_pos_start,
                    key_mask=full_mask, M_new=M_new, kv_cached=kv_d_past, precomputed_key_mask=pre_mask,
                )
                u_disc = u_disc + d_read

        u_cont = None
        if self.m_c > 0:
            c_in = torch.zeros_like(C_prev) if iv.get("disable_cont", False) else C_prev
            if iv.get("swap_cont", False) and bsz > 1:
                c_in = c_in.roll(1, dims=0)
            if self.c_split > 0:
                # Split twin continuous streams cleanly before memory cross-attention (mirrors Arm D).
                u_a = self.c_aux_in(c_in[:, :, : self.c_split]) + self.E_slot[: self.c_split].to(dtype)
                u_b = c_in[:, :, self.c_split :] + self.E_slot[self.c_split :].to(dtype)
                if s_bias is not None:
                    u_a = u_a + s_bias
                    u_b = u_b + s_bias
                if not iv.get("disable_t2w", False):
                    a_read, kv_ca_full = self._causal_mem_xattn(
                        self.norm_ca_in(u_a), M_full, self.q_ca_mem, self.kv_ca_mem, self.o_ca_mem, ws_pos_start,
                        key_mask=full_mask, M_new=M_new, kv_cached=kv_ca_past, precomputed_key_mask=pre_mask,
                    )
                    b_read, kv_c_full = self._causal_mem_xattn(
                        self.norm_c_in(u_b), M_full, self.q_c_mem, self.kv_c_mem, self.o_c_mem, ws_pos_start,
                        key_mask=full_mask, M_new=M_new, kv_cached=kv_c_past, precomputed_key_mask=pre_mask,
                    )
                    u_a = u_a + a_read
                    u_b = u_b + b_read
                u_cont = torch.cat([u_a, u_b], dim=2)
            else:
                u_cont = c_in + self.E_slot.to(dtype)
                if s_bias is not None:
                    u_cont = u_cont + s_bias
                if not iv.get("disable_t2w", False):
                    c_read, kv_c_full = self._causal_mem_xattn(
                        self.norm_c_in(u_cont), M_full, self.q_c_mem, self.kv_c_mem, self.o_c_mem, ws_pos_start,
                        key_mask=full_mask, M_new=M_new, kv_cached=kv_c_past, precomputed_key_mask=pre_mask,
                    )
                    u_cont = u_cont + c_read

        # 3. Separated two-stream BitWalk transition (strictly pointwise across n_ws -> causal!).
        flat_d = u_disc.reshape(bsz * n_ws, self.m_b, self.d_w) if u_disc is not None else None
        flat_c = u_cont.reshape(bsz * n_ws, self.m_c, self.d_w) if u_cont is not None else None

        B_next = B_prev
        B_bits = None
        z_logits = None
        ws_parts = []

        if self.m_b > 0:
            s_disc = self.block_disc(flat_d, ctx=flat_c).view(bsz, n_ws, self.m_b, self.d_w)
            if force_continuous:
                # Stage A: smooth continuous surrogate bypassing hard quantization.
                with torch.autocast(device.type, enabled=False):
                    z_logits = self.logit_scale * self.W_q(self.norm_q(s_disc.to(self.norm_q.weight.dtype)))
                B_next = B_prev
                B_bits = torch.sigmoid(z_logits)
                ws_parts.append(torch.zeros_like(s_disc) if iv.get("disable_disc", False) else s_disc)
            else:
                B_next, B_bits, z_logits = self._quantize(s_disc)
                b_out = B_next
                if iv.get("disable_disc", False):
                    v_out = torch.zeros((bsz, n_ws, self.m_b, self.d_code), device=device, dtype=dtype)
                else:
                    if iv.get("swap_disc", False) and bsz > 1:
                        b_out = b_out.roll(1, dims=0)
                        bits_out = B_bits.roll(1, dims=0)
                    elif iv.get("randomize_disc", False):
                        b_out = torch.randint(-(2**62), 2**62, b_out.shape, device=device, dtype=torch.int64)
                        bits_out = None
                    else:
                        bits_out = B_bits
                    v_out = self._encode_codes(b_out, bits_out, scale=1.0, out_dtype=dtype)
                ws_parts.append(self.disc_to_ws(v_out))

        C_next = C_prev
        if self.m_c > 0:
            if self.c_split > 0:
                fa = flat_c[:, : self.c_split]
                fb = flat_c[:, self.c_split :]
                sa = self.c_aux_out(self.block_cont_aux(fa, ctx=fb))
                sb = self.block_cont(fb, ctx=fa)
                s_cont = torch.cat([sa, sb], dim=1).view(bsz, n_ws, self.m_c, self.d_w)
            else:
                # Under disable_disc, also cut discrete-stream context into block_cont (no E_reg/M_full leak).
                disc_ctx = None if iv.get("disable_disc", False) else flat_d
                s_cont = self.block_cont(flat_c, ctx=disc_ctx).view(bsz, n_ws, self.m_c, self.d_w)
            g_logits = self.W_gu(u_cont) + self.W_gs(s_cont)
            C_next = fused_gated_residual_rmsnorm(C_prev, g_logits, s_cont, self.norm_c_out.weight, self.norm_c_out.eps)
            c_out = torch.zeros_like(C_next) if iv.get("disable_cont", False) else C_next
            if iv.get("swap_cont", False) and bsz > 1:
                c_out = c_out.roll(1, dims=0)
            ws_parts.append(c_out)

        # 6. W -> T zero-initialized gated cross-attention (token i reads ONLY its own workspace!).
        # Hoist norm_ws_out + kv_out onto chunk vectors U (B, n_ws, m_tot, d_w) BEFORE token gather:
        # both ops are pointwise, so this is mathematically identical while cutting kv_out FLOPs & K/V activations by chunk_size.
        U = torch.cat(ws_parts, dim=-2)  # (B, n_ws, m_b + m_c, d_w)
        m_tot = U.shape[2]
        aligned_chunks = self.chunk_size > 1 and (pos_start % self.chunk_size == 0) and (n % self.chunk_size == 0)
        tok_c = (
            torch.arange(pos_start, pos_start + n, device=device) // self.chunk_size - (pos_start // self.chunk_size)
            if self.chunk_size > 1 and not aligned_chunks
            else None
        )

        if iv.get("disable_w2t", False):
            H_out = H_tilde
        else:
            k_ws, v_ws = self.kv_out(self.norm_ws_out(U)).chunk(2, dim=-1)  # (B, n_ws, m_tot, d_llm)
            if aligned_chunks:
                # Zero-materialization chunk-grouped SDPA: each chunk's `chunk_size` tokens share its (m_tot, d_llm) K/V.
                q_o = self.q_out(self.norm_out(H_tilde)).view(bsz * n_ws, self.chunk_size, self.exch_heads, self.dh_llm).transpose(1, 2)
                kh_o = k_ws.view(bsz * n_ws, m_tot, self.exch_heads, self.dh_llm).transpose(1, 2)
                vh_o = v_ws.view(bsz * n_ws, m_tot, self.exch_heads, self.dh_llm).transpose(1, 2)
                delta = F.scaled_dot_product_attention(q_o, kh_o, vh_o).transpose(1, 2).reshape(bsz, n, self.d_llm)
            else:
                k_o, v_o = (k_ws[:, tok_c], v_ws[:, tok_c]) if tok_c is not None else (k_ws, v_ws)
                q_o = self.q_out(self.norm_out(H_tilde)).view(bsz * n, 1, self.exch_heads, self.dh_llm).transpose(1, 2)
                kh_o = k_o.view(bsz * n, m_tot, self.exch_heads, self.dh_llm).transpose(1, 2)
                vh_o = v_o.view(bsz * n, m_tot, self.exch_heads, self.dh_llm).transpose(1, 2)
                delta = F.scaled_dot_product_attention(q_o, kh_o, vh_o).transpose(1, 2).reshape(bsz, n, self.d_llm)
            alpha = torch.tanh(self.g_out).to(dtype)
            H_out = H_tilde + alpha * self.o_out(delta)

        # 7. Per-sequence halt probability (valid in Stage D; ignored when K is fixed).
        # Reduce over m_tot on chunk tensor U before token weighting (never allocates U_tok!).
        u_slot = U.mean(dim=2)  # (B, n_ws, d_w)
        if new_mask is not None:
            w_tok = new_mask.to(u_slot.dtype)
            denom = w_tok.sum(dim=1, keepdim=True).clamp(min=1.0)
            if aligned_chunks:
                w_chunk = w_tok.view(bsz, n_ws, self.chunk_size).sum(dim=-1, keepdim=True)
                u_mean = (u_slot * w_chunk).sum(dim=1) / denom
            else:
                u_tok_mean = u_slot[:, tok_c] if tok_c is not None else u_slot
                u_mean = (u_tok_mean * w_tok[:, :, None]).sum(dim=1) / denom
            h_mean = (H_tilde * w_tok[:, :, None]).sum(dim=1) / denom
        else:
            u_mean = u_slot.mean(dim=1) if (aligned_chunks or tok_c is None) else u_slot[:, tok_c].mean(dim=1)
            h_mean = H_tilde.mean(dim=1)
        h_summary = torch.cat([u_mean, h_mean], dim=-1)
        p_halt = torch.sigmoid(self.halt_head(h_summary.to(self.halt_head.weight.dtype)).squeeze(-1))

        return CellStepOutput(
            H=H_out,
            C=C_next,
            B_codes=B_next,
            B_bits=B_bits,
            z_logits=z_logits,
            p_halt=p_halt,
            M_full=M_full,
            mem_kv=(kv_d_full, kv_c_full, kv_ca_full),
        )


@dataclass
class DesignDCache:
    """Exact KV & workspace cache for ``UnifiedQwenDesignD`` and looped baselines."""

    prelude: DynamicCache
    middle: list[DynamicCache]
    coda: DynamicCache
    M_hist: list[Tensor | None] = field(default_factory=list)
    C_hist: list[Tensor | None] = field(default_factory=list)
    B_hist: list[Tensor | None] = field(default_factory=list)
    M_mask_hist: list[Tensor | None] = field(default_factory=list)
    KV_mem_hist: list[tuple[Tensor | None, Tensor | None, Tensor | None] | None] = field(default_factory=list)

    def seq_len(self) -> int:
        return self.prelude.get_seq_length()


def run_qwen_slice(
    body: nn.Module,
    config,
    start: int,
    end: int,
    hidden: Tensor,
    attention_mask: Tensor | None,
    position_ids: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    past_key_values: DynamicCache | None,
    use_cache: bool,
) -> Tensor:
    """Runs ``body.layers[start:end]`` with the correct ``layer_idx=start`` cache offset for causal masking."""
    mask = create_causal_mask(
        config=config,
        inputs_embeds=hidden,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        position_ids=position_ids,
        layer_idx=start,
    )
    for i in range(start, end):
        hidden = body.layers[i](
            hidden,
            attention_mask=mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
    return hidden


@dataclass
class UnifiedOutput:
    """Structured output returned by ``UnifiedQwenDesignD``."""

    hidden: Tensor  # (B, n, d_llm) after final RMSNorm
    cache: DesignDCache | None
    z_by_k: list[Tensor]  # list of (B, n_ws, m_b, 64) logits per iteration
    codes_by_k: list[Tensor]  # list of (B, n_ws, m_b) int64 codes per iteration
    halt_probs: Tensor | None  # (B, K) if computed
    deep_hiddens: list[Tensor]  # optional intermediate hidden states for deep supervision


class UnifiedQwenDesignD(nn.Module):
    """Design D retrofit on Qwen2: ``layers[:prelude] + K * (layers[prelude:mid_end] + cell) + layers[mid_end:]``.

    For Qwen2.5-Coder-0.5B (24 layers): default ``prelude=10, mid_end=14`` yields ``24`` effective layers at ``K=1``
    (exact pretrained identity when ``g_out=0``) and ``28`` effective layers at ``K=2``.
    """

    def __init__(
        self,
        qwen_lm: nn.Module,
        prelude: int = 10,
        mid_end: int = 14,
        d_w: int = 256,
        heads: int = 8,
        m_b: int = 4,
        m_c: int = 4,
        d_code: int = 256,
        mode: CellMode = "hybrid",
        chunk_size: int = 1,
        share_mid_kv: bool = False,
        halt_codec: bool = False,
        quant_mode: QuantMode = "ste",
        use_step_emb: bool = False,
        max_steps: int = 32,
    ):
        super().__init__()
        body = qwen_lm.model if hasattr(qwen_lm, "model") else qwen_lm
        cfg = body.config
        if not (0 <= prelude < mid_end <= cfg.num_hidden_layers):
            raise ValueError(f"Invalid split prelude={prelude}, mid_end={mid_end}, num_layers={cfg.num_hidden_layers}")
        self.lm = qwen_lm
        self.body = body
        self.config = cfg
        self.prelude, self.mid_end = prelude, mid_end
        self.share_mid_kv = share_mid_kv
        self.cell = UnifiedBitWalkCell(
            d_llm=cfg.hidden_size,
            d_w=d_w,
            heads=heads,
            m_b=m_b,
            m_c=m_c,
            d_code=d_code,
            mode=mode,
            chunk_size=chunk_size,
            halt_codec=halt_codec,
            quant_mode=quant_mode,
            use_step_emb=use_step_emb,
            max_steps=max_steps,
        )
        embed_dev = body.embed_tokens.weight.device
        self.cell.to(device=embed_dev, dtype=body.embed_tokens.weight.dtype)
        # Keep exact RoPE atoms and quantization/halting projections in FP32 to avoid BF16 precision loss & dtype mismatches.
        if self.cell.codec is not None:
            self.cell.codec.float()
            self.cell.norm_q.float()
            self.cell.W_q.float()
        self.cell.halt_head.float()

    def _run_slice(
        self,
        start: int,
        end: int,
        hidden: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        past_key_values: DynamicCache | None,
        use_cache: bool,
    ) -> Tensor:
        return run_qwen_slice(
            self.body, self.config, start, end, hidden, attention_mask,
            position_ids, position_embeddings, past_key_values, use_cache,
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        K: int = 2,
        cache: DesignDCache | None = None,
        use_cache: bool = False,
        use_checkpoint: bool = False,
        force_continuous: bool = False,
        interventions: dict[str, bool] | None = None,
        return_deep: bool = False,
    ) -> UnifiedOutput:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if K < 1:
            raise ValueError("K must be >= 1")
        iv = interventions or {}
        if iv.get("disable_recurrence", False):
            K = 1

        if inputs_embeds is None:
            inputs_embeds = self.body.embed_tokens(input_ids)
        bsz, n, _ = inputs_embeds.shape

        if use_cache and cache is None:
            if self.share_mid_kv and K > 1:
                raise ValueError("Cached decoding requires share_mid_kv=False when K > 1")
            n_mid = 1 if self.share_mid_kv else K
            cache = DesignDCache(
                prelude=DynamicCache(),
                middle=[DynamicCache() for _ in range(n_mid)],
                coda=DynamicCache(),
                M_hist=[None] * K,
                C_hist=[None] * K,
                B_hist=[None] * K,
                M_mask_hist=[None] * K,
                KV_mem_hist=[None] * K,
            )
        elif use_cache and cache is not None and not self.share_mid_kv and len(cache.middle) != K:
            raise ValueError(f"Cache was created for K={len(cache.middle)}, got K={K}")
        elif cache is not None and self.share_mid_kv and K > 1:
            raise ValueError("Cached decoding requires share_mid_kv=False when K > 1")

        pos_start = cache.seq_len() if cache is not None else 0
        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError(f"Expected 2D attention_mask, got shape {tuple(attention_mask.shape)}")
        if attention_mask is not None and attention_mask.shape[1] != pos_start + n:
            raise ValueError(
                f"attention_mask length ({attention_mask.shape[1]}) must equal pos_start + n ({pos_start + n})"
            )
        if position_ids is None:
            position_ids = torch.arange(pos_start, pos_start + n, device=inputs_embeds.device).unsqueeze(0)
        pos_emb = self.body.rotary_emb(inputs_embeds, position_ids)

        # Prelude: layers[0:prelude]
        h = self._run_slice(
            0, self.prelude, inputs_embeds, attention_mask, position_ids, pos_emb,
            cache.prelude if cache is not None else None, use_cache,
        )
        h0 = h

        # Middle recurrent loop: K * (layers[prelude:mid_end] + UnifiedBitWalkCell)
        c_state: Tensor | None = None
        b_state: Tensor | None = None
        z_by_k: list[Tensor] = []
        codes_by_k: list[Tensor] = []
        halts: list[Tensor] = []
        deep_hiddens: list[Tensor] = []

        cs = self.cell.chunk_size
        new_c_start = pos_start // cs

        for k in range(K):
            if cache is not None:
                mid_cache = cache.middle[0] if (self.share_mid_kv and k == K - 1) else (None if self.share_mid_kv else cache.middle[k])
                mid_use_cache = mid_cache is not None
                m_past = cache.M_hist[k]
                m_mask_past = cache.M_mask_hist[k] if k < len(cache.M_mask_hist) else None
                kv_past = cache.KV_mem_hist[k] if k < len(cache.KV_mem_hist) else None
            else:
                mid_cache, mid_use_cache, m_past, m_mask_past, kv_past = None, False, None, None, None

            if attention_mask is not None:
                full_m_mask: Tensor | None = attention_mask.bool()
            elif m_mask_past is not None:
                full_m_mask = torch.cat([m_mask_past, torch.ones((bsz, n), dtype=torch.bool, device=m_mask_past.device)], dim=1)
            else:
                full_m_mask = None

            def _loop_body(h_in, h0_in, c_in, b_in, step_i=k):
                ht = self._run_slice(
                    self.prelude, self.mid_end, h_in, attention_mask, position_ids, pos_emb, mid_cache, mid_use_cache
                )
                return self.cell(
                    ht, h0_in, c_in, b_in, M_past=m_past, pos_start=pos_start,
                    interventions=iv, force_continuous=force_continuous, m_mask=full_m_mask,
                    kv_past=kv_past, step_idx=step_i,
                )

            if use_checkpoint and self.training and not use_cache:
                # Checkpointing requires Tensor-only returns.
                def _ckpt_fn(h_in, h0_in, c_in, b_in):
                    out = _loop_body(h_in, h0_in, c_in, b_in)
                    z_out = out.z_logits if out.z_logits is not None else h_in.new_zeros(1)
                    return out.H, out.C, out.B_codes, z_out, out.p_halt

                c0, b0 = (
                    self.cell.init_state(bsz, math.ceil(n / cs) if cs == 1 else ((pos_start + n - 1) // cs - new_c_start + 1), h.device, h.dtype)
                    if c_state is None else (c_state, b_state)
                )
                h, c_state, b_state, z_k, p_k = checkpoint(_ckpt_fn, h, h0, c0, b0, use_reentrant=False)
                if self.cell.m_b > 0:
                    z_by_k.append(z_k)
                    codes_by_k.append(b_state)
                halts.append(p_k)
            else:
                step_out = _loop_body(h, h0, c_state, b_state)
                h, c_state, b_state = step_out.H, step_out.C, step_out.B_codes
                if step_out.z_logits is not None:
                    z_by_k.append(step_out.z_logits)
                if self.cell.m_b > 0:
                    codes_by_k.append(b_state)
                halts.append(step_out.p_halt)
                if cache is not None:
                    cache.M_hist[k] = step_out.M_full
                    cache.C_hist[k] = c_state
                    cache.B_hist[k] = b_state
                    cache.M_mask_hist[k] = full_m_mask
                    cache.KV_mem_hist[k] = step_out.mem_kv

            if return_deep:
                deep_hiddens.append(self.body.norm(h))

        # Coda: layers[mid_end:num_hidden_layers]
        h = self._run_slice(
            self.mid_end, self.config.num_hidden_layers, h, attention_mask, position_ids, pos_emb,
            cache.coda if cache is not None else None, use_cache,
        )
        h = self.body.norm(h)
        halt_probs = torch.stack(halts, dim=1) if halts else None
        return UnifiedOutput(h, cache, z_by_k, codes_by_k, halt_probs, deep_hiddens)


def stage_b_losses(
    z_logits: Tensor,
    z_target_sg: Tensor | None = None,
    tau_min: float = 1.5,
    tau_max: float = 4.0,
    w_margin: float = 0.1,
    w_decorr: float = 0.1,
    w_align: float = 0.25,
    temp: float = 0.2,
) -> dict[str, Tensor]:
    """Anti-collapse Stage B regularizers (margin guard, full-width tanh decorrelation, scale-invariant alignment)."""
    z = z_logits.float().reshape(-1, z_logits.shape[-2] * z_logits.shape[-1])
    l_margin = fused_bit_margin_loss(z, tau_min=tau_min, tau_max=tau_max)
    x = torch.tanh(0.5 * z)
    xc = x - x.mean(0)
    n, d = xc.shape
    cov = (xc.T @ xc) / max(n, 1)
    std = cov.diagonal().clamp(min=1e-6).sqrt()
    corr = cov / (std[:, None] * std[None, :])
    off = corr.square().sum() - corr.diagonal().square().sum()
    l_decorr = x.mean(0).square().mean() + off / max(d * (d - 1), 1)
    l_align = z.new_zeros(())
    if z_target_sg is not None:
        ua = F.normalize(z, dim=-1)
        ub = F.normalize(z_target_sg.float().detach().reshape(-1, d), dim=-1)
        cos = (1.0 - (ua * ub).sum(-1)).mean()
        nce = F.cross_entropy((ua @ ub.T) / temp, torch.arange(len(ua), device=ua.device))
        l_align = cos + 0.25 * nce
    total = w_margin * l_margin + w_decorr * l_decorr + w_align * l_align
    return {"total": total, "margin": l_margin, "decorr": l_decorr, "align": l_align}


def stage_d_halt_loss(
    losses_by_k: Tensor,
    halt_probs: Tensor,
    lam_geom: float = 0.25,
    beta_kl: float = 0.05,
    beta_ent: float = 0.02,
    K_min: int = 2,
) -> Tensor:
    """PonderNet expected loss + truncated geometric KL + Ouro entropy bonus (never averages discrete codes!)."""
    K = halt_probs.shape[1]
    k_min = min(K_min, K - 1)
    h = halt_probs.float().clone()
    if k_min > 0:
        h[:, :k_min] = 0.0
    h[:, -1] = 1.0
    surv = torch.cumprod(1.0 - h + 1e-8, dim=1)
    surv_prev = torch.cat([torch.ones_like(surv[:, :1]), surv[:, :-1]], dim=1)
    p = (surv_prev * h).clamp(min=1e-8)
    p = p / p.sum(dim=1, keepdim=True)
    idx = torch.arange(K, device=p.device)
    prior = torch.where(idx >= k_min, (1.0 - lam_geom) ** (idx - k_min) * lam_geom, torch.zeros_like(idx, dtype=p.dtype))
    prior = (prior / prior.sum().clamp(min=1e-8)).clamp(min=1e-8)
    l_task = (p * losses_by_k.float()).sum(dim=1).mean()
    l_kl = (p * (p.log() - prior.log())).sum(dim=1).mean()
    l_ent = -(p * p.log()).sum(dim=1).mean()
    return l_task + beta_kl * l_kl - beta_ent * l_ent


def chunked_ce(hidden: Tensor, lm_head_weight: Tensor, labels: Tensor, chunk_toks: int = 512) -> Tensor:
    """Exact FP32 cross-entropy computed in token chunks to avoid materializing (B, L, V) logits."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    y_flat = labels.reshape(-1)
    valid = y_flat != -100
    if not valid.any():
        return h_flat.new_zeros((), dtype=torch.float32)
    h_v, y_v = h_flat[valid], y_flat[valid]

    def _piece(hc: Tensor, yc: Tensor) -> Tensor:
        return fused_online_ce_sum(F.linear(hc, lm_head_weight), yc)

    parts = [checkpoint(_piece, hc, yc, use_reentrant=False) if torch.is_grad_enabled() else _piece(hc, yc)
             for hc, yc in zip(h_v.split(chunk_toks), y_v.split(chunk_toks))]
    return sum(parts) / y_v.numel()


def chunked_ce_per_seq(hidden: Tensor, lm_head_weight: Tensor, labels: Tensor, chunk_toks: int = 512) -> Tensor:
    """Exact vectorized FP32 per-sequence mean CE ``(B,)`` using ``fused_online_ce_vec`` (single chunked pass)."""
    bsz = hidden.shape[0]
    valid = labels != -100
    counts = valid.sum(dim=1)
    if not bool(valid.any()):
        return hidden.new_zeros((bsz,), dtype=torch.float32)
    h_v = hidden[valid]
    y_v = labels[valid]
    row_idx = torch.arange(bsz, device=hidden.device)[:, None].expand_as(labels)[valid]

    def _piece_vec(hc: Tensor, yc: Tensor) -> Tensor:
        return fused_online_ce_vec(F.linear(hc, lm_head_weight), yc)

    parts = [
        checkpoint(_piece_vec, hc, yc, use_reentrant=False) if torch.is_grad_enabled() else _piece_vec(hc, yc)
        for hc, yc in zip(h_v.split(chunk_toks), y_v.split(chunk_toks))
    ]
    tok_losses = torch.cat(parts, dim=0)
    seq_sums = hidden.new_zeros((bsz,), dtype=torch.float32).index_add(0, row_idx, tok_losses)
    return seq_sums / counts.clamp(min=1).to(torch.float32)


@torch.no_grad()
def workspace_metrics(codes: Tensor, z_logits: Tensor) -> dict[str, float]:
    """Telemetry required by Kill Criteria #1-#3: ``mean|z|``, ``erank``, dead bits, unique ratio, margin-band frac."""
    z = z_logits.float()
    bits = (z > 0).float().reshape(-1, z.shape[-2] * z.shape[-1])
    p = bits.mean(0)
    dead = int(((p < 0.05) | (p > 0.95)).sum().item())
    xc = bits - p
    # (sum of eigenvalues)^2 / sum of their squares, read off trace and entries: eigvalsh fails on repeated eigenvalues.
    cov = (xc.T @ xc) / max(len(xc), 1)
    erank = float((cov.trace() ** 2 / cov.square().sum().clamp(min=1e-9)).item())
    flat_codes = codes.reshape(-1, codes.shape[-1])
    uniq = len({tuple(row) for row in flat_codes.tolist()}) / max(len(flat_codes), 1)
    za = z.abs()
    return {
        "z_abs": float(za.mean().item()),
        "z_min_margin": float(za.amin(dim=(-2, -1)).mean().item()),
        "erank": erank,
        "dead_bits": dead,
        "unique_frac": uniq,
        "margin_band_frac": float(((za >= 1.5) & (za <= 4.0)).float().mean().item()),
    }


def estimate_cell_spectral_norm(
    cell: UnifiedBitWalkCell,
    H_tilde: Tensor,
    H0: Tensor,
    C_prev: Tensor | None = None,
    B_prev: Tensor | None = None,
    m_mask: Tensor | None = None,
    n_iter: int = 3,
    eps: float = 1e-6,
) -> float:
    """Power-iteration estimate of the top singular value ``rho_hat = ||J_cell||_2`` on ``(H_tilde, C_prev)``.

    ``J_cell`` uses the quantizer's straight-through slope, so it describes training signals. It bounds no forward error.
    Monitors Proposition 3's critical regime (``rho_hat ~ 1``): values far below 1 signal vanishing credit
    assignment across ``K`` loops; values sustained above 1.1 warn of perturbation/gradient explosion.
    """
    h = H_tilde.detach().clone().requires_grad_(True)
    h0 = H0.detach()
    has_c = cell.m_c > 0
    bsz, n, _ = h.shape
    if C_prev is None or B_prev is None:
        n_ws = n if cell.chunk_size == 1 else math.ceil(n / cell.chunk_size)
        c0, b0 = cell.init_state(bsz, n_ws, h.device, h.dtype)
        c_in = (c0 if C_prev is None else C_prev).detach().clone().requires_grad_(has_c)
        b_in = (b0 if B_prev is None else B_prev).detach()
    else:
        c_in = C_prev.detach().clone().requires_grad_(has_c)
        b_in = B_prev.detach()

    out = cell(h, h0, c_in, b_in, m_mask=m_mask)
    ys = [out.H.float()] + ([out.C.float()] if has_c else [])
    xs = [h] + ([c_in] if has_c else [])

    gen = torch.Generator(device=h.device).manual_seed(0)
    u = [torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=gen) for y in ys]
    u_norm = sum(t.square().sum() for t in u).sqrt().clamp(min=eps)
    u = [t / u_norm for t in u]

    rho = 0.0
    delta = 1e-2 if h.dtype == torch.bfloat16 else 1e-3
    with torch.enable_grad():
        for step in range(max(1, n_iter)):
            # v = J^T u via reverse-mode VJP (no parameter grads touched!).
            v_raw = torch.autograd.grad(ys, xs, grad_outputs=u, retain_graph=(step + 1 < n_iter), allow_unused=True)
            v = [t.float() if t is not None else torch.zeros_like(x, dtype=torch.float32) for t, x in zip(v_raw, xs)]
            v_norm = sum(t.square().sum() for t in v).sqrt().clamp(min=eps)
            rho = float(v_norm.item())
            if step + 1 < n_iter:
                v_unit = [t / v_norm for t in v]
                # Approximate J v via finite difference so we work identically on CPU & CUDA without forward-mode AD quirks.
                with torch.no_grad():
                    o_p = cell(
                        h.detach() + delta * v_unit[0].to(h.dtype),
                        h0,
                        c_in.detach() + (delta * v_unit[1].to(c_in.dtype) if has_c else 0),
                        b_in,
                        m_mask=m_mask,
                    )
                    jv = [(o_p.H.float() - ys[0].detach()) / delta]
                    if has_c:
                        jv.append((o_p.C.float() - ys[1].detach()) / delta)
                    jv_norm = sum(t.square().sum() for t in jv).sqrt().clamp(min=eps)
                    u = [t / jv_norm for t in jv]
    return rho
