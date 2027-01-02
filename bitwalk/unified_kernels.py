"""Fused Triton/CUDA kernels for ``bitwalk.unified_cell`` (runtime & activation-memory reduction).

Every kernel has an exact PyTorch reference fallback when running on CPU or without Triton, and matches PyTorch
forward values and backward gradients. All kernels are static-shape and CUDA-Graph-capture safe (zero host sync).

Kernels:
1. ``fused_rmsnorm``: single-launch RMSNorm fwd+bwd storing only scalar ``rstd`` per row.
2. ``fused_gated_residual_rmsnorm``: fuses ``RMSNorm(c + sigmoid(g) * (s - c))`` (~10 launches -> 1 fwd + 1 bwd).
3. ``fused_scaled_ste_bitpack``: fuses logit scaling, hard sign packing to int64, and STE sigmoid' backward.
4. ``fused_bit_margin_loss``: fuses ``mean(relu(t_min - |z|)^2 + relu(|z| - t_max)^2)`` fwd+bwd with zero buffers.
5. ``fused_scaled_rope_embed``: folds ``sqrt(d_code)`` into the exact RoPE atom lookup/backward (no extra tensor).
6. ``fused_online_ce``: online-softmax cross-entropy fwd+bwd over large vocabularies (e.g. Qwen V=151,936) without
   allocating an FP32 ``(T, V)`` ``log_softmax`` intermediate tensor.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.function import once_differentiable

from .codec import RoPEBitWalkCodec

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _can_triton(x: Tensor) -> bool:
    return triton is not None and x.is_cuda and x.numel() > 0


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


if triton is not None:

    @triton.jit
    def _rmsnorm_fwd(x_ptr, w_ptr, y_ptr, rstd_ptr, N, D: tl.constexpr, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        rstd = tl.math.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(y_ptr + row * D + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd(
        x_ptr, w_ptr, dy_ptr, rstd_ptr, dx_ptr, dw_part_ptr, N, D: tl.constexpr, BLOCK: tl.constexpr, ROWS_PER_PROG: tl.constexpr
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK], dtype=tl.float32)
        start = pid * ROWS_PER_PROG
        for off in range(ROWS_PER_PROG):
            row = start + off
            if row < N:
                x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row).to(tl.float32)
                xhat = x * rstd
                dxhat = dy * w
                dot = tl.sum(dxhat * xhat, axis=0) / D
                dx = rstd * (dxhat - xhat * dot)
                tl.store(dx_ptr + row * D + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
                dw_acc += dy * xhat
        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)

    @triton.jit
    def _gated_res_rmsnorm_fwd(
        c_ptr, g_ptr, s_ptr, w_ptr, y_ptr, rstd_ptr, D: tl.constexpr, eps, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        off = row * D + cols
        c = tl.load(c_ptr + off, mask=mask, other=0.0).to(tl.float32)
        gl = tl.load(g_ptr + off, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(s_ptr + off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        u = c + tl.sigmoid(gl) * (s - c)
        rstd = tl.math.rsqrt(tl.sum(u * u, axis=0) / D + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(y_ptr + off, (u * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gated_res_rmsnorm_bwd(
        c_ptr, g_ptr, s_ptr, w_ptr, dy_ptr, rstd_ptr,
        dc_ptr, dg_ptr, ds_ptr, dw_part_ptr,
        N, D: tl.constexpr, BLOCK: tl.constexpr, ROWS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK], dtype=tl.float32)
        start = pid * ROWS_PER_PROG
        for r_off in range(ROWS_PER_PROG):
            row = start + r_off
            if row < N:
                off = row * D + cols
                c = tl.load(c_ptr + off, mask=mask, other=0.0).to(tl.float32)
                gl = tl.load(g_ptr + off, mask=mask, other=0.0).to(tl.float32)
                s = tl.load(s_ptr + off, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row).to(tl.float32)
                g = tl.sigmoid(gl)
                diff = s - c
                u = c + g * diff
                xhat = u * rstd
                dxhat = dy * w
                dot = tl.sum(dxhat * xhat, axis=0) / D
                du = rstd * (dxhat - xhat * dot)
                tl.store(dc_ptr + off, (du * (1.0 - g)).to(dc_ptr.dtype.element_ty), mask=mask)
                tl.store(ds_ptr + off, (du * g).to(ds_ptr.dtype.element_ty), mask=mask)
                tl.store(dg_ptr + off, (du * diff * g * (1.0 - g)).to(dg_ptr.dtype.element_ty), mask=mask)
                dw_acc += dy * xhat
        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)

    @triton.jit
    def _scaled_bitpack_fwd(z_ptr, zs_ptr, bits_ptr, codes_ptr, scale, N: tl.constexpr, N_BLOCK: tl.constexpr):
        row = tl.program_id(0)
        i = tl.arange(0, N_BLOCK)
        mask = i < N
        zs = tl.load(z_ptr + row * N + i, mask=mask, other=0.0).to(tl.float32) * scale
        on = zs > 0.0
        tl.store(zs_ptr + row * N + i, zs, mask=mask)
        tl.store(bits_ptr + row * N + i, on.to(tl.float32), mask=mask)
        tl.store(codes_ptr + row, tl.sum(on.to(tl.int64) << i.to(tl.int64), axis=0))

    @triton.jit
    def _scaled_bitpack_bwd(
        zs_ptr, gzs_ptr, gbits_ptr, dz_ptr, scale, sharp, N: tl.constexpr, N_BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        i = tl.arange(0, N_BLOCK)
        mask = i < N
        off = row * N + i
        zs = tl.load(zs_ptr + off, mask=mask, other=0.0).to(tl.float32)
        gzs = tl.load(gzs_ptr + off, mask=mask, other=0.0).to(tl.float32)
        gbits = tl.load(gbits_ptr + off, mask=mask, other=0.0).to(tl.float32)
        p = tl.sigmoid(zs * sharp)
        dzs = gzs + gbits * p * (1.0 - p) * sharp
        tl.store(dz_ptr + off, (dzs * scale).to(dz_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rotation_bitpack_bwd(
        zs_ptr, gzs_ptr, gbits_ptr, dz_ptr, scale, q_norm, eps, N: tl.constexpr, N_BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        i = tl.arange(0, N_BLOCK)
        mask = i < N
        off = row * N + i
        zs = tl.load(zs_ptr + off, mask=mask, other=0.0).to(tl.float32)
        gzs = tl.load(gzs_ptr + off, mask=mask, other=0.0).to(tl.float32)
        gq = 0.5 * tl.load(gbits_ptr + off, mask=mask, other=0.0).to(tl.float32)
        q = tl.where(mask, tl.where(zs > 0.0, 1.0, -1.0), 0.0)
        z_norm = tl.maximum(tl.sqrt(tl.sum(zs * zs, axis=0)), eps)
        z_hat = tl.where(mask, zs / z_norm, 0.0)
        q_hat = q / q_norm
        r_raw = z_hat + q_hat
        r_norm = tl.maximum(tl.sqrt(tl.sum(r_raw * r_raw, axis=0)), eps)
        r = tl.where(mask, r_raw / r_norm, 0.0)
        dot_rg = tl.sum(r * gq, axis=0)
        dot_qg = tl.sum(q_hat * gq, axis=0)
        alpha = q_norm / z_norm
        dzs = gzs + alpha * (gq - 2.0 * dot_rg * r + 2.0 * dot_qg * z_hat)
        tl.store(dz_ptr + off, (dzs * scale).to(dz_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _margin_fwd(z_ptr, part_ptr, numel, tau_min, tau_max, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < numel
        za = tl.abs(tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32))
        lo = tl.maximum(tau_min - za, 0.0)
        hi = tl.maximum(za - tau_max, 0.0)
        val = tl.where(mask, lo * lo + hi * hi, 0.0)
        tl.store(part_ptr + pid, tl.sum(val, axis=0))

    @triton.jit
    def _margin_bwd(z_ptr, dz_ptr, grad_out_ptr, numel, inv_n, tau_min, tau_max, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < numel
        scale_g = inv_n * tl.load(grad_out_ptr).to(tl.float32)
        z = tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        za = tl.abs(z)
        lo = tl.maximum(tau_min - za, 0.0)
        hi = tl.maximum(za - tau_max, 0.0)
        sgn = tl.where(z > 0.0, 1.0, tl.where(z < 0.0, -1.0, 0.0))
        dz = scale_g * sgn * (hi - lo)
        tl.store(dz_ptr + idx, dz.to(dz_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _scaled_embed_fwd(codes_ptr, atoms_ptr, out_ptr, scale, D: tl.constexpr, T: tl.constexpr, D_BLK: tl.constexpr, T_BLK: tl.constexpr):
        row = tl.program_id(0)
        t = tl.arange(0, T_BLK)
        d = tl.arange(0, D_BLK)
        symbol = ((tl.load(codes_ptr + row) >> (2 * t).to(tl.int64)) & 3).to(tl.int32)
        atom = tl.load(
            atoms_ptr + (4 * t + symbol)[:, None] * D + d[None, :],
            mask=(t[:, None] < T) & (d[None, :] < D),
            other=0.0,
        ).to(tl.float32)
        tl.store(out_ptr + row * D + d, (tl.sum(atom, axis=0) * scale).to(out_ptr.dtype.element_ty), mask=d < D)

    @triton.jit
    def _scores_to_dbits(codes_ptr, sc_ptr, out_ptr, N, scale, T: tl.constexpr, T_BLK: tl.constexpr, R_BLK: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * R_BLK + tl.arange(0, R_BLK)
        r_mask = rows < N
        t = tl.arange(0, T_BLK)
        t_mask = t < T
        mask = r_mask[:, None] & t_mask[None, :]
        code = tl.load(codes_ptr + rows, mask=r_mask, other=0)[:, None]
        sym = ((code >> (2 * t[None, :]).to(tl.int64)) & 3).to(tl.int32)
        base = sc_ptr + rows[:, None] * (4 * T) + 4 * t[None, :]
        s0 = tl.load(base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(base + 2, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(base + 3, mask=mask, other=0.0).to(tl.float32)
        # Bilinear slope of encode_bits wrt (low, high) bit given the other hard bit.
        d_low = tl.where((sym & 2) == 0, s1 - s0, s3 - s2) * scale
        d_high = tl.where((sym & 1) == 0, s2 - s0, s3 - s1) * scale
        tl.store(out_ptr + rows[:, None] * (2 * T) + 2 * t[None, :], d_low.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptr + rows[:, None] * (2 * T) + 2 * t[None, :] + 1, d_high.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _online_ce_fwd(logits_ptr, target_ptr, loss_ptr, lse_ptr, stride_r, V, BLOCK_V: tl.constexpr):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        row = tl.program_id(0)
        t = tl.load(target_ptr + row).to(tl.int64)
        if t == -100:
            tl.store(loss_ptr + row, 0.0)
            tl.store(lse_ptr + row, 0.0)
            return
        m = -float("inf")
        s = 0.0
        row_ptr = logits_ptr + row * stride_r
        for start in range(0, V, BLOCK_V):
            cols = start + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            x2 = x * LOG2E
            m_new = tl.maximum(m, tl.max(x2, axis=0))
            s = s * tl.math.exp2(m - m_new) + tl.sum(tl.math.exp2(x2 - m_new), axis=0)
            m = m_new
        lse = (m + tl.math.log2(s)) * LN2
        tgt_val = tl.load(row_ptr + t).to(tl.float32)
        tl.store(lse_ptr + row, lse)
        tl.store(loss_ptr + row, lse - tgt_val)

    @triton.jit
    def _online_ce_bwd(logits_ptr, target_ptr, lse_ptr, dlogits_ptr, grad_out_ptr, stride_r, stride_d, V, BLOCK_V: tl.constexpr):
        LOG2E: tl.constexpr = 1.4426950408889634
        row = tl.program_id(0)
        t = tl.load(target_ptr + row).to(tl.int64)
        row_in = logits_ptr + row * stride_r
        row_out = dlogits_ptr + row * stride_d
        if t == -100:
            z = tl.zeros([BLOCK_V], dtype=dlogits_ptr.dtype.element_ty)
            for start in range(0, V, BLOCK_V):
                cols = start + tl.arange(0, BLOCK_V)
                tl.store(row_out + cols, z, mask=cols < V)
            return
        lse2 = tl.load(lse_ptr + row).to(tl.float32) * LOG2E
        g = tl.load(grad_out_ptr).to(tl.float32)
        for start in range(0, V, BLOCK_V):
            cols = start + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_in + cols, mask=mask, other=0.0).to(tl.float32)
            prob = tl.math.exp2(x * LOG2E - lse2)
            grad = tl.where(cols == t, prob - 1.0, prob) * g
            tl.store(row_out + cols, grad.to(dlogits_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _online_ce_vec_bwd(
        logits_ptr, target_ptr, lse_ptr, dlogits_ptr, grad_out_ptr, stride_r, stride_d, V, BLOCK_V: tl.constexpr
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        row = tl.program_id(0)
        t = tl.load(target_ptr + row).to(tl.int64)
        row_in = logits_ptr + row * stride_r
        row_out = dlogits_ptr + row * stride_d
        if t == -100:
            z = tl.zeros([BLOCK_V], dtype=dlogits_ptr.dtype.element_ty)
            for start in range(0, V, BLOCK_V):
                cols = start + tl.arange(0, BLOCK_V)
                tl.store(row_out + cols, z, mask=cols < V)
            return
        lse2 = tl.load(lse_ptr + row).to(tl.float32) * LOG2E
        g = tl.load(grad_out_ptr + row).to(tl.float32)
        for start in range(0, V, BLOCK_V):
            cols = start + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_in + cols, mask=mask, other=0.0).to(tl.float32)
            prob = tl.math.exp2(x * LOG2E - lse2)
            grad = tl.where(cols == t, prob - 1.0, prob) * g
            tl.store(row_out + cols, grad.to(dlogits_ptr.dtype.element_ty), mask=mask)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        shape = x.shape
        d = shape[-1]
        x2 = x.contiguous().view(-1, d)
        w2 = weight.contiguous()
        n = x2.shape[0]
        y = torch.empty_like(x2)
        rstd = torch.empty((n,), dtype=torch.float32, device=x.device)
        blk = _next_pow2(d)
        _rmsnorm_fwd[(n,)](x2, w2, y, rstd, n, D=d, eps=eps, BLOCK=blk)
        ctx.save_for_backward(x2, w2, rstd)
        ctx.d = d
        ctx.blk = blk
        return y.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: Tensor):
        x2, w2, rstd = ctx.saved_tensors
        n, d = x2.shape
        dy2 = dy.contiguous().view(n, d)
        dx = torch.empty_like(x2)
        rows_per = max(1, min(32, triton.cdiv(n, 64)))
        n_progs = triton.cdiv(n, rows_per)
        dw_part = torch.empty((n_progs, d), dtype=torch.float32, device=x2.device)
        _rmsnorm_bwd[(n_progs,)](x2, w2, dy2, rstd, dx, dw_part, n, D=d, BLOCK=ctx.blk, ROWS_PER_PROG=rows_per)
        dw = dw_part.sum(dim=0).to(w2.dtype)
        return dx.view(dy.shape), dw, None


class _FusedGatedResidualRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c_prev: Tensor, g_logits: Tensor, s_cont: Tensor, weight: Tensor, eps: float) -> Tensor:
        shape = c_prev.shape
        d = shape[-1]
        c2 = c_prev.contiguous().view(-1, d)
        g2 = g_logits.contiguous().view(-1, d)
        s2 = s_cont.contiguous().view(-1, d)
        w2 = weight.contiguous()
        n = c2.shape[0]
        y = torch.empty_like(c2)
        rstd = torch.empty((n,), dtype=torch.float32, device=c_prev.device)
        blk = _next_pow2(d)
        _gated_res_rmsnorm_fwd[(n,)](c2, g2, s2, w2, y, rstd, D=d, eps=eps, BLOCK=blk)
        ctx.save_for_backward(c2, g2, s2, w2, rstd)
        ctx.blk = blk
        return y.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: Tensor):
        c2, g2, s2, w2, rstd = ctx.saved_tensors
        n, d = c2.shape
        dy2 = dy.contiguous().view(n, d)
        dc = torch.empty_like(c2)
        dg = torch.empty_like(g2)
        ds = torch.empty_like(s2)
        rows_per = max(1, min(32, triton.cdiv(n, 64)))
        n_progs = triton.cdiv(n, rows_per)
        dw_part = torch.empty((n_progs, d), dtype=torch.float32, device=c2.device)
        _gated_res_rmsnorm_bwd[(n_progs,)](
            c2, g2, s2, w2, dy2, rstd, dc, dg, ds, dw_part, n, D=d, BLOCK=ctx.blk, ROWS_PER_PROG=rows_per
        )
        dw = dw_part.sum(dim=0).to(w2.dtype)
        return dc.view(dy.shape), dg.view(dy.shape), ds.view(dy.shape), dw, None


class _FusedScaledBitpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: Tensor, scale: float, tau: float) -> tuple[Tensor, Tensor, Tensor]:
        z2 = z.float().contiguous()
        n_bits = z2.shape[-1]
        rows = z2.numel() // n_bits
        zs = torch.empty_like(z2)
        bits = torch.empty_like(z2)
        codes = torch.empty(z2.shape[:-1], dtype=torch.int64, device=z2.device)
        blk = _next_pow2(n_bits)
        _scaled_bitpack_fwd[(rows,)](z2, zs, bits, codes, scale, N=n_bits, N_BLOCK=blk)
        ctx.save_for_backward(zs)
        ctx.scale, ctx.sharp, ctx.blk, ctx.n_bits, ctx.rows = scale, 1.0 / tau, blk, n_bits, rows
        ctx.z_dtype = z.dtype
        ctx.mark_non_differentiable(codes)
        return codes, bits, zs

    @staticmethod
    @once_differentiable
    def backward(ctx, _dc, gbits: Tensor, gzs: Tensor):
        (zs,) = ctx.saved_tensors
        dz = torch.empty(zs.shape, dtype=ctx.z_dtype, device=zs.device)
        gb = torch.zeros_like(zs) if gbits is None else gbits.float().contiguous()
        gz = torch.zeros_like(zs) if gzs is None else gzs.float().contiguous()
        _scaled_bitpack_bwd[(ctx.rows,)](zs, gz, gb, dz, ctx.scale, ctx.sharp, N=ctx.n_bits, N_BLOCK=ctx.blk)
        return dz, None, None


class _FusedMarginLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: Tensor, tau_min: float, tau_max: float) -> Tensor:
        z2 = z.float().contiguous()
        numel = z2.numel()
        blk = 1024
        n_progs = triton.cdiv(numel, blk)
        part = torch.empty((n_progs,), dtype=torch.float32, device=z2.device)
        _margin_fwd[(n_progs,)](z2, part, numel, tau_min, tau_max, BLOCK=blk)
        ctx.save_for_backward(z2)
        ctx.tau_min, ctx.tau_max, ctx.numel, ctx.blk, ctx.z_dtype = tau_min, tau_max, numel, blk, z.dtype
        return part.sum() / max(numel, 1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        (z2,) = ctx.saved_tensors
        dz = torch.empty(z2.shape, dtype=ctx.z_dtype, device=z2.device)
        g_in = grad_out.float().contiguous()
        inv_n = 2.0 / max(ctx.numel, 1)
        _margin_bwd[(triton.cdiv(ctx.numel, ctx.blk),)](
            z2, dz, g_in, ctx.numel, inv_n, ctx.tau_min, ctx.tau_max, BLOCK=ctx.blk
        )
        return dz, None, None


class _FusedScaledEmbed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, codes: Tensor, bits: Tensor | None, atoms: Tensor, mult: float, out_dtype: torch.dtype) -> Tensor:
        steps, _, d = atoms.shape
        codes = codes.contiguous()
        atoms_c = atoms.contiguous()
        scale = mult / math.sqrt(steps)
        out = torch.empty((*codes.shape, d), dtype=out_dtype, device=codes.device)
        _scaled_embed_fwd[(codes.numel(),)](
            codes, atoms_c, out, scale, D=d, T=steps, D_BLK=_next_pow2(d), T_BLK=_next_pow2(steps)
        )
        ctx.save_for_backward(codes, atoms_c)
        ctx.scale = scale
        ctx.bits_dtype = bits.dtype if bits is not None else torch.float32
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):
        if not ctx.needs_input_grad[1]:
            return None, None, None, None, None
        codes, atoms = ctx.saved_tensors
        steps, _, d = atoms.shape
        n = codes.numel()
        g2 = grad.contiguous().view(n, d)
        # Tensor-core/cuBLAS matched-filter scores (N, 4*T) avoid 3x (T, D) scattered gathers per row.
        sc = g2 @ atoms.flatten(0, 1).to(g2.dtype).T
        out = torch.empty((*codes.shape, 2 * steps), dtype=ctx.bits_dtype, device=codes.device)
        r_blk = 4
        _scores_to_dbits[(triton.cdiv(n, r_blk),)](
            codes, sc, out, n, ctx.scale, T=steps, T_BLK=_next_pow2(steps), R_BLK=r_blk
        )
        return None, out, None, None, None


class _FusedRotationBitpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: Tensor, scale: float, eps: float) -> tuple[Tensor, Tensor, Tensor]:
        z2 = z.float().contiguous()
        n_bits = z2.shape[-1]
        rows = z2.numel() // n_bits
        zs = torch.empty_like(z2)
        bits = torch.empty_like(z2)
        codes = torch.empty(z2.shape[:-1], dtype=torch.int64, device=z2.device)
        blk = _next_pow2(n_bits)
        _scaled_bitpack_fwd[(rows,)](z2, zs, bits, codes, scale, N=n_bits, N_BLOCK=blk)
        ctx.save_for_backward(zs)
        ctx.scale, ctx.eps, ctx.q_norm = scale, eps, math.sqrt(n_bits)
        ctx.blk, ctx.n_bits, ctx.rows, ctx.z_dtype = blk, n_bits, rows, z.dtype
        ctx.mark_non_differentiable(codes)
        return codes, bits, zs

    @staticmethod
    @once_differentiable
    def backward(ctx, _dc, gbits: Tensor, gzs: Tensor):
        (zs,) = ctx.saved_tensors
        dz = torch.empty(zs.shape, dtype=ctx.z_dtype, device=zs.device)
        gb = torch.zeros_like(zs) if gbits is None else gbits.float().contiguous()
        gz = torch.zeros_like(zs) if gzs is None else gzs.float().contiguous()
        _rotation_bitpack_bwd[(ctx.rows,)](
            zs, gz, gb, dz, ctx.scale, ctx.q_norm, ctx.eps, N=ctx.n_bits, N_BLOCK=ctx.blk
        )
        return dz, None, None


class _FusedOnlineCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: Tensor, targets: Tensor) -> Tensor:
        logits2 = logits if logits.stride(-1) == 1 else logits.contiguous()
        t2 = targets.contiguous()
        n, v = logits2.shape
        losses = torch.empty((n,), dtype=torch.float32, device=logits2.device)
        lse = torch.empty((n,), dtype=torch.float32, device=logits2.device)
        blk_v = 4096 if v >= 4096 else _next_pow2(v)
        _online_ce_fwd[(n,)](logits2, t2, losses, lse, logits2.stride(0), v, BLOCK_V=blk_v)
        ctx.save_for_backward(logits2, t2, lse)
        ctx.blk_v = blk_v
        return losses.sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        logits2, t2, lse = ctx.saved_tensors
        n, v = logits2.shape
        dlogits = torch.empty((n, v), dtype=logits2.dtype, device=logits2.device)
        g_in = grad_out.float().contiguous()
        _online_ce_bwd[(n,)](
            logits2, t2, lse, dlogits, g_in, logits2.stride(0), dlogits.stride(0), v, BLOCK_V=ctx.blk_v
        )
        return dlogits, None


class _FusedOnlineCEVec(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: Tensor, targets: Tensor) -> Tensor:
        logits2 = logits if logits.stride(-1) == 1 else logits.contiguous()
        t2 = targets.contiguous()
        n, v = logits2.shape
        losses = torch.empty((n,), dtype=torch.float32, device=logits2.device)
        lse = torch.empty((n,), dtype=torch.float32, device=logits2.device)
        blk_v = 4096 if v >= 4096 else _next_pow2(v)
        _online_ce_fwd[(n,)](logits2, t2, losses, lse, logits2.stride(0), v, BLOCK_V=blk_v)
        ctx.save_for_backward(logits2, t2, lse)
        ctx.blk_v = blk_v
        return losses

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        logits2, t2, lse = ctx.saved_tensors
        n, v = logits2.shape
        dlogits = torch.empty((n, v), dtype=logits2.dtype, device=logits2.device)
        g_in = grad_out.float().contiguous()
        _online_ce_vec_bwd[(n,)](
            logits2, t2, lse, dlogits, g_in, logits2.stride(0), dlogits.stride(0), v, BLOCK_V=ctx.blk_v
        )
        return dlogits, None


def fused_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    if _can_triton(x) and x.shape[-1] <= 4096:
        return _FusedRMSNorm.apply(x, weight, eps)
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def fused_gated_residual_rmsnorm(c_prev: Tensor, g_logits: Tensor, s_cont: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    if not (c_prev.shape == g_logits.shape == s_cont.shape):
        raise ValueError(f"Shape mismatch: {c_prev.shape}, {g_logits.shape}, {s_cont.shape}")
    if _can_triton(c_prev) and c_prev.shape[-1] <= 4096:
        return _FusedGatedResidualRMSNorm.apply(c_prev, g_logits, s_cont, weight, eps)
    u = c_prev.float() + torch.sigmoid(g_logits.float()) * (s_cont.float() - c_prev.float())
    y = u * torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(c_prev.dtype)


def fused_scaled_ste_bitpack(z: Tensor, scale: float = 1.0, tau: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
    if z.shape[-1] > 64:
        raise ValueError("an int64 holds at most 64 bits")
    if _can_triton(z):
        return _FusedScaledBitpack.apply(z, scale, tau)
    zs = z.float() * scale
    on = zs > 0
    p = (zs / tau).sigmoid()
    bits = on.to(zs.dtype) + (p - p.detach())
    codes = (on.long() << torch.arange(zs.shape[-1], device=zs.device)).sum(-1)
    return codes, bits, zs


def rotation_ste_bitpack(z: Tensor, scale: float = 1.0, eps: float = 1e-6) -> tuple[Tensor, Tensor, Tensor]:
    """Hard binary bitpack using the SO(N) Rotation Trick (Fifty et al. 2024) directly on logits ``z``.

    Unlike sigmoid-STE (whose gradient decays as ``sigmoid'(z) -> 0`` at large ``|z|``), the rotation trick
    transports gradients across the quantization step via the minimal orthogonal reflection pair
    ``R = I - 2 r r^T + 2 q_hat z_hat^T`` mapping ``z_hat -> q_hat`` (no antipodal singularity since ``z_hat . q_hat >= 0``).
    Forward values are exact ``{0, 1}`` bits and exact two's-complement ``int64`` codes.
    """
    if z.shape[-1] > 64:
        raise ValueError("an int64 holds at most 64 bits")
    if _can_triton(z):
        return _FusedRotationBitpack.apply(z, scale, eps)
    zs = z.float() * scale
    on = zs > 0
    codes = (on.long() << torch.arange(zs.shape[-1], device=zs.device)).sum(-1)
    q = torch.where(on, 1.0, -1.0)
    z_norm = zs.norm(dim=-1, keepdim=True).clamp(min=eps)
    q_norm = q.norm(dim=-1, keepdim=True)
    z_hat = (zs / z_norm).detach()
    q_hat = (q / q_norm).detach()
    r = z_hat + q_hat
    r = (r / r.norm(dim=-1, keepdim=True).clamp(min=eps)).detach()
    # Apply R @ zs = zs - 2 (r^T zs) r + 2 (z_hat^T zs) q_hat, rescaled to ||q||.
    q_rot = (
        zs
        - 2.0 * (zs * r).sum(dim=-1, keepdim=True) * r
        + 2.0 * (zs * z_hat).sum(dim=-1, keepdim=True) * q_hat
    ) * (q_norm / z_norm).detach()
    q_hard = q + (q_rot - q_rot.detach())
    bits = 0.5 * (q_hard + 1.0)
    return codes, bits, zs


def fused_bit_margin_loss(z: Tensor, tau_min: float = 1.5, tau_max: float = 4.0) -> Tensor:
    if _can_triton(z):
        return _FusedMarginLoss.apply(z, tau_min, tau_max)
    zf = z.float().abs()
    return (F.relu(tau_min - zf).square() + F.relu(zf - tau_max).square()).mean()


def fused_scaled_rope_embed(
    codes: Tensor,
    codec: RoPEBitWalkCodec,
    scale: float = 1.0,
    bits: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    target_dtype = torch.float32 if out_dtype is None else out_dtype
    if _can_triton(codes) and not codec.halt:
        return _FusedScaledEmbed.apply(codes, bits, codec.atoms, scale, target_dtype)
    vec = codec.encode(codes) if bits is None else codec.encode_bits(bits)
    if scale != 1.0:
        vec = vec * scale
    return vec.to(target_dtype)


def fused_online_ce_sum(logits: Tensor, targets: Tensor) -> Tensor:
    """Exact FP32 online-softmax CE sum over ``(N, V)`` with zero ``(N, V)`` ``log_softmax`` allocation."""
    if _can_triton(logits) and logits.ndim == 2:
        return _FusedOnlineCE.apply(logits, targets)
    return F.cross_entropy(logits.float(), targets, ignore_index=-100, reduction="sum")


def fused_online_ce_vec(logits: Tensor, targets: Tensor) -> Tensor:
    """Exact FP32 per-row online-softmax CE ``(N,)`` over ``(N, V)`` with zero ``(N, V)`` ``log_softmax`` allocation."""
    if _can_triton(logits) and logits.ndim == 2:
        return _FusedOnlineCEVec.apply(logits, targets)
    return F.cross_entropy(logits.float(), targets, ignore_index=-100, reduction="none")
