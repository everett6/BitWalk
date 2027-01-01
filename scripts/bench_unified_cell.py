"""Prototype 1 runner for the BitWalk Unified Recurrent Transformer (Design D: 10 + K*4 + 10 on Qwen2.5-Coder-0.5B).

Compares Arms A (standard Qwen24 + LoRA), C (continuous unified cell, m_c=8), and D (hybrid m_b=4 int64 + m_c=4 cont)
using the Stage A -> B -> C curriculum, chunked FP32 CE, per-loop activation checkpointing, full causal interventions,
and McNemar-powered held-out composition & depth-extrapolation evaluation.

Strictly independent of Version 2 and SemanticCodec. Does NOT launch automatically; invoke explicitly:
    .venv/bin/python scripts/bench_unified_cell.py --dry_run
    .venv/bin/python scripts/bench_unified_cell.py --arms A C D --seeds 0 1 2 --n_eval 1500
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from bitwalk.unified_cell import (  # noqa: E402
    DesignDCache,
    RMSNorm,
    UnifiedOutput,
    UnifiedQwenDesignD,
    chunked_ce,
    estimate_cell_spectral_norm,
    run_qwen_slice,
    stage_b_losses,
    stage_d_halt_loss,
    workspace_metrics,
)
from common import out_path, param_count, save  # noqa: E402

ARMS = ("A", "A_prime", "B", "C", "D")
# Operation alphabet for compositional state-machine tasks (disjoint from Version 2 & meanings.py equations).
OPS = {
    "A": lambda v: (v + 3) % 97,
    "B": lambda v: (v * 2 + 1) % 97,
    "C": lambda v: (v - 5) % 97,
    "D": lambda v: (v * 3) % 97,
}
HELD_OUT_PAIRS = {("A", "D"), ("D", "B"), ("A", "C")}
VAL_SIZE = 500
DISTINCT_IN_DIST = {1: 384, 2: 1248, 3: 3936, 4: 12384}
MAX_EVAL_PER_LEN = {length: total // 4 for length, total in DISTINCT_IN_DIST.items()}
EVAL_SPLITS = ("validation", "in_dist", "unseen_pair", "depth_extrap")
INTERVENTION_NAMES = (
    "none",
    "disable_disc",
    "swap_disc",
    "disable_cont",
    "swap_cont",
    "disable_t2w",
    "disable_w2t",
    "disable_recurrence",
)


class MasterAdamW:
    """AdamW keeping float32 master copies for non-float32 parameters."""

    def __init__(self, params: Iterable[nn.Parameter], lr: float):
        self._pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
        opt_params: list[nn.Parameter] = []
        for p in params:
            if p.dtype == torch.float32:
                opt_params.append(p)
            else:
                master = nn.Parameter(p.detach().float().clone())
                self._pairs.append((p, master))
                opt_params.append(master)
        self.opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.0)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.opt.zero_grad(set_to_none=set_to_none)
        for orig, _ in self._pairs:
            if set_to_none:
                orig.grad = None
            elif orig.grad is not None:
                orig.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        for orig, master in self._pairs:
            master.grad = None if orig.grad is None else orig.grad.detach().float()
        self.opt.step()
        for orig, master in self._pairs:
            if orig.grad is not None:
                orig.copy_(master)


class LoopedQwen(nn.Module):
    """Arm B control: loops ``layers[prelude:mid_end]`` ``K`` times with zero extra parameters and no BitWalk cell."""

    def __init__(self, qwen_lm: nn.Module, prelude: int = 10, mid_end: int = 14):
        super().__init__()
        body = qwen_lm.model if hasattr(qwen_lm, "model") else qwen_lm
        cfg = body.config
        if not (0 <= prelude < mid_end <= cfg.num_hidden_layers):
            raise ValueError(f"Invalid split prelude={prelude}, mid_end={mid_end}, num_layers={cfg.num_hidden_layers}")
        self.lm = qwen_lm
        self.body = body
        self.config = cfg
        self.prelude, self.mid_end = prelude, mid_end

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        K: int = 2,
        cache: DesignDCache | None = None,
        use_cache: bool = False,
        use_checkpoint: bool = False,
        interventions: dict[str, bool] | None = None,
        return_deep: bool = False,
        **_,
    ) -> UnifiedOutput:
        from torch.utils.checkpoint import checkpoint
        from transformers.cache_utils import DynamicCache

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if K < 1:
            raise ValueError("K must be >= 1")
        if interventions and interventions.get("disable_recurrence", False):
            K = 1
        if inputs_embeds is None:
            inputs_embeds = self.body.embed_tokens(input_ids)
        _, n, _ = inputs_embeds.shape
        if use_cache and cache is None:
            cache = DesignDCache(prelude=DynamicCache(), middle=[DynamicCache() for _ in range(K)], coda=DynamicCache())
        elif use_cache and cache is not None and len(cache.middle) != K:
            raise ValueError(f"Cache was created for K={len(cache.middle)}, got K={K}")
        pos_start = cache.seq_len() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(pos_start, pos_start + n, device=inputs_embeds.device).unsqueeze(0)
        pos_emb = self.body.rotary_emb(inputs_embeds, position_ids)

        h = run_qwen_slice(
            self.body, self.config, 0, self.prelude, inputs_embeds, attention_mask,
            position_ids, pos_emb, cache.prelude if cache is not None else None, use_cache,
        )
        deep_hiddens: list[torch.Tensor] = []
        for k in range(K):
            mid_cache = cache.middle[k] if cache is not None else None
            if use_checkpoint and self.training and not use_cache:
                h = checkpoint(
                    lambda h_in: run_qwen_slice(
                        self.body, self.config, self.prelude, self.mid_end, h_in, attention_mask,
                        position_ids, pos_emb, None, False,
                    ),
                    h, use_reentrant=False,
                )
            else:
                h = run_qwen_slice(
                    self.body, self.config, self.prelude, self.mid_end, h, attention_mask,
                    position_ids, pos_emb, mid_cache, use_cache,
                )
            if return_deep:
                deep_hiddens.append(self.body.norm(h))
        h = run_qwen_slice(
            self.body, self.config, self.mid_end, self.config.num_hidden_layers, h, attention_mask,
            position_ids, pos_emb, cache.coda if cache is not None else None, use_cache,
        )
        return UnifiedOutput(self.body.norm(h), cache, [], [], None, deep_hiddens)


class MatchedMLPControl(nn.Module):
    """Parameter-matched (~4.88M at d=896) non-recurrent zero-init gated residual MLP for Arm A'."""

    def __init__(self, d: int = 896, hidden: int = 3032):
        super().__init__()
        self.norm = RMSNorm(d)
        self.net = nn.Sequential(nn.Linear(d, hidden, bias=False), nn.GELU(), nn.Linear(hidden, d, bias=False))
        self.g_out = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.g_out).to(x.dtype) * self.net(self.norm(x))


def _grad_norm(params: list[torch.nn.Parameter]) -> float:
    sq = sum(float(p.grad.detach().float().square().sum().item()) for p in params if p.grad is not None)
    return sq**0.5


def sample_program_with_trace(
    rng: random.Random, min_len: int, max_len: int, unseen_pair: bool = False
) -> tuple[str, str, int, list[str], list[int]]:
    """Generates ``(prompt, answer, x0, ops, trace)`` with exact intermediate mod-97 states after each op."""
    while True:
        x0 = rng.randint(1, 96)
        length = rng.randint(min_len, max_len)
        seq = [rng.choice(list(OPS)) for _ in range(length)]
        pairs = set(zip(seq, seq[1:]))
        has_held = bool(pairs & HELD_OUT_PAIRS)
        if unseen_pair == has_held:
            v = x0
            trace: list[int] = []
            for op in seq:
                v = OPS[op](v)
                trace.append(v)
            prompt = f"Start: {x0}. Ops: {' '.join(seq)}. Result: "
            return prompt, str(v), x0, seq, trace


def sample_program(rng: random.Random, min_len: int, max_len: int, unseen_pair: bool = False) -> tuple[str, str]:
    """Generates ``(prompt, answer)`` with modular register updates; holds out ``HELD_OUT_PAIRS`` from training."""
    prompt, ans, _, _, _ = sample_program_with_trace(rng, min_len, max_len, unseen_pair=unseen_pair)
    return prompt, ans


def sample_train_program_with_trace(
    rng: random.Random, min_len: int, max_len: int, exclude: set[str], max_tries: int = 10000
) -> tuple[str, str, int, list[str], list[int]]:
    """Samples an in-distribution training program + exact trace guaranteed disjoint from ``exclude``."""
    for _ in range(max_tries):
        item = sample_program_with_trace(rng, min_len, max_len, unseen_pair=False)
        if item[0] not in exclude:
            return item
    raise RuntimeError(f"Failed to draw a non-excluded training program after {max_tries} tries")


def sample_train_program(
    rng: random.Random, min_len: int, max_len: int, exclude: set[str], max_tries: int = 10000
) -> tuple[str, str]:
    """Samples an in-distribution training program guaranteed disjoint from ``exclude`` (eval prompts)."""
    prompt, ans, _, _, _ = sample_train_program_with_trace(rng, min_len, max_len, exclude, max_tries=max_tries)
    return prompt, ans


def verify_program_trace(x0: int, seq: list[str], trace: list[int]) -> bool:
    """Exact deterministic verifier checking every intermediate modular register transition."""
    if len(seq) != len(trace):
        return False
    v = x0
    for op, pred in zip(seq, trace):
        if op not in OPS:
            return False
        v = OPS[op](v)
        if int(pred) != v:
            return False
    return True


def op_token_positions(tok, x0: int, seq: list[str]) -> list[int]:
    """Returns the causal token index corresponding to each op ``seq[t]`` inside the prompt."""
    pos = []
    for t in range(len(seq)):
        prefix = f"Start: {x0}. Ops: {' '.join(seq[: t + 1])}"
        pos.append(len(tok(prefix, add_special_tokens=False).input_ids) - 1)
    return pos


def per_seq_ce(hidden: torch.Tensor, lm_head_weight: torch.Tensor, shift_lbl: torch.Tensor, chunk_toks: int = 256) -> torch.Tensor:
    """Exact FP32 chunked mean CE per sequence ``(B,)`` using ``fused_online_ce_sum`` (zero ``(B, L, V)`` buffer)."""
    return torch.stack(
        [chunked_ce(hidden[b : b + 1], lm_head_weight, shift_lbl[b : b + 1], chunk_toks=chunk_toks)
         for b in range(hidden.shape[0])],
        dim=0,
    )


def self_distill_loss(deep_hiddens: list[torch.Tensor]) -> torch.Tensor:
    """Pulls earlier recurrent-loop representations toward the deepest ``K`` loop (detached teacher, zero ``lm_head`` cost)."""
    if len(deep_hiddens) < 2:
        return deep_hiddens[0].new_zeros((), dtype=torch.float32) if deep_hiddens else torch.zeros(())
    teacher = deep_hiddens[-1].detach().float()
    return sum((1.0 - F.cosine_similarity(hk.float(), teacher, dim=-1)).mean() for hk in deep_hiddens[:-1]) / (len(deep_hiddens) - 1)


def state_supervision_loss(
    hidden: torch.Tensor, probe: nn.Module, batch_positions: list[list[int]], batch_traces: list[list[int]]
) -> torch.Tensor:
    """Strictly causal step-by-step intermediate-state CE loss (T× denser supervision than final answer token)."""
    hs, ys = [], []
    for b, (positions, trace) in enumerate(zip(batch_positions, batch_traces)):
        for p, v in zip(positions, trace):
            hs.append(hidden[b, p])
            ys.append(v)
    if not hs:
        return hidden.new_zeros((), dtype=torch.float32)
    h_cat = torch.stack(hs, dim=0).float()
    y_cat = torch.tensor(ys, device=hidden.device, dtype=torch.int64)
    return F.cross_entropy(probe(h_cat), y_cat)


def _prompt_len(prompt: str) -> int:
    return len(prompt.split("Ops: ", 1)[1].split(".", 1)[0].split())


def build_split(
    seed: str,
    n: int,
    min_len: int,
    max_len: int,
    unseen_pair: bool = False,
    exclude: set[str] | None = None,
    max_per_len: dict[int, int] | None = None,
) -> list[tuple[str, str]]:
    rng, seen, rows = random.Random(seed), set(exclude or ()), []
    counts = {length: 0 for length in range(min_len, max_len + 1)}
    while len(rows) < n:
        avail = [
            length
            for length in range(min_len, max_len + 1)
            if max_per_len is None or counts[length] < max_per_len[length]
        ]
        if not avail:
            raise ValueError(f"Requested {n} prompts exceeds per-length caps {max_per_len}")
        length = rng.choice(avail)
        p, a = sample_program(rng, length, length, unseen_pair=unseen_pair)
        if p not in seen:
            seen.add(p)
            counts[length] += 1
            rows.append((p, a))
    return rows


def build_splits(n_eval: int, n_val: int | None = None) -> dict[str, list[tuple[str, str]]]:
    n_val = min(VAL_SIZE, n_eval) if n_val is None else n_val
    total = n_val + n_eval
    if total > sum(MAX_EVAL_PER_LEN.values()):
        raise ValueError(
            f"validation ({n_val}) + in_dist ({n_eval}) exceeds 25% cap ({sum(MAX_EVAL_PER_LEN.values())})"
        )
    # Split the 25% per-length cap proportionally so validation and in_dist keep the same length mix.
    val_cap = {length: (cap * n_val) // max(1, total) for length, cap in MAX_EVAL_PER_LEN.items()}
    deficit = max(0, n_val - sum(val_cap.values()))
    for length in (4, 3, 2, 1):
        add = min(deficit, MAX_EVAL_PER_LEN[length] - val_cap[length])
        val_cap[length] += add
        deficit -= add
    val_rows = build_split("eval-val", n_val, 1, 4, unseen_pair=False, max_per_len=val_cap)
    used = {length: 0 for length in MAX_EVAL_PER_LEN}
    for p, _ in val_rows:
        used[_prompt_len(p)] += 1
    id_cap = {length: MAX_EVAL_PER_LEN[length] - used[length] for length in MAX_EVAL_PER_LEN}
    id_rows = build_split(
        "eval-id", n_eval, 1, 4, unseen_pair=False, exclude={p for p, _ in val_rows}, max_per_len=id_cap
    )
    return {
        "validation": val_rows,
        "in_dist": id_rows,
        "unseen_pair": build_split("eval-comp", n_eval, 2, 4, unseen_pair=True),
        "depth_extrap": build_split("eval-deep", n_eval, 5, 8, unseen_pair=False),
    }


def choose_k(val_eval: dict[str, dict], ks: Sequence[int] = (1, 2, 4)) -> int:
    # sorted() makes max() keep the smaller K on exact ties.
    return max(sorted(ks), key=lambda k: val_eval[f"K={k}"]["acc"])


def mcnemar(hits_a: Sequence[bool], hits_b: Sequence[bool]) -> tuple[int, int, float]:
    """Exact two-sided binomial McNemar test on paired boolean outcomes."""
    if len(hits_a) != len(hits_b):
        raise ValueError(f"Mismatched hit lengths: {len(hits_a)} vs {len(hits_b)}")
    only_a = sum(bool(a) and not bool(b) for a, b in zip(hits_a, hits_b))
    only_b = sum(bool(b) and not bool(a) for a, b in zip(hits_a, hits_b))
    n = only_a + only_b
    if n == 0:
        return 0, 0, 1.0
    k = min(only_a, only_b)
    # Integer division avoids float overflow when n >= 1024.
    p = min(1.0, (2 * sum(math.comb(n, i) for i in range(k + 1))) / (1 << n))
    return only_a, only_b, p


def make_model(model_id: str, arm: str, chunk_size: int, allow_download: bool, quant_mode: str = "ste") -> tuple:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = {"local_files_only": not allow_download}
    tok = AutoTokenizer.from_pretrained(model_id, **local)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **local).to("cuda")
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    lm = get_peft_model(base, lora_cfg)
    if arm == "A":
        return tok, lm, None
    if arm == "A_prime":
        base_m = lm.base_model.model.model
        mlp = MatchedMLPControl(base_m.config.hidden_size).to(device=base_m.embed_tokens.weight.device, dtype=base_m.embed_tokens.weight.dtype)
        # Hook after layer 13 (matching Design D's mid_end=14 boundary).
        base_m.layers[13].register_forward_hook(lambda _m, _a, out: (mlp(out[0]), *out[1:]) if isinstance(out, tuple) else mlp(out))
        return tok, lm, mlp
    if arm == "B":
        return tok, lm, LoopedQwen(lm.base_model.model, prelude=10, mid_end=14)
    mode = "continuous" if arm == "C" else "hybrid"
    wrapped = UnifiedQwenDesignD(
        lm.base_model.model, prelude=10, mid_end=14, d_w=256, heads=8, m_b=4, m_c=4, d_code=256,
        mode=mode, chunk_size=chunk_size, share_mid_kv=False, quant_mode=quant_mode,
    )
    return tok, lm, wrapped


def collate_qa(tok, pairs: list[tuple[str, str]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eos = tok.eos_token_id
    p_ids = [tok(p, add_special_tokens=False).input_ids for p, _ in pairs]
    a_ids = [tok(a, add_special_tokens=False).input_ids + [eos] for _, a in pairs]
    rows = [p + a for p, a in zip(p_ids, a_ids)]
    labels = [[-100] * len(p) + a for p, a in zip(p_ids, a_ids)]
    wide = max(map(len, rows))
    ids = torch.tensor([r + [eos] * (wide - len(r)) for r in rows], device=device)
    lbl = torch.tensor([l + [-100] * (wide - len(l)) for l in labels], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (wide - len(r)) for r in rows], device=device)
    return ids, lbl, mask


@torch.no_grad()
def evaluate_split(tok, lm, wrapped, rows: list[tuple[str, str]], K: int, iv: dict[str, bool], batch: int = 32) -> dict:
    device = next(lm.parameters()).device
    correct, metrics = [], []
    lm.eval()
    if wrapped is not None:
        wrapped.eval()
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        p_ids = [tok(p, add_special_tokens=False).input_ids for p, _ in chunk]
        # Left-pad prompts for batched greedy generation.
        wide = max(map(len, p_ids))
        eos = tok.eos_token_id
        ids = torch.tensor([[eos] * (wide - len(p)) + p for p in p_ids], device=device)
        mask = torch.tensor([[0] * (wide - len(p)) + [1] * len(p) for p in p_ids], device=device)
        cur_ids, cur_mask = ids, mask
        made = [[] for _ in chunk]
        for step_idx in range(6):
            if wrapped is None or isinstance(wrapped, MatchedMLPControl):
                logits = lm(input_ids=cur_ids, attention_mask=cur_mask, logits_to_keep=1).logits[:, -1]
            else:
                out = wrapped(input_ids=cur_ids, attention_mask=cur_mask, K=K, interventions=iv)
                logits = F.linear(out.hidden[:, -1], wrapped.lm.lm_head.weight)
                if step_idx == 0 and out.z_by_k:
                    metrics.append(workspace_metrics(out.codes_by_k[-1], out.z_by_k[-1]))
            nxt = logits.argmax(dim=-1)
            for b, tid in enumerate(nxt.tolist()):
                made[b].append(tid)
            cur_ids = torch.cat([cur_ids, nxt[:, None]], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones_like(nxt[:, None])], dim=1)
        for (_, truth), toks in zip(chunk, made):
            if eos in toks:
                toks = toks[: toks.index(eos)]
            correct.append(tok.decode(toks).strip() == truth)
    summary = {"acc": sum(correct) / len(correct), "hits": correct}
    if metrics:
        for k in metrics[0]:
            summary[k] = sum(m[k] for m in metrics) / len(metrics)
    return summary


def train_arm(arm: str, seed: int, args) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    tok, lm, wrapped = make_model(args.model_id, arm, args.chunk_size, args.allow_download, quant_mode=args.quant_mode)
    lm.train()
    if wrapped is not None:
        wrapped.train()
    device = next(lm.parameters()).device
    is_design_d = isinstance(wrapped, UnifiedQwenDesignD)
    is_looped = isinstance(wrapped, (UnifiedQwenDesignD, LoopedQwen))
    d_llm = lm.base_model.model.config.hidden_size
    state_probe = nn.Linear(d_llm, 97).to(device=device, dtype=torch.float32) if args.w_state > 0 else None
    lora_params = [p for p in lm.parameters() if p.requires_grad]
    extra_params = (
        list(wrapped.cell.parameters()) if is_design_d
        else (list(wrapped.parameters()) if isinstance(wrapped, MatchedMLPControl) else [])
    )
    probe_params = list(state_probe.parameters()) if state_probe is not None else []
    params = lora_params + extra_params + probe_params
    opt = MasterAdamW(params, lr=args.lr)
    rng = random.Random(f"train-{seed}")

    splits = build_splits(args.n_eval)
    forbidden = {p for p, _ in splits["validation"]} | {p for p, _ in splits["in_dist"]}

    need_deep = args.w_deep > 0 or args.w_distill > 0 or (is_design_d and args.w_halt > 0)
    k_choices = tuple(range(args.k_min, args.k_max + 1))
    s_a = int(args.steps * 0.2)
    s_b = int(args.steps * 0.5)
    logs = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        items = [sample_train_program_with_trace(rng, 1, 4, forbidden) for _ in range(args.batch)]
        pairs = [(p, a) for p, a, _, _, _ in items]
        ids, lbl, mask = collate_qa(tok, pairs, device)
        shift_lbl = lbl[:, 1:]
        out = None
        h_for_probe = None
        if not is_looped:
            h_full = lm.base_model.model.model(input_ids=ids, attention_mask=mask).last_hidden_state
            h = h_full[:, :-1]
            loss = chunked_ce(h, lm.base_model.model.lm_head.weight, shift_lbl, chunk_toks=256)
            h_mid_rms = float(h_full.detach().float().square().mean().sqrt().item())
            h_for_probe = h_full
        else:
            force_cont = is_design_d and (step <= s_a)
            K = min(max(2, args.k_min), args.k_max) if step <= s_b else rng.choice(k_choices)
            kw = {"force_continuous": force_cont} if is_design_d else {}
            out = wrapped(
                input_ids=ids, attention_mask=mask, K=K, use_checkpoint=True, return_deep=need_deep, **kw
            )
            lm_head_w = wrapped.lm.lm_head.weight
            loss = chunked_ce(out.hidden[:, :-1], lm_head_w, shift_lbl, chunk_toks=256)
            h_mid_rms = float(out.hidden.detach().float().square().mean().sqrt().item())
            h_for_probe = out.hidden
            if is_design_d and not force_cont and out.z_by_k:
                reg = stage_b_losses(out.z_by_k[-1], tau_min=1.5, tau_max=4.0, w_margin=0.1, w_decorr=0.1, w_align=0.0)
                loss = loss + reg["total"]
            if args.w_deep > 0 and len(out.deep_hiddens) > 1:
                l_deep = sum(
                    chunked_ce(hk[:, :-1], lm_head_w, shift_lbl, chunk_toks=256) for hk in out.deep_hiddens[:-1]
                ) / (len(out.deep_hiddens) - 1)
                loss = loss + args.w_deep * l_deep
            if args.w_distill > 0 and len(out.deep_hiddens) > 1:
                loss = loss + args.w_distill * self_distill_loss(out.deep_hiddens)
            if is_design_d and args.w_halt > 0 and out.halt_probs is not None and len(out.deep_hiddens) >= 2:
                losses_k = torch.stack(
                    [per_seq_ce(hk[:, :-1], lm_head_w, shift_lbl, chunk_toks=256) for hk in out.deep_hiddens], dim=1
                )
                # Ensure at least one intermediate step k in [k_min, K-2] remains free so halt_head receives gradient.
                loss = loss + args.w_halt * stage_d_halt_loss(losses_k, out.halt_probs, K_min=min(2, max(0, K - 2)))
        if state_probe is not None and h_for_probe is not None:
            b_pos = [op_token_positions(tok, x0, seq) for _, _, x0, seq, _ in items]
            b_tr = [tr for _, _, _, _, tr in items]
            loss = loss + args.w_state * state_supervision_loss(h_for_probe, state_probe, b_pos, b_tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn_lora = _grad_norm(lora_params)
        gn_extra = _grad_norm(extra_params) if extra_params else 0.0
        gn_total = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        opt.step()
        if step == 1 or step % max(1, args.steps // 10) == 0:
            row = {
                "step": step, "loss": round(loss.item(), 4), "sec": round(time.time() - t0),
                "gn_total": round(gn_total, 4), "gn_lora": round(gn_lora, 4),
                "gn_extra": round(gn_extra, 4), "h_rms": round(h_mid_rms, 4),
            }
            if is_design_d:
                row["g_out"] = round(wrapped.cell.g_out.item(), 4)
                if out is not None and out.z_by_k and out.codes_by_k:
                    wm = workspace_metrics(out.codes_by_k[-1], out.z_by_k[-1])
                    row.update({k: round(v, 3) if isinstance(v, float) else v for k, v in wm.items()})
                if args.log_rho and out is not None:
                    h_s = out.hidden.detach()
                    row["rho_hat"] = round(estimate_cell_spectral_norm(wrapped.cell, h_s, h_s, m_mask=mask, n_iter=3), 3)
            elif isinstance(wrapped, MatchedMLPControl):
                row["g_out"] = round(wrapped.g_out.item(), 4)
            logs.append(row)
            print(f"  arm={arm} seed={seed}: {row}", flush=True)

    ks = (2,) if not is_looped else (1, 2, 4)
    eval_out: dict[str, dict] = {}
    for sname, srows in splits.items():
        eval_out[sname] = {f"K={k}": evaluate_split(tok, lm, wrapped, srows, k, {}) for k in ks}
    chosen_k = choose_k(eval_out["validation"], ks)
    if is_design_d:
        eval_out["interventions"] = {
            iv_name: {
                k2: v
                for k2, v in evaluate_split(
                    tok,
                    lm,
                    wrapped,
                    splits["unseen_pair"][: min(256, args.n_eval)],
                    chosen_k,
                    {} if iv_name == "none" else {iv_name: True},
                ).items()
                if k2 != "hits"
            }
            for iv_name in INTERVENTION_NAMES
        }
    return {
        "arm": arm,
        "seed": seed,
        "chosen_k": chosen_k,
        "trainable": param_count(params),
        "extra_params": param_count(extra_params),
        "logs": logs,
        "eval": eval_out,
    }


def profile_hardware(args) -> dict:
    """Measures real peak VRAM, fwd+bwd step ms, and cached 1-token decode ms/tok on the local GPU."""
    rows = []
    for chunk_size in (1, 16):
        tok, lm, wrapped = make_model(args.model_id, "D", chunk_size, args.allow_download)
        device = next(lm.parameters()).device
        params = [p for p in lm.parameters() if p.requires_grad] + list(wrapped.cell.parameters())
        for L in (128, 256, 512, 1024):
            for K in (1, 2, 4):
                # 1. Single-token cached autoregressive decode latency at context length L
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                entry = {"chunk_size": chunk_size, "L": L, "K": K}
                try:
                    x_pref = torch.randint(0, 1000, (1, L), device=device)
                    x_next = torch.randint(0, 1000, (1, 1), device=device)
                    with torch.no_grad():
                        pref = wrapped(input_ids=x_pref, K=K, use_cache=True)
                        cache = pref.cache
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        n_tok = 8
                        for _ in range(n_tok):
                            step = wrapped(input_ids=x_next, K=K, cache=cache, use_cache=True)
                            cache = step.cache
                        torch.cuda.synchronize()
                        entry["decode_ms_per_tok"] = round((time.perf_counter() - t0) * 1000 / n_tok, 2)
                        entry["decode_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                except torch.OutOfMemoryError:
                    entry["decode_error"] = "OOM"
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                # 2. Checkpointed fwd+bwd training step (B=4 safe default; B=16 if room)
                for B in (4, 16):
                    try:
                        wrapped.train()
                        x = torch.randint(0, 1000, (B, L), device=device)
                        y = torch.randint(0, 1000, (B, L - 1), device=device)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        out = wrapped(input_ids=x, K=K, use_checkpoint=True)
                        loss = chunked_ce(out.hidden[:, :-1], wrapped.lm.lm_head.weight, y, chunk_toks=256)
                        loss.backward()
                        torch.cuda.synchronize()
                        entry[f"train_b{B}_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                        entry[f"train_b{B}_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                        for p in params:
                            p.grad = None
                    except torch.OutOfMemoryError:
                        entry[f"train_b{B}_error"] = "OOM"
                        torch.cuda.empty_cache()
                rows.append(entry)
                print(" ", entry, flush=True)
        del wrapped, lm
        torch.cuda.empty_cache()
    return {"model_id": args.model_id, "gpu": torch.cuda.get_device_name(), "rows": rows}


def _comparable_args(args_dict: dict) -> dict:
    return {k: v for k, v in args_dict.items() if k not in ("arms", "seeds")}


def _chosen_entry(run: dict, split: str) -> dict:
    return run["eval"][split][f"K={run['chosen_k']}"]


def format_report(records: list[dict]) -> str:
    lines = ["# Unified Cell Benchmark", "", "## Mean Accuracy (Chosen K)", ""]
    lines.append("| Arm | " + " | ".join(EVAL_SPLITS) + " | Seeds |")
    lines.append("| --- | " + " | ".join("---" for _ in EVAL_SPLITS) + " | --- |")
    present_arms = [a for a in ARMS if any(r["arm"] == a for r in records)]
    for arm in present_arms:
        arm_runs = [r for r in records if r["arm"] == arm]
        means = [
            f"{sum(_chosen_entry(r, s)['acc'] for r in arm_runs) / len(arm_runs):.4f}"
            for s in EVAL_SPLITS
        ]
        seeds_str = ",".join(str(r["seed"]) for r in sorted(arm_runs, key=lambda r: r["seed"]))
        lines.append(f"| {arm} | " + " | ".join(means) + f" | {seeds_str} |")

    lines.extend(["", "## Per-Run Accuracy (All K; `*` = chosen on validation)", ""])
    lines.append("| Arm | Seed | Chosen K | " + " | ".join(EVAL_SPLITS) + " |")
    lines.append("| --- | --- | --- | " + " | ".join("---" for _ in EVAL_SPLITS) + " |")
    ordered = sorted(records, key=lambda r: (ARMS.index(r["arm"]) if r["arm"] in ARMS else 99, r["seed"]))
    for r in ordered:
        ck = r["chosen_k"]
        cells = []
        for s in EVAL_SPLITS:
            parts = []
            for k_label, vals in sorted(r["eval"][s].items(), key=lambda kv: int(kv[0].split("=")[1])):
                mark = "*" if k_label == f"K={ck}" else ""
                parts.append(f"{k_label}{mark}: {vals['acc']:.4f}")
            cells.append(", ".join(parts))
        lines.append(f"| {r['arm']} | {r['seed']} | {ck} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Paired McNemar Comparisons (Chosen K)", ""])
    by_key = {(r["arm"], r["seed"]): r for r in records}
    seeds = sorted({r["seed"] for r in records})
    comp_rows = []
    for split in ("unseen_pair", "depth_extrap"):
        for seed in seeds:
            run_d = by_key.get(("D", seed))
            if run_d is None:
                continue
            d_entry = _chosen_entry(run_d, split)
            for other in ("C", "B", "A"):
                run_o = by_key.get((other, seed))
                if run_o is None:
                    continue
                o_entry = _chosen_entry(run_o, split)
                only_d, only_o, p = mcnemar(d_entry["hits"], o_entry["hits"])
                comp_rows.append(
                    f"| {split} | {seed} | D vs {other} | {run_d['chosen_k']} | {run_o['chosen_k']} "
                    f"| {d_entry['acc']:.4f} | {o_entry['acc']:.4f} | {only_d} | {only_o} | {p:.4g} |"
                )
    if comp_rows:
        lines.append("| Split | Seed | Pair | D K | Other K | D acc | Other acc | D-only | Other-only | p |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        lines.extend(comp_rows)
    else:
        lines.append("_No paired D vs C/B/A runs available._")

    lines.extend([
        "",
        "Note: Three seeds are few, so run-to-run variation is only roughly estimated; "
        "a McNemar p-value covers the test questions for one trained pair, not the luck of training.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--n_eval", type=int, default=1500, help="McNemar-powered default (>=1301 for +3pp @ 80%% power)")
    parser.add_argument("--chunk_size", type=int, default=1, help="1=Topology 2 per-token causal, >1=Topology 6 chunked (16 recommended for scaling)")
    parser.add_argument("--quant_mode", default="ste", choices=["ste", "rotation"], help="Discrete estimator: sigmoid-STE or SO(N) rotation trick")
    parser.add_argument("--w_deep", type=float, default=0.0, help="Intermediate-loop CE deep supervision weight (0=off)")
    parser.add_argument("--w_distill", type=float, default=0.0, help="High-K to low-K self-distillation cosine weight (0=off)")
    parser.add_argument("--w_state", type=float, default=0.0, help="Causal per-op intermediate-state probe CE weight (0=off)")
    parser.add_argument("--w_halt", type=float, default=0.0, help="Stage D PonderNet+Ouro adaptive halting loss weight (0=off)")
    parser.add_argument("--k_min", type=int, default=1, help="Minimum recurrent depth sampled in Stage C")
    parser.add_argument("--k_max", type=int, default=4, help="Maximum recurrent depth sampled in Stage C")
    parser.add_argument("--log_rho", action="store_true", help="Log power-iteration cell Jacobian spectral norm rho_hat")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--allow_download", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="CPU-only dataset & config verification without loading LLM")
    parser.add_argument("--profile", action="store_true", help="Measure real VRAM, train ms/step, and cached decode ms/tok")
    parser.add_argument("--out", default="results/unified_cell_p1")
    args = parser.parse_args(argv)
    if not (1 <= args.k_min <= args.k_max):
        parser.error(f"Require 1 <= k_min ({args.k_min}) <= k_max ({args.k_max})")

    if args.dry_run:
        splits = build_splits(args.n_eval)
        forbidden = {p for p, _ in splits["validation"]} | {p for p, _ in splits["in_dist"]}
        rng = random.Random("dry-run")
        sample_tr = [sample_train_program_with_trace(rng, 1, 4, forbidden) for _ in range(256)]
        mlp_p = param_count(MatchedMLPControl(896).parameters())
        print(json.dumps({
            "dry_run": True,
            "args": vars(args),
            "arm_a_prime_mlp_params": mlp_p,
            "eval_val_count": len(splits["validation"]),
            "eval_id_count": len(splits["in_dist"]),
            "train_eval_overlap": len({p for p, *_ in sample_tr} & forbidden),
            "trace_verified": all(verify_program_trace(x0, seq, tr) for _, _, x0, seq, tr in sample_tr),
            "sample_val": splits["validation"][0],
            "sample_id": splits["in_dist"][0],
            "sample_comp": splits["unseen_pair"][0],
            "sample_deep": splits["depth_extrap"][0],
        }, indent=2))
        return

    dest = out_path(args.out)
    final_json = Path(f"{dest}.json")
    if final_json.exists():
        raise SystemExit(f"{final_json} already exists; choose another --out or remove it first.")

    cur_args = vars(args)
    partial_path = Path(f"{dest}.partial.json")
    records: list[dict] = []
    if not args.profile and partial_path.exists():
        old = json.loads(partial_path.read_text())
        old_cmp = _comparable_args(old.get("args", {}))
        cur_cmp = _comparable_args(cur_args)
        if old_cmp != cur_cmp:
            diff = sorted(k for k in set(old_cmp) | set(cur_cmp) if old_cmp.get(k) != cur_cmp.get(k))
            raise SystemExit(
                f"{partial_path} has different args for {diff}; resume with matching args or choose another --out."
            )
        records = list(old.get("runs", []))

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.8)

    if args.profile:
        prof = profile_hardware(args)
        save(dest, prof, text=f"# Hardware Profile\n\nGPU: {prof['gpu']}\n")
        print(f"Saved {dest}.json")
        return

    done = {(r["arm"], r["seed"]) for r in records}
    for seed in args.seeds:
        for arm in args.arms:
            if (arm, seed) in done:
                print(f"Skipping finished arm={arm} seed={seed}", flush=True)
                continue
            records.append(train_arm(arm, seed, args))
            done.add((arm, seed))
            save(dest, {"args": cur_args, "runs": records})
    save(dest, {"args": cur_args, "runs": records}, text=format_report(records))
    print(f"Saved {dest}.json and {dest}.md")


if __name__ == "__main__":
    main()
