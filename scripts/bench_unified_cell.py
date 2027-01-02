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
import itertools
import json
import math
import random
import sys
import time
from collections import defaultdict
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
    chunked_ce_per_seq,
    estimate_cell_spectral_norm,
    run_qwen_slice,
    stage_b_losses,
    stage_d_halt_loss,
    workspace_metrics,
)
from common import out_path, param_count, save  # noqa: E402

ARMS = ("A", "A_prime", "B", "C", "D")
TASKS = ("mod97", "s5", "multireg")
# Operation alphabet for compositional state-machine tasks (disjoint from Version 2 & meanings.py equations).
OPS = {
    "A": lambda v: (v + 3) % 97,
    "B": lambda v: (v * 2 + 1) % 97,
    "C": lambda v: (v - 5) % 97,
    "D": lambda v: (v * 3) % 97,
}
# Barrington NC^1-complete non-solvable group S_5 (120 elements; 4 generators).
S5_PERMS = list(itertools.permutations(range(5)))
S5_IDX = {p: i for i, p in enumerate(S5_PERMS)}
S5_GENS = {
    "A": (1, 2, 3, 4, 0),
    "B": (1, 0, 2, 3, 4),
    "C": (0, 2, 3, 1, 4),
    "D": (0, 1, 2, 4, 3),
}
S5_MUL = {
    op: [S5_IDX[tuple(S5_PERMS[cur][g[i]] for i in range(5))] for cur in range(len(S5_PERMS))]
    for op, g in S5_GENS.items()
}
HELD_OUT_PAIRS = {("A", "D"), ("D", "B"), ("A", "C")}
VAL_SIZE = 500
VALID_SEQ_COUNTS = {1: 4, 2: 13, 3: 41, 4: 129}
DISTINCT_IN_DIST = {length: 96 * cnt for length, cnt in VALID_SEQ_COUNTS.items()}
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

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr


def lr_at_step(step: int, total_steps: int, base_lr: float, schedule: str) -> float:
    """Learning rate schedule: ``constant`` or linear-warmup + cosine decay to ``0.1 * base_lr``."""
    if schedule == "constant":
        return base_lr
    if schedule != "cosine":
        raise ValueError(f"Unknown lr_schedule {schedule!r}")
    warmup = max(1, int(0.05 * total_steps))
    if step <= warmup:
        return base_lr * step / warmup
    denom = max(1, total_steps - warmup)
    frac = min(1.0, max(0.0, (step - warmup) / denom))
    return base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * frac)))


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


def _step_multireg(v: tuple[int, ...], op: str) -> tuple[int, ...]:
    # No wrap-around: a ring of registers makes some operations merge states (A and C for even r, C for every r).
    left, right = (0, *v[:-1]), (*v[1:], 0)
    if op == "A":
        return tuple((x + n + 3) % 97 for x, n in zip(v, left))
    if op == "B":
        return tuple((x * 2 + n + 1) % 97 for x, n in zip(v, right))
    if op == "C":
        return tuple((x - n - 5) % 97 for x, n in zip(v, left))
    if op == "D":
        return tuple((x * 3 + n) % 97 for x, n in zip(v, right))
    raise ValueError(f"Unknown op {op!r}")


def _task_max_new_tokens(task: str, n_regs: int) -> int:
    if task == "s5":
        return 8
    if task == "multireg":
        return max(6, 4 * max(2, n_regs) + 2)
    return 6


def _task_max_eval_per_len(task: str, n_regs: int) -> dict[int, int]:
    if task == "s5":
        return {length: (120 * cnt) // 4 for length, cnt in VALID_SEQ_COUNTS.items()}
    if task == "multireg":
        r = max(2, n_regs)
        return {length: ((96**r) * cnt) // 4 for length, cnt in VALID_SEQ_COUNTS.items()}
    return dict(MAX_EVAL_PER_LEN)


def sample_program_with_trace(
    rng: random.Random,
    min_len: int,
    max_len: int,
    unseen_pair: bool = False,
    task: str = "mod97",
    n_regs: int = 2,
) -> tuple[str, str, int | tuple[int, ...], list[str], list]:
    """Generates ``(prompt, answer, x0, ops, trace)`` for ``mod97``, ``s5``, or coupled ``multireg``."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    r = max(2, n_regs)
    while True:
        length = rng.randint(min_len, max_len)
        seq = [rng.choice(list(OPS)) for _ in range(length)]
        pairs = set(zip(seq, seq[1:]))
        has_held = bool(pairs & HELD_OUT_PAIRS)
        if unseen_pair != has_held:
            continue
        if task == "mod97":
            x0 = rng.randint(1, 96)
            v = x0
            trace: list = []
            for op in seq:
                v = OPS[op](v)
                trace.append(v)
            prompt = f"Start: {x0}. Ops: {' '.join(seq)}. Result: "
            return prompt, str(v), x0, seq, trace
        if task == "s5":
            x0 = rng.randrange(len(S5_PERMS))
            v = x0
            trace = []
            for op in seq:
                v = S5_MUL[op][v]
                trace.append(v)
            init_s = "".join(map(str, S5_PERMS[x0]))
            ans_s = "".join(map(str, S5_PERMS[v]))
            prompt = f"Perm: {init_s}. Ops: {' '.join(seq)}. Result: "
            return prompt, ans_s, x0, seq, trace
        # task == "multireg"
        x0_t = tuple(rng.randint(1, 96) for _ in range(r))
        v_t = x0_t
        trace = []
        for op in seq:
            v_t = _step_multireg(v_t, op)
            trace.append(v_t)
        init_r = ",".join(map(str, x0_t))
        ans_r = ",".join(map(str, v_t))
        prompt = f"Regs: {init_r}. Ops: {' '.join(seq)}. Result: "
        return prompt, ans_r, x0_t, seq, trace


def sample_program(
    rng: random.Random,
    min_len: int,
    max_len: int,
    unseen_pair: bool = False,
    task: str = "mod97",
    n_regs: int = 2,
) -> tuple[str, str]:
    """Generates ``(prompt, answer)`` with modular/group register updates; holds out ``HELD_OUT_PAIRS`` from training."""
    prompt, ans, _, _, _ = sample_program_with_trace(
        rng, min_len, max_len, unseen_pair=unseen_pair, task=task, n_regs=n_regs
    )
    return prompt, ans


def sample_train_program_with_trace(
    rng: random.Random,
    min_len: int,
    max_len: int,
    exclude: set[str],
    max_tries: int = 10000,
    task: str = "mod97",
    n_regs: int = 2,
) -> tuple[str, str, int | tuple[int, ...], list[str], list]:
    """Samples an in-distribution training program + exact trace guaranteed disjoint from ``exclude``."""
    for _ in range(max_tries):
        item = sample_program_with_trace(rng, min_len, max_len, unseen_pair=False, task=task, n_regs=n_regs)
        if item[0] not in exclude:
            return item
    raise RuntimeError(f"Failed to draw a non-excluded training program after {max_tries} tries")


def sample_train_program(
    rng: random.Random,
    min_len: int,
    max_len: int,
    exclude: set[str],
    max_tries: int = 10000,
    task: str = "mod97",
    n_regs: int = 2,
) -> tuple[str, str]:
    """Samples an in-distribution training program guaranteed disjoint from ``exclude`` (eval prompts)."""
    prompt, ans, _, _, _ = sample_train_program_with_trace(
        rng, min_len, max_len, exclude, max_tries=max_tries, task=task, n_regs=n_regs
    )
    return prompt, ans


def verify_program_trace(
    x0: int | tuple[int, ...], seq: list[str], trace: list, task: str = "mod97"
) -> bool:
    """Exact deterministic verifier checking every intermediate transition for ``mod97``, ``s5``, or ``multireg``."""
    if len(seq) != len(trace):
        return False
    if task == "mod97":
        v = int(x0)  # type: ignore[arg-type]
        for op, pred in zip(seq, trace):
            if op not in OPS:
                return False
            v = OPS[op](v)
            if int(pred) != v:
                return False
        return True
    if task == "s5":
        v = int(x0)  # type: ignore[arg-type]
        if not (0 <= v < len(S5_PERMS)):
            return False
        for op, pred in zip(seq, trace):
            if op not in S5_MUL:
                return False
            v = S5_MUL[op][v]
            if int(pred) != v:
                return False
        return True
    if task == "multireg":
        if not isinstance(x0, tuple):
            return False
        v_t = tuple(int(c) for c in x0)
        for op, pred in zip(seq, trace):
            if op not in OPS or len(pred) != len(v_t):
                return False
            v_t = _step_multireg(v_t, op)
            if tuple(int(c) for c in pred) != v_t:
                return False
        return True
    raise ValueError(f"Unknown task {task!r}")


def op_token_positions(tok, x0, seq: list[str], prompt: str | None = None) -> list[int]:
    """Returns the causal token index corresponding to each op ``seq[t]`` inside the prompt."""
    head = prompt.split("Ops: ", 1)[0] if prompt is not None else f"Start: {x0}. "
    pos = []
    for t in range(len(seq)):
        prefix = f"{head}Ops: {' '.join(seq[: t + 1])}"
        pos.append(len(tok(prefix, add_special_tokens=False).input_ids) - 1)
    return pos


def per_seq_ce(hidden: torch.Tensor, lm_head_weight: torch.Tensor, shift_lbl: torch.Tensor, chunk_toks: int = 256) -> torch.Tensor:
    """Exact vectorized FP32 chunked mean CE per sequence ``(B,)`` using ``fused_online_ce_vec``."""
    return chunked_ce_per_seq(hidden, lm_head_weight, shift_lbl, chunk_toks=chunk_toks)


def self_distill_loss(deep_hiddens: list[torch.Tensor]) -> torch.Tensor:
    """Pulls earlier recurrent-loop representations toward the deepest ``K`` loop (detached teacher, zero ``lm_head`` cost)."""
    if len(deep_hiddens) < 2:
        return deep_hiddens[0].new_zeros((), dtype=torch.float32) if deep_hiddens else torch.zeros(())
    teacher = deep_hiddens[-1].detach().float()
    return sum((1.0 - F.cosine_similarity(hk.float(), teacher, dim=-1)).mean() for hk in deep_hiddens[:-1]) / (len(deep_hiddens) - 1)


def state_supervision_loss(
    hidden: torch.Tensor,
    probe: nn.Module,
    batch_positions: list[list[int]],
    batch_traces: list[list],
    task: str = "mod97",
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
    logits = probe(h_cat)
    if task == "multireg":
        r = len(ys[0])
        y_cat = torch.tensor(ys, device=hidden.device, dtype=torch.int64).reshape(-1)
        return F.cross_entropy(logits.reshape(-1, 97), y_cat)
    y_cat = torch.tensor(ys, device=hidden.device, dtype=torch.int64)
    return F.cross_entropy(logits, y_cat)


def fit_depth_scaling(acc_by_k: dict[int, float], eps: float = 1e-4) -> dict[str, float]:
    """OLS fit of ``log(max(1 - acc, eps)) = c - beta_k * log(K)`` across evaluated depths ``K``."""
    if len(acc_by_k) < 2:
        return {"beta_k": 0.0, "r2": 0.0, "delta_acc": 0.0}
    ks = sorted(acc_by_k)
    xs = [math.log(k) for k in ks]
    ys = [math.log(max(1.0 - acc_by_k[k], eps)) for k in ks]
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    sxx = sum((x - xm) ** 2 for x in xs)
    sxy = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    syy = sum((y - ym) ** 2 for y in ys)
    slope = sxy / sxx if sxx > 1e-12 else 0.0
    intercept = ym - slope * xm
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / syy if syy > 1e-12 else (1.0 if abs(sxy) <= 1e-12 else 0.0)
    return {
        "beta_k": round(-slope, 4),
        "r2": round(max(0.0, min(1.0, r2)), 4),
        "delta_acc": round(acc_by_k[ks[-1]] - acc_by_k[ks[0]], 4),
    }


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
    task: str = "mod97",
    n_regs: int = 2,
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
        p, a = sample_program(rng, length, length, unseen_pair=unseen_pair, task=task, n_regs=n_regs)
        if p not in seen:
            seen.add(p)
            counts[length] += 1
            rows.append((p, a))
    return rows


def build_splits(
    n_eval: int, n_val: int | None = None, task: str = "mod97", n_regs: int = 2
) -> dict[str, list[tuple[str, str]]]:
    n_val = min(VAL_SIZE, n_eval) if n_val is None else n_val
    total = n_val + n_eval
    caps = _task_max_eval_per_len(task, n_regs)
    if total > sum(caps.values()):
        raise ValueError(
            f"validation ({n_val}) + in_dist ({n_eval}) exceeds 25% cap ({sum(caps.values())})"
        )
    # Split the 25% per-length cap proportionally so validation and in_dist keep the same length mix.
    val_cap = {length: (cap * n_val) // max(1, total) for length, cap in caps.items()}
    deficit = max(0, n_val - sum(val_cap.values()))
    for length in (4, 3, 2, 1):
        add = min(deficit, caps[length] - val_cap[length])
        val_cap[length] += add
        deficit -= add
    val_rows = build_split(
        "eval-val", n_val, 1, 4, unseen_pair=False, max_per_len=val_cap, task=task, n_regs=n_regs
    )
    used = {length: 0 for length in caps}
    for p, _ in val_rows:
        used[_prompt_len(p)] += 1
    id_cap = {length: caps[length] - used[length] for length in caps}
    id_rows = build_split(
        "eval-id", n_eval, 1, 4, unseen_pair=False, exclude={p for p, _ in val_rows},
        max_per_len=id_cap, task=task, n_regs=n_regs,
    )
    return {
        "validation": val_rows,
        "in_dist": id_rows,
        "unseen_pair": build_split("eval-comp", n_eval, 2, 4, unseen_pair=True, task=task, n_regs=n_regs),
        "depth_extrap": build_split("eval-deep", n_eval, 5, 8, unseen_pair=False, task=task, n_regs=n_regs),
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


def make_model(
    model_id: str,
    arm: str,
    chunk_size: int,
    allow_download: bool,
    quant_mode: str = "ste",
    use_step_emb: bool = False,
) -> tuple:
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
        mode=mode, chunk_size=chunk_size, share_mid_kv=False, quant_mode=quant_mode, use_step_emb=use_step_emb,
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
def evaluate_split(
    tok, lm, wrapped, rows: list[tuple[str, str]], K: int, iv: dict[str, bool], batch: int = 32, max_new_tokens: int = 6
) -> dict:
    """Zero-padding length-bucketed cached greedy eval (exact for any ``chunk_size`` & preserves ``rows`` order)."""
    if not rows:
        return {"acc": 0.0, "hits": []}
    device = next(lm.parameters()).device
    eos = tok.eos_token_id
    correct = [False] * len(rows)
    metric_sums: dict[str, float] = {}
    metric_weight = 0
    lm.eval()
    if wrapped is not None:
        wrapped.eval()

    all_p_ids = [tok(p, add_special_tokens=False).input_ids for p, _ in rows]
    buckets: dict[int, list[int]] = defaultdict(list)
    for idx, p_ids in enumerate(all_p_ids):
        buckets[len(p_ids)].append(idx)

    is_plain = wrapped is None or isinstance(wrapped, MatchedMLPControl)
    for p_len in sorted(buckets):
        idxs_all = buckets[p_len]
        for i in range(0, len(idxs_all), batch):
            idxs = idxs_all[i : i + batch]
            ids = torch.tensor([all_p_ids[j] for j in idxs], device=device)
            made = [[] for _ in idxs]
            done = [False] * len(idxs)
            cache = None
            cur_ids = ids
            for step_idx in range(max_new_tokens):
                if is_plain:
                    out_lm = lm(input_ids=cur_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    logits = out_lm.logits[:, -1]
                    cache = out_lm.past_key_values
                else:
                    out = wrapped(input_ids=cur_ids, K=K, cache=cache, use_cache=True, interventions=iv)
                    logits = F.linear(out.hidden[:, -1], wrapped.lm.lm_head.weight)
                    cache = out.cache
                    if step_idx == 0 and out.z_by_k:
                        wm = workspace_metrics(out.codes_by_k[-1], out.z_by_k[-1])
                        w_sz = len(idxs)
                        for k2, v2 in wm.items():
                            metric_sums[k2] = metric_sums.get(k2, 0.0) + v2 * w_sz
                        metric_weight += w_sz
                nxt = logits.argmax(dim=-1)
                for b, tid in enumerate(nxt.tolist()):
                    if not done[b]:
                        made[b].append(tid)
                        if tid == eos:
                            done[b] = True
                if all(done):
                    break
                cur_ids = nxt[:, None]
            for orig_idx, toks in zip(idxs, made):
                if eos in toks:
                    toks = toks[: toks.index(eos)]
                correct[orig_idx] = tok.decode(toks).strip() == rows[orig_idx][1]

    summary: dict = {"acc": sum(correct) / len(correct), "hits": correct}
    if metric_weight > 0:
        for k2, total_v in metric_sums.items():
            summary[k2] = total_v / metric_weight
    return summary


def train_arm(arm: str, seed: int, args) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    task = getattr(args, "task", "mod97")
    n_regs = getattr(args, "n_regs", 2)
    lr_schedule = getattr(args, "lr_schedule", "constant")
    step_emb = getattr(args, "step_emb", False)
    eval_ks = tuple(getattr(args, "eval_ks", (1, 2, 4)))
    if step_emb:
        tok, lm, wrapped = make_model(
            args.model_id, arm, args.chunk_size, args.allow_download, quant_mode=args.quant_mode, use_step_emb=True
        )
    else:
        tok, lm, wrapped = make_model(args.model_id, arm, args.chunk_size, args.allow_download, quant_mode=args.quant_mode)
    lm.train()
    if wrapped is not None:
        wrapped.train()
    device = next(lm.parameters()).device
    is_design_d = isinstance(wrapped, UnifiedQwenDesignD)
    is_looped = isinstance(wrapped, (UnifiedQwenDesignD, LoopedQwen))
    d_llm = lm.base_model.model.config.hidden_size
    probe_dim = 120 if task == "s5" else (max(2, n_regs) * 97 if task == "multireg" else 97)
    state_probe = nn.Linear(d_llm, probe_dim).to(device=device, dtype=torch.float32) if args.w_state > 0 else None
    lora_params = [p for p in lm.parameters() if p.requires_grad]
    extra_params = (
        list(wrapped.cell.parameters()) if is_design_d
        else (list(wrapped.parameters()) if isinstance(wrapped, MatchedMLPControl) else [])
    )
    probe_params = list(state_probe.parameters()) if state_probe is not None else []
    params = lora_params + extra_params + probe_params
    opt = MasterAdamW(params, lr=args.lr)
    rng = random.Random(f"train-{seed}")

    splits = build_splits(args.n_eval) if (task == "mod97" and n_regs == 2) else build_splits(args.n_eval, task=task, n_regs=n_regs)
    forbidden = {p for p, _ in splits["validation"]} | {p for p, _ in splits["in_dist"]}

    need_deep = args.w_deep > 0 or args.w_distill > 0 or (is_design_d and args.w_halt > 0)
    k_choices = tuple(range(args.k_min, args.k_max + 1))
    s_a = int(args.steps * 0.2)
    s_b = int(args.steps * 0.5)
    logs = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        cur_lr = lr_at_step(step, args.steps, args.lr, lr_schedule)
        if lr_schedule != "constant":
            opt.set_lr(cur_lr)
        if task == "mod97" and n_regs == 2:
            items = [sample_train_program_with_trace(rng, 1, 4, forbidden) for _ in range(args.batch)]
        else:
            items = [sample_train_program_with_trace(rng, 1, 4, forbidden, task=task, n_regs=n_regs) for _ in range(args.batch)]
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
            b_pos = [op_token_positions(tok, x0, seq, prompt=p) for p, _, x0, seq, _ in items]
            b_tr = [tr for _, _, _, _, tr in items]
            loss = loss + args.w_state * state_supervision_loss(h_for_probe, state_probe, b_pos, b_tr, task=task)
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
            if lr_schedule != "constant":
                row["lr"] = round(cur_lr, 8)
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

    max_new = _task_max_new_tokens(task, n_regs)
    ev_kw = {"max_new_tokens": max_new} if max_new != 6 else {}
    ks = (2,) if not is_looped else eval_ks
    eval_out: dict[str, dict] = {}
    for sname, srows in splits.items():
        eval_out[sname] = {f"K={k}": evaluate_split(tok, lm, wrapped, srows, k, {}, **ev_kw) for k in ks}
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
                    **ev_kw,
                ).items()
                if k2 != "hits"
            }
            for iv_name in INTERVENTION_NAMES
        }
    rec = {
        "arm": arm,
        "seed": seed,
        "chosen_k": chosen_k,
        "trainable": param_count(params),
        "extra_params": param_count(extra_params),
        "logs": logs,
        "eval": eval_out,
    }
    if is_looped:
        rec["scaling"] = {
            s: fit_depth_scaling({int(kl.split("=")[1]): v["acc"] for kl, v in eval_out[s].items()})
            for s in EVAL_SPLITS
        }
    return rec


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

    scaling_rows = []
    for r in ordered:
        sc = r.get("scaling")
        if not sc:
            continue
        for split in ("unseen_pair", "depth_extrap"):
            if split in sc:
                m = sc[split]
                scaling_rows.append(
                    f"| {r['arm']} | {r['seed']} | {split} | {m['beta_k']:.4f} | {m['r2']:.4f} | {m['delta_acc']:+.4f} |"
                )
    if scaling_rows:
        lines.extend(["", "## Empirical Depth-Scaling Summary", ""])
        lines.append("| Arm | Seed | Split | beta_K | R^2 | delta_acc |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        lines.extend(scaling_rows)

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
    parser.add_argument("--task", default="mod97", choices=list(TASKS), help="Formal task family: mod97, s5 (NC^1-complete), or multireg (capacity scaling)")
    parser.add_argument("--n_regs", type=int, default=2, help="Number of coupled mod-97 registers for --task multireg")
    parser.add_argument("--eval_ks", nargs="+", type=int, default=[1, 2, 4], help="Recurrent depths evaluated for looped arms & beta_K fit")
    parser.add_argument("--chunk_size", type=int, default=1, help="1=Topology 2 per-token causal, >1=Topology 6 chunked (16 recommended for scaling)")
    parser.add_argument("--quant_mode", default="ste", choices=["ste", "rotation"], help="Discrete estimator: sigmoid-STE or SO(N) rotation trick")
    parser.add_argument("--step_emb", action="store_true", help="Add zero-initialized loop-step embedding inside UnifiedBitWalkCell")
    parser.add_argument("--lr_schedule", default="constant", choices=["constant", "cosine"], help="LR schedule: constant or 5%% warmup + cosine decay")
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
    if not args.eval_ks or any(k < 1 for k in args.eval_ks):
        parser.error("Require --eval_ks to be non-empty positive integers")

    if args.dry_run:
        splits = build_splits(args.n_eval, task=args.task, n_regs=args.n_regs)
        forbidden = {p for p, _ in splits["validation"]} | {p for p, _ in splits["in_dist"]}
        rng = random.Random("dry-run")
        sample_tr = [
            sample_train_program_with_trace(rng, 1, 4, forbidden, task=args.task, n_regs=args.n_regs)
            for _ in range(256)
        ]
        mlp_p = param_count(MatchedMLPControl(896).parameters())
        print(json.dumps({
            "dry_run": True,
            "args": vars(args),
            "arm_a_prime_mlp_params": mlp_p,
            "eval_val_count": len(splits["validation"]),
            "eval_id_count": len(splits["in_dist"]),
            "train_eval_overlap": len({p for p, *_ in sample_tr} & forbidden),
            "trace_verified": all(verify_program_trace(x0, seq, tr, task=args.task) for _, _, x0, seq, tr in sample_tr),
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
