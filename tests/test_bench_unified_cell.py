"""Unit tests for ``scripts/bench_unified_cell.py`` (leak-free training split & Arm B looped-without-cell)."""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import pytest
import sympy
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import bench_unified_cell as buc  # noqa: E402


def _tiny_qwen(layers: int = 6, d: int = 64, heads: int = 4, kv_heads: int = 2, vocab: int = 128) -> Qwen2ForCausalLM:
    cfg = Qwen2Config(
        hidden_size=d,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        vocab_size=vocab,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_training_excludes_in_dist_eval_prompts():
    """Training prompts must have zero overlap with the ``in_dist`` eval split."""
    eval_id = buc.build_split("eval-id", 1500, 1, 4, unseen_pair=False)
    forbidden = {p for p, _ in eval_id}
    rng = random.Random("train-0")
    train_prompts = {buc.sample_train_program(rng, 1, 4, forbidden)[0] for _ in range(2000)}
    overlap = train_prompts & forbidden
    assert not overlap, f"{len(overlap)} in_dist eval prompts leaked into training"


def test_arm_b_loops_layers_without_cell():
    """Arm B must loop middle layers without any BitWalk cell, matching Qwen at K=1 and differing at K=2."""
    assert "B" in buc.ARMS, f"Arm B missing from bench_unified_cell.ARMS ({getattr(buc, 'ARMS', None)})"
    torch.manual_seed(0)
    lm = _tiny_qwen()
    x = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        ref = lm.model(input_ids=x).last_hidden_state
    looped = buc.LoopedQwen(lm, prelude=2, mid_end=4).eval()
    assert sum(p.numel() for p in looped.parameters()) == sum(p.numel() for p in lm.parameters())
    assert not hasattr(looped, "cell")
    with torch.no_grad():
        out_k1 = looped(input_ids=x, K=1)
        out_k2 = looped(input_ids=x, K=2)
        p1 = looped(input_ids=x[:, :5], K=2, use_cache=True)
        p2 = looped(input_ids=x[:, 5:], K=2, cache=p1.cache, use_cache=True)
    assert torch.allclose(ref, out_k1.hidden, atol=1e-5)
    assert (out_k2.hidden - out_k1.hidden).abs().max().item() > 1e-4
    assert torch.allclose(out_k2.hidden, torch.cat([p1.hidden, p2.hidden], dim=1), atol=1e-4)
    assert not out_k2.z_by_k and not out_k2.codes_by_k and out_k2.halt_probs is None


def test_scaling_training_components_end_to_end():
    """Verifies trace verifier, op positions, per_seq_ce, self_distill_loss, spectral norm, and Stage D combo step."""
    import torch.nn.functional as F
    from bitwalk.unified_cell import (
        UnifiedQwenDesignD,
        estimate_cell_spectral_norm,
        stage_b_losses,
        stage_d_halt_loss,
    )

    # 1. Exact deterministic trace verifier
    rng = random.Random(7)
    prompt, ans, x0, seq, tr = buc.sample_program_with_trace(rng, 2, 5, unseen_pair=False)
    assert buc.verify_program_trace(x0, seq, tr)
    assert str(tr[-1]) == ans and prompt.startswith(f"Start: {x0}.")
    bad_tr = tr.copy()
    bad_tr[0] = (bad_tr[0] + 1) % 97
    assert not buc.verify_program_trace(x0, seq, bad_tr)
    assert not buc.verify_program_trace(x0, seq, tr[:-1])
    assert not buc.verify_program_trace(x0, ["Z"] * len(seq), tr)

    # 2. Word-level tokenizer mock verifies causal op token indices
    class _MockTok:
        def __call__(self, text, add_special_tokens=False):
            return type("O", (), {"input_ids": text.split()})()

    pos = buc.op_token_positions(_MockTok(), x0, seq)
    assert len(pos) == len(seq) and pos == sorted(pos) and len(set(pos)) == len(seq)

    # 3. per_seq_ce exactness vs unchunked F.cross_entropy
    torch.manual_seed(0)
    h = torch.randn(3, 6, 32, requires_grad=True)
    w = torch.randn(64, 32, requires_grad=True)
    y = torch.randint(0, 64, (3, 6))
    y[0, :2] = -100
    y[2, 4:] = -100
    got = buc.per_seq_ce(h, w, y, chunk_toks=4)
    ref = torch.stack([F.cross_entropy(F.linear(h[b], w).float(), y[b], ignore_index=-100) for b in range(3)])
    assert torch.allclose(got, ref, atol=1e-5)

    # 4. self_distill_loss detaches deepest teacher loop
    t0 = torch.randn(2, 5, 32, requires_grad=True)
    t1 = torch.randn(2, 5, 32, requires_grad=True)
    assert buc.self_distill_loss([t0, t0.detach()]).item() < 1e-6
    ld = buc.self_distill_loss([t0, t1])
    assert ld.item() > 0
    ld.backward()
    assert t0.grad is not None and t0.grad.abs().sum() > 0 and t1.grad is None

    # 5. LoopedQwen return_deep=True
    lm = _tiny_qwen()
    looped = buc.LoopedQwen(lm, prelude=2, mid_end=4).eval()
    x = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        lo = looped(input_ids=x, K=3, return_deep=True)
    assert len(lo.deep_hiddens) == 3 and all(t.shape == (2, 8, 64) for t in lo.deep_hiddens)

    # 6. Full CPU training step combining rotation trick, chunk_size=4, deep+distill+state+halt+rho_hat
    lm2 = _tiny_qwen()
    model = UnifiedQwenDesignD(
        lm2, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128,
        mode="hybrid", chunk_size=4, quant_mode="rotation",
    ).train()
    with torch.no_grad():
        model.cell.g_out.fill_(0.4)
    probe = torch.nn.Linear(64, 97)
    out = model(input_ids=x, K=3, use_checkpoint=True, return_deep=True)
    shift_lbl = x[:, 1:].clone()
    shift_lbl[:, :2] = -100
    losses_k = torch.stack([buc.per_seq_ce(hk[:, :-1], lm2.lm_head.weight, shift_lbl, chunk_toks=4) for hk in out.deep_hiddens], dim=1)
    loss = (
        buc.per_seq_ce(out.hidden[:, :-1], lm2.lm_head.weight, shift_lbl, chunk_toks=4).mean()
        + 0.2 * stage_b_losses(out.z_by_k[-1])["total"]
        + 0.2 * buc.self_distill_loss(out.deep_hiddens)
        + 0.2 * buc.state_supervision_loss(out.hidden, probe, [[2, 3], [2, 3, 4]], [[5, 9], [1, 2, 3]])
        + 0.1 * stage_d_halt_loss(losses_k, out.halt_probs, K_min=1)
    )
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in [
        ("g_out", model.cell.g_out),
        ("W_q", model.cell.W_q.weight),
        ("W_gu", model.cell.W_gu.weight),
        ("W_gs", model.cell.W_gs.weight),
        ("halt_head", model.cell.halt_head.weight),
        ("probe", probe.weight),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"Bad grad {name}"

    # 7. Spectral-norm estimator is finite, positive, and leaves param grads untouched
    before = model.cell.g_out.grad.clone()
    rho = estimate_cell_spectral_norm(model.cell, out.hidden.detach(), out.hidden.detach(), n_iter=3)
    assert rho > 0 and torch.isfinite(torch.tensor(rho))
    assert torch.equal(model.cell.g_out.grad, before)


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_zero_pad_cached_evaluate_split_matches_batch1(chunk_size):
    """Zero-pad length-bucketed cached eval must match unpadded batch=1 exactly and preserve row order."""
    from types import SimpleNamespace
    from bitwalk.unified_cell import UnifiedQwenDesignD

    class _CharTok:
        eos_token_id = 0

        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=[ord(c) % 120 + 1 for c in text])

        def decode(self, ids):
            return "".join(chr((i - 1) % 120) for i in ids if i != 0)

    torch.manual_seed(30)
    lm = _tiny_qwen()
    wrapped = UnifiedQwenDesignD(
        lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", chunk_size=chunk_size
    ).eval()
    with torch.no_grad():
        wrapped.cell.g_out.fill_(0.6)
    tok = _CharTok()
    rows = [
        ("Start: 12. Ops: A. Result: ", "15"),
        ("Start: 12. Ops: A B C D. Result: ", "99"),
        ("Start: 3. Ops: B. Result: ", "7"),
        ("Start: 12. Ops: A B. Result: ", "21"),
        ("Start: 5. Ops: A. Result: ", "8"),
    ]
    batched = buc.evaluate_split(tok, lm, wrapped, rows, K=2, iv={}, batch=2, max_new_tokens=4)
    singles = [buc.evaluate_split(tok, lm, wrapped, [r], K=2, iv={}, batch=1, max_new_tokens=4)["hits"][0] for r in rows]
    assert batched["hits"] == singles


def test_s5_and_multireg_tasks_verifiers_and_probes():
    # S_5 generators reach all 120 elements
    seen = {0}
    frontier = [0]
    while frontier:
        cur = frontier.pop()
        for op in buc.OPS:
            nxt = buc.S5_MUL[op][cur]
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    assert len(seen) == 120

    class _MockTok:
        def __call__(self, text, add_special_tokens=False):
            return type("O", (), {"input_ids": text.split()})()

    rng = random.Random(31)
    # S_5 task
    p, ans, x0, seq, tr = buc.sample_program_with_trace(rng, 2, 5, unseen_pair=False, task="s5")
    assert p.startswith("Perm: ") and len(ans) == 5
    assert buc.verify_program_trace(x0, seq, tr, task="s5")
    bad = tr.copy()
    bad[0] = (bad[0] + 1) % 120
    assert not buc.verify_program_trace(x0, seq, bad, task="s5")
    pos = buc.op_token_positions(_MockTok(), x0, seq, prompt=p)
    assert len(pos) == len(seq) and pos == sorted(pos) and len(set(pos)) == len(seq)
    h = torch.randn(1, max(pos) + 2, 32)
    loss_s5 = buc.state_supervision_loss(h, torch.nn.Linear(32, 120), [pos], [tr], task="s5")
    assert torch.isfinite(loss_s5)

    # Multi-register coupled task (capacity scaling)
    p_m, ans_m, x0_m, seq_m, tr_m = buc.sample_program_with_trace(rng, 2, 5, unseen_pair=False, task="multireg", n_regs=4)
    assert p_m.startswith("Regs: ") and len(ans_m.split(",")) == 4
    assert buc.verify_program_trace(x0_m, seq_m, tr_m, task="multireg")
    bad_m = list(tr_m)
    t0 = list(bad_m[0])
    t0[0] = (t0[0] + 1) % 97
    bad_m[0] = tuple(t0)
    assert not buc.verify_program_trace(x0_m, seq_m, bad_m, task="multireg")
    pos_m = buc.op_token_positions(_MockTok(), x0_m, seq_m, prompt=p_m)
    h_m = torch.randn(1, max(pos_m) + 2, 32)
    loss_m = buc.state_supervision_loss(h_m, torch.nn.Linear(32, 4 * 97), [pos_m], [tr_m], task="multireg")
    assert torch.isfinite(loss_m)

    # Disjoint splits for both tasks
    for task, n_regs in [("s5", 2), ("multireg", 3)]:
        sp = buc.build_splits(20, n_val=10, task=task, n_regs=n_regs)
        assert {p for p, _ in sp["validation"]}.isdisjoint({p for p, _ in sp["in_dist"]})


@pytest.mark.parametrize("r", [2, 3, 4, 5, 10, 48])
@pytest.mark.parametrize("op", sorted(buc.OPS))
def test_multireg_ops_never_merge_two_states(op, r):
    # An affine map mod 97 is one-to-one exactly when its linear part has a nonzero determinant mod 97.
    base = buc._step_multireg((0,) * r, op)
    cols = [buc._step_multireg(tuple(int(i == j) for i in range(r)), op) for j in range(r)]
    linear = sympy.Matrix(r, r, lambda i, j: (cols[j][i] - base[i]) % 97)
    assert linear.det() % 97 != 0


def test_multireg_unseen_pairs_have_no_common_answer():
    rng = random.Random(0)
    answers = Counter(
        buc.sample_program(rng, 2, 4, unseen_pair=True, task="multireg", n_regs=2)[1] for _ in range(3000)
    )
    assert answers.most_common(1)[0][1] < 30  # under 1%


def test_fit_depth_scaling_and_cosine_lr():
    # Exact power law: err(K) = 0.4 * K^(-0.5)
    acc = {k: 1.0 - 0.4 * (k ** -0.5) for k in (1, 2, 4, 8)}
    fit = buc.fit_depth_scaling(acc)
    assert abs(fit["beta_k"] - 0.5) < 1e-3
    assert fit["r2"] > 0.9999
    assert fit["delta_acc"] > 0

    # LR schedule warmup & decay
    assert buc.lr_at_step(1, 100, 1e-3, "constant") == 1e-3
    assert buc.lr_at_step(1, 100, 1e-3, "cosine") < 1e-3
    assert abs(buc.lr_at_step(5, 100, 1e-3, "cosine") - 1e-3) < 1e-9
    assert abs(buc.lr_at_step(100, 100, 1e-3, "cosine") - 1e-4) < 1e-9

    p = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    opt = buc.MasterAdamW([p], lr=1e-3)
    opt.set_lr(2e-4)
    assert opt.opt.param_groups[0]["lr"] == 2e-4

    # Report renders scaling summary when present
    rec = {
        "arm": "D",
        "seed": 0,
        "chosen_k": 4,
        "eval": {
            s: {f"K={k}": {"acc": acc[k], "hits": [True, False]} for k in (1, 2, 4, 8)}
            for s in buc.EVAL_SPLITS
        },
        "scaling": {"unseen_pair": fit, "depth_extrap": fit},
    }
    md = buc.format_report([rec])
    assert "## Empirical Depth-Scaling Summary" in md and "0.5000" in md
