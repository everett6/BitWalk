"""CPU unit tests for ``scripts/bench_unified_cell.py`` (no CUDA, no downloads)."""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import bench_unified_cell as bench  # noqa: E402
from bitwalk.unified_cell import UnifiedQwenDesignD  # noqa: E402


def _tiny_qwen(layers: int = 6, d: int = 64, heads: int = 4, kv_heads: int = 2, vocab: int = 128) -> Qwen2ForCausalLM:
    cfg = Qwen2Config(
        hidden_size=d,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        vocab_size=vocab,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg)


class _TinyTokenizer:
    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids if 32 <= i < 127)


def _make_tiny_model(model_id: str, arm: str, chunk_size: int, allow_download: bool, quant_mode: str = "ste"):
    from peft import LoraConfig, get_peft_model

    tok = _TinyTokenizer()
    base = _tiny_qwen().to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    lm = get_peft_model(base, lora_cfg)
    if arm == "A":
        return tok, lm, None
    if arm == "A_prime":
        base_m = lm.base_model.model.model
        mlp = bench.MatchedMLPControl(base_m.config.hidden_size, hidden=64).to(
            device=base_m.embed_tokens.weight.device, dtype=base_m.embed_tokens.weight.dtype
        )
        base_m.layers[3].register_forward_hook(
            lambda _m, _a, out: (mlp(out[0]), *out[1:]) if isinstance(out, tuple) else mlp(out)
        )
        return tok, lm, mlp
    if arm == "B":
        return tok, lm, bench.LoopedQwen(lm.base_model.model, prelude=2, mid_end=4)
    mode = "continuous" if arm == "C" else "hybrid"
    wrapped = UnifiedQwenDesignD(
        lm.base_model.model,
        prelude=2,
        mid_end=4,
        d_w=32,
        heads=4,
        m_b=2,
        m_c=2,
        d_code=128,
        mode=mode,
        chunk_size=chunk_size,
        share_mid_kv=False,
        quant_mode=quant_mode,
    )
    return tok, lm, wrapped


def _args(**changed) -> SimpleNamespace:
    """The options of ``main`` with its defaults for everything that only some runs switch on."""
    return SimpleNamespace(**{
        "model_id": "tiny", "chunk_size": 1, "allow_download": False, "lr": 2e-4, "steps": 2, "batch": 2, "n_eval": 4,
        "quant_mode": "ste", "w_deep": 0.0, "w_distill": 0.0, "w_state": 0.0, "w_halt": 0.0, "k_min": 1, "k_max": 4,
        "log_rho": False, **changed,
    })


def _fake_run(arm: str, seed: int, chosen_k: int = 2, hits: list[bool] | None = None) -> dict:
    hits = [True, False, True, False] if hits is None else list(hits)
    ks = (2,) if arm in ("A", "A_prime") else (1, 2, 4)
    ev = {
        s: {f"K={k}": {"acc": sum(hits) / len(hits), "hits": list(hits)} for k in ks}
        for s in bench.EVAL_SPLITS
    }
    return {
        "arm": arm,
        "seed": seed,
        "chosen_k": chosen_k if arm not in ("A", "A_prime") else 2,
        "trainable": 10,
        "extra_params": 0,
        "logs": [],
        "eval": ev,
    }


def test_master_adamw_bf16_moves_and_matches_fp32():
    w_norm = nn.Parameter(torch.full((4,), 1.0, dtype=torch.bfloat16))
    b_gate = nn.Parameter(torch.full((4,), -2.0, dtype=torch.bfloat16))
    w_fp32 = nn.Parameter(torch.full((4,), 0.5, dtype=torch.float32))
    opt = bench.MasterAdamW([w_norm, b_gate, w_fp32], lr=2e-4)

    opt_params = [p for g in opt.opt.param_groups for p in g["params"]]
    assert any(p is w_fp32 for p in opt_params)
    assert all(p is not w_norm and p is not b_gate for p in opt_params)

    ref_norm = nn.Parameter(torch.full((4,), 1.0, dtype=torch.float32))
    ref_gate = nn.Parameter(torch.full((4,), -2.0, dtype=torch.float32))
    ref_fp32 = nn.Parameter(torch.full((4,), 0.5, dtype=torch.float32))
    ref_opt = torch.optim.AdamW([ref_norm, ref_gate, ref_fp32], lr=2e-4, weight_decay=0.0)

    # Exact powers of two avoid bf16 gradient quantization differences vs fp32 reference.
    for _ in range(100):
        opt.zero_grad()
        ref_opt.zero_grad()
        w_norm.grad = torch.full_like(w_norm, 0.25)
        b_gate.grad = torch.full_like(b_gate, -0.25)
        w_fp32.grad = torch.full_like(w_fp32, 0.25)
        ref_norm.grad = torch.full_like(ref_norm, 0.25)
        ref_gate.grad = torch.full_like(ref_gate, -0.25)
        ref_fp32.grad = torch.full_like(ref_fp32, 0.25)
        opt.step()
        ref_opt.step()

    assert w_norm.dtype == torch.bfloat16
    assert b_gate.dtype == torch.bfloat16
    assert w_fp32.dtype == torch.float32
    assert (w_norm.float() - 1.0).abs().min().item() > 0.01
    assert (b_gate.float() - (-2.0)).abs().min().item() > 0.01
    assert torch.equal(w_norm.detach(), ref_norm.detach().to(torch.bfloat16))
    assert torch.equal(b_gate.detach(), ref_gate.detach().to(torch.bfloat16))
    assert (w_norm.float() - ref_norm).abs().max().item() <= 2**-8
    assert (b_gate.float() - ref_gate).abs().max().item() <= 2**-7
    assert torch.allclose(w_fp32, ref_fp32, atol=1e-7)

    opt.zero_grad(set_to_none=True)
    assert w_norm.grad is None and b_gate.grad is None and w_fp32.grad is None
    w_norm.grad = torch.full_like(w_norm, 0.25)
    opt.zero_grad(set_to_none=False)
    assert w_norm.grad is not None and torch.equal(w_norm.grad, torch.zeros_like(w_norm))


def test_resume_skips_finished_and_refuses_changed_args(tmp_path, monkeypatch):
    dest = tmp_path / "exp"
    calls: list[tuple[str, int]] = []
    fail_on = {("D", 0)}

    def fake_train(arm: str, seed: int, args) -> dict:
        calls.append((arm, seed))
        if (arm, seed) in fail_on:
            raise RuntimeError("simulated crash")
        hits = [True, True, True, False] if arm == "D" else [True, False, False, False]
        return _fake_run(arm, seed, chosen_k=2, hits=hits)

    monkeypatch.setattr(bench, "train_arm", fake_train)
    base_argv = ["--steps", "2", "--batch", "2", "--n_eval", "4", "--out", str(dest)]

    with pytest.raises(RuntimeError, match="simulated crash"):
        bench.main(["--arms", "A", "D", "--seeds", "0", *base_argv])

    partial = Path(f"{dest}.partial.json")
    assert partial.exists() and not Path(f"{dest}.json").exists()
    assert [(r["arm"], r["seed"]) for r in json.loads(partial.read_text())["runs"]] == [("A", 0)]

    calls.clear()
    with pytest.raises(SystemExit, match="different args"):
        bench.main(
            ["--arms", "A", "D", "--seeds", "0", "--steps", "99", "--batch", "2", "--n_eval", "4", "--out", str(dest)]
        )
    assert calls == []

    fail_on.clear()
    bench.main(["--arms", "A", "C", "D", "--seeds", "0", *base_argv])
    assert calls == [("C", 0), ("D", 0)]
    assert not partial.exists()
    assert Path(f"{dest}.json").exists() and Path(f"{dest}.md").exists()

    saved = json.loads(Path(f"{dest}.json").read_text())
    assert {(r["arm"], r["seed"]) for r in saved["runs"]} == {("A", 0), ("C", 0), ("D", 0)}
    md = Path(f"{dest}.md").read_text()
    assert "D vs C" in md and "D vs A" in md
    assert "unseen_pair" in md and "depth_extrap" in md
    assert "Three seeds are few" in md and "luck of training" in md


def test_existing_json_never_overwritten(tmp_path, monkeypatch):
    dest = tmp_path / "done_run"
    final = Path(f"{dest}.json")
    sentinel = '{"sentinel": true}'
    final.write_text(sentinel)

    def forbid(*_a, **_kw):
        raise AssertionError("must not load or train when final json exists")

    monkeypatch.setattr(bench, "make_model", forbid)
    monkeypatch.setattr(bench, "train_arm", forbid)

    with pytest.raises(SystemExit, match="already exists"):
        bench.main(["--arms", "A", "--seeds", "0", "--out", str(dest)])
    assert final.read_text() == sentinel


def test_splits_disjoint_from_each_other_and_training():
    splits = bench.build_splits(1500)
    assert splits == bench.build_splits(1500)

    val_prompts = {p for p, _ in splits["validation"]}
    id_prompts = {p for p, _ in splits["in_dist"]}
    assert len(val_prompts) == 500
    assert len(id_prompts) == 1500
    assert val_prompts.isdisjoint(id_prompts)

    for p in val_prompts | id_prompts:
        seq = p.split("Ops: ", 1)[1].split(".", 1)[0].split()
        assert 1 <= len(seq) <= 4
        assert not (set(zip(seq, seq[1:])) & bench.HELD_OUT_PAIRS)

    forbidden = val_prompts | id_prompts
    rng = random.Random("train-check")
    train_prompts = {bench.sample_train_program(rng, 1, 4, forbidden)[0] for _ in range(2000)}
    assert train_prompts.isdisjoint(val_prompts)
    assert train_prompts.isdisjoint(id_prompts)


def test_length_25_percent_cap():
    splits = bench.build_splits(1500)
    val_counts = Counter(bench._prompt_len(p) for p, _ in splits["validation"])
    id_counts = Counter(bench._prompt_len(p) for p, _ in splits["in_dist"])
    combined = val_counts + id_counts

    assert sum(combined.values()) == 2000
    for length, total in {1: 384, 2: 1248, 3: 3936, 4: 12384}.items():
        assert combined[length] <= total // 4
        assert val_counts[length] > 0 and id_counts[length] > 0


def test_k_chosen_on_validation_only(monkeypatch):
    assert bench.choose_k({"K=1": {"acc": 0.6}, "K=2": {"acc": 0.6}, "K=4": {"acc": 0.5}}) == 1
    assert bench.choose_k({"K=1": {"acc": 0.4}, "K=2": {"acc": 0.8}, "K=4": {"acc": 0.8}}) == 2

    val_prompts = {p for p, _ in bench.build_splits(4)["validation"]}

    def fake_eval(_tok, _lm, _wrapped, rows, K, _iv, batch=32):
        is_val = {p for p, _ in rows} == val_prompts
        # Validation prefers K=2; every test split prefers K=4.
        acc = {1: 0.25, 2: 0.75, 4: 0.50}[K] if is_val else {1: 0.0, 2: 0.25, 4: 1.0}[K]
        n_hit = int(round(acc * len(rows)))
        hits = [True] * n_hit + [False] * (len(rows) - n_hit)
        return {"acc": acc, "hits": hits}

    monkeypatch.setattr(bench, "make_model", _make_tiny_model)
    monkeypatch.setattr(bench, "evaluate_split", fake_eval)

    args = _args(steps=1)
    res = bench.train_arm("B", 0, args)
    assert res["chosen_k"] == 2
    for split in bench.EVAL_SPLITS:
        assert set(res["eval"][split]) == {"K=1", "K=2", "K=4"}

    md = bench.format_report([res])
    assert "K=2*: 0.7500" in md and "K=4: 1.0000" in md
    assert "| B | 0.7500 | 0.2500 | 0.2500 | 0.2500 | 0 |" in md


def test_mcnemar_hand_computed():
    assert bench.mcnemar([True, False, True], [True, False, True]) == (0, 0, 1.0)
    assert bench.mcnemar([], []) == (0, 0, 1.0)

    a = [True, True, True, False, False, False, True, False]
    b = [False, False, False, True, True, True, True, False]
    assert bench.mcnemar(a, b) == (3, 3, 1.0)

    only_a, only_b, p = bench.mcnemar([True] * 5 + [False] * 3, [False] * 8)
    assert (only_a, only_b) == (5, 0) and math.isclose(p, 1 / 16, rel_tol=0, abs_tol=1e-12)

    only_a, only_b, p = bench.mcnemar([False] * 6, [True] * 6)
    assert (only_a, only_b) == (0, 6) and math.isclose(p, 1 / 32, rel_tol=0, abs_tol=1e-12)

    a10 = [True] * 9 + [False] * 1 + [True, False]
    b10 = [False] * 9 + [True] * 1 + [True, False]
    only_a, only_b, p = bench.mcnemar(a10, b10)
    assert (only_a, only_b) == (9, 1) and math.isclose(p, 11 / 512, rel_tol=0, abs_tol=1e-12)

    a10b = [True] * 2 + [False] * 8
    b10b = [False] * 2 + [True] * 8
    only_a, only_b, p = bench.mcnemar(a10b, b10b)
    assert (only_a, only_b) == (2, 8) and math.isclose(p, 7 / 64, rel_tol=0, abs_tol=1e-12)

    # Large n >= 1024 must not overflow float conversion.
    assert bench.mcnemar([True] * 1200, [False] * 1200) == (1200, 0, 0.0)
    assert bench.mcnemar([True] * 600 + [False] * 600, [False] * 600 + [True] * 600) == (600, 600, 1.0)

    with pytest.raises(ValueError):
        bench.mcnemar([True], [True, False])


@pytest.mark.parametrize("arm", ["A", "A_prime", "B", "C", "D"])
def test_train_arm_all_arms_on_tiny_cpu(arm, monkeypatch):
    monkeypatch.setattr(bench, "make_model", _make_tiny_model)
    args = _args(steps=2)
    res = bench.train_arm(arm, 0, args)

    assert res["arm"] == arm and res["seed"] == 0
    assert res["trainable"] > 0
    assert len(res["logs"]) >= 1
    assert all(math.isfinite(row["loss"]) for row in res["logs"])
    assert set(bench.EVAL_SPLITS) <= set(res["eval"])

    expected_ks = {"K=2"} if arm in ("A", "A_prime") else {"K=1", "K=2", "K=4"}
    for split in bench.EVAL_SPLITS:
        assert set(res["eval"][split]) == expected_ks
    assert res["chosen_k"] in ({2} if arm in ("A", "A_prime") else {1, 2, 4})

    if arm in ("A_prime", "C", "D"):
        assert res["extra_params"] > 0
    else:
        assert res["extra_params"] == 0

    if arm in ("C", "D"):
        assert set(res["eval"]["interventions"]) == set(bench.INTERVENTION_NAMES)
    else:
        assert "interventions" not in res["eval"]
