"""Checks every mathematical invariant and zero-init property of the package. Runs on CUDA if present."""

import math

import pytest
import torch
from torch import nn

from bitwalk import (
    ArtificialEngramModule,
    BitWalkSoftTokenBridge,
    LatentAgentSwarm,
    LatentSwarmOrchestrator,
    LatentBitWalkGRUProposer,
    RecurrentBitWalkHyperContext,
    ReplayGoals,
    RoPEBitWalkCodec,
    Stacked25DConnector,
    SubtractiveMatrixGrader,
    SwarmRoPECodec,
    ZeroBloatBitWalkHyperAdapter,
    build_svd_kitchen_basis,
    evolve,
    forced_latent_alignment_step,
    grpo_rl_step,
)
from bitwalk.bridge import corrupt_paths
from bitwalk.codec import validate_trace

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def make_codec(**kwargs):
    return RoPEBitWalkCodec(**kwargs).to(DEVICE)


# (a) packing


def test_pack_unpack_is_lossless_including_sign_bit():
    codec = make_codec()
    symbols = torch.randint(0, 4, (100_000, 32), device=DEVICE)
    paths = codec.pack_int64(symbols)
    assert paths.dtype == torch.int64
    assert (paths < 0).any()  # bit 63 is really exercised
    assert torch.equal(codec.unpack_int64(paths), symbols)


def test_pack_matches_python_integers():
    codec = make_codec()
    symbols = torch.randint(0, 4, (200, 32), device=DEVICE)
    expected = [sum(s << (2 * t) for t, s in enumerate(row)) for row in symbols.tolist()]
    assert [p % 2**64 for p in codec.pack_int64(symbols).tolist()] == expected


def test_mutation_and_crossover():
    codec = make_codec()
    a, b = codec.random_paths(5000), codec.random_paths(5000)
    assert torch.equal(codec.bitwise_mutate(a, 0.0), a)
    assert (codec.unpack_int64(codec.bitwise_mutate(a, 1.0)) != codec.unpack_int64(a)).all()
    child, sa, sb = (codec.unpack_int64(p) for p in (codec.bitwise_crossover(a, b), a, b))
    assert ((child == sa) | (child == sb)).all()
    assert (child != sa).any() and (child != sb).any()


def test_text_and_trace_gate():
    codec = make_codec(steps=4)
    walks = torch.tensor([[0, 3, 1, 2], [1, 0, 3, 3], [0, 0, 3, 1]], device=DEVICE)
    assert codec.decode_symbols_to_text(codec.pack_int64(walks))[0] == "DOWN COMMIT UP NEXT"
    assert codec.decode_symbols_to_text(codec.pack_int64(walks), "KERNEL")[0].startswith("TILE_SPLIT SYNC_VEC")
    assert validate_trace(walks).tolist() == [True, False, False]


# (b) order sensitivity


@pytest.mark.parametrize("mode", ["exact", "theta"])
def test_encoding_is_non_commutative(mode):
    codec = make_codec(mode=mode)
    symbols = torch.randint(0, 4, (2000, 32), device=DEVICE)
    i, j = 3, 17
    symbols = symbols[symbols[:, i] != symbols[:, j]]
    swapped = symbols.clone()
    swapped[:, [i, j]] = symbols[:, [j, i]]
    gap = (codec.encode(codec.pack_int64(symbols)) - codec.encode(codec.pack_int64(swapped))).norm(dim=-1)
    assert gap.min() > 0.1  # vectors have unit norm in exact mode


# (c) Theorem 1


@pytest.mark.parametrize("d", [64, 128, 256])
def test_theorem1_recovery_exact_mode(d):
    codec = make_codec(d=d)
    paths = codec.random_paths(50_000)
    assert (codec.decode(codec.encode(paths)) == paths).float().mean() > 0.999


def test_theorem1_recovery_survives_noise():
    codec = make_codec()
    paths = codec.random_paths(50_000)
    v = codec.encode(paths)
    noisy = v + 0.3 * torch.randn_like(v) / math.sqrt(codec.d)
    assert (codec.decode(noisy) == paths).float().mean() > 0.999


def test_original_theta_design_misses_theorem1():
    """Records a finding: at D=256, T=32, theta=50 the original design recovers about half the symbols."""
    codec = make_codec(mode="theta", theta=50.0)
    paths = codec.random_paths(20_000)
    recovered = codec.unpack_int64(codec.decode(codec.encode(paths))) == codec.unpack_int64(paths)
    assert recovered.float().mean() < 0.7


def test_exact_mode_basis_is_orthonormal_and_capacity_is_checked():
    basis = make_codec().basis
    assert torch.allclose(basis @ basis.T, torch.eye(4, device=DEVICE), atol=1e-6)
    for d in (20, 48, 64):
        for steps in range(1, 33):
            lossless = 4 * steps <= d or (4 * steps <= 2 * d and d % steps == 0)
            if not lossless:  # e.g. d=64, steps=24 would silently lose 90% of paths
                with pytest.raises(ValueError):
                    RoPEBitWalkCodec(d, steps)
                continue
            codec = RoPEBitWalkCodec(d, steps)
            paths = codec.random_paths(500)
            assert torch.equal(codec.decode(codec.encode(paths)), paths), (d, steps)


def test_connector_routes_and_stack():
    net = Stacked25DConnector(64, 32).to(DEVICE)
    v = torch.randn(3, 64, device=DEVICE)
    logits, plane = net(torch.randn(3, 32, device=DEVICE), v, torch.tensor([0, 1, 2], device=DEVICE))
    assert logits.shape == (3, 3)
    assert (plane[0] == 0).all()
    assert torch.allclose(plane[1], net.down(v)[1], atol=1e-5)
    assert torch.allclose(plane[2], net.up(v)[2], atol=1e-5)
    child = net.push(v)
    parent, _ = net.pop(net.push(child))
    assert torch.equal(parent, child)
    assert torch.equal(net.pop(child)[0], v)


# (d) zero-init identity


def test_hyper_adapter_starts_as_identity_then_learns():
    base = nn.Linear(48, 40).to(DEVICE)
    layer = ZeroBloatBitWalkHyperAdapter(base, d_latent=64, rank=8)
    x, v = torch.randn(2, 5, 48, device=DEVICE), torch.randn(2, 64, device=DEVICE)
    layer.condition(v)
    assert torch.equal(layer(x), base(x))
    layer(x).pow(2).sum().backward()
    assert layer.head[-1].weight.grad.abs().sum() > 0
    assert base.weight.grad is None


def test_hyper_adapter_baked_delta_matches_forward():
    base = nn.Linear(48, 40).to(DEVICE)
    layer = ZeroBloatBitWalkHyperAdapter(base, rank=8)
    layer.sliders = torch.randn(8, device=DEVICE)
    x = torch.randn(5, 48, device=DEVICE)
    baked = nn.functional.linear(x, base.weight + layer.delta_weight(layer.sliders), base.bias)
    assert torch.allclose(layer(x), baked, atol=1e-5)


def test_svd_basis_rebuilds_low_rank_delta():
    delta = torch.randn(40, 6, device=DEVICE) @ torch.randn(6, 48, device=DEVICE)
    u, s, v = build_svd_kitchen_basis(delta, rank=6)
    layer = ZeroBloatBitWalkHyperAdapter(nn.Linear(48, 40).to(DEVICE), rank=6, basis=(u, v))
    assert torch.allclose(layer.delta_weight(s), delta, atol=1e-3)


def test_recurrent_context_state_size_is_constant():
    layer = ZeroBloatBitWalkHyperAdapter(nn.Linear(16, 16).to(DEVICE), rank=8)
    ctx = RecurrentBitWalkHyperContext(16, rank=8).to(DEVICE)
    nn.init.normal_(ctx.candidate[-1].weight)
    embed, seen = nn.Embedding(100, 16).to(DEVICE), []

    def encode_chunk(ids):
        seen.append(ids.shape[1])
        return embed(ids)

    with torch.no_grad():
        state = ctx.stream(encode_chunk, torch.randint(0, 100, (2, 1300), device=DEVICE), [layer])
    assert seen == [512, 512, 276]
    assert state.shape == (2, 8) and layer.sliders is state


def test_engram_starts_as_identity_and_table_stays_on_cpu():
    engram = ArtificialEngramModule(32).to(DEVICE)
    assert engram.table.device.type == "cpu"
    assert engram.out.weight.device.type == DEVICE
    assert "table" in engram.state_dict()
    ids = torch.randint(0, 1000, (2, 12), device=DEVICE)
    hidden = torch.randn(2, 12, 32, device=DEVICE)
    out = engram(hidden, ids)
    assert torch.equal(out, hidden)
    out.sum().backward()
    assert engram.out.weight.grad.abs().sum() > 0


def test_engram_hash_is_causal_and_order_sensitive():
    engram = ArtificialEngramModule(32)
    ids = torch.randint(0, 1000, (1, 12))
    changed = ids.clone()
    changed[0, 6] += 1
    a, b = engram.hash_ids(ids), engram.hash_ids(changed)
    assert torch.equal(a[:, :6], b[:, :6]) and torch.equal(a[:, 9:], b[:, 9:])
    assert (a[:, 6] != b[:, 6]).all()
    assert (engram.hash_ids(torch.tensor([[5, 9]]))[0, 1] != engram.hash_ids(torch.tensor([[9, 5]]))[0, 1]).all()
    rows = engram.hash_ids(torch.randint(0, 150_000, (64, 512)))
    low = torch.tensor(engram.offsets)
    assert (rows >= low).all() and (rows < low + torch.tensor(engram.primes)).all()


# (e) subtractive grader


def test_grader_never_penalises_shared_prefixes():
    codec = make_codec()
    goal = torch.randint(0, 4, (32,), device=DEVICE)
    anti = goal.clone()
    anti[16:] = (anti[16:] + 1) % 4  # same first half, different second half
    goal_v, anti_v = codec.encode(codec.pack_int64(goal[None])), codec.encode(codec.pack_int64(anti[None]))
    prefixes = torch.cat([codec.encode(codec.pack_int64(goal[None]), length=n) for n in range(1, 17)])
    grader = SubtractiveMatrixGrader(goal_v, anti_v, prefixes=prefixes, tau=0.0)
    assert grader.penalty(prefixes).max() < 1e-5
    assert grader.penalty(goal_v).item() < 1e-5
    assert grader(goal_v).item() == pytest.approx(1.0, abs=1e-5)
    assert grader.penalty(anti_v).item() > 0.5
    # Without the explicit prefix rows, a half-length prefix is still penalised.
    assert SubtractiveMatrixGrader(goal_v, anti_v, tau=0.0).penalty(prefixes[-1:]).item() > 0.1


def test_grader_drops_anti_patterns_inside_goal_span():
    goal = torch.randn(3, 64, device=DEVICE)
    grader = SubtractiveMatrixGrader(goal, goal[:1] + goal[1:2])
    assert len(grader.anti_perp) == 0
    assert torch.isfinite(grader(torch.randn(10, 64, device=DEVICE))).all()


# (f) swarm


def test_swarm_subspaces_do_not_interfere():
    codec = SwarmRoPECodec(256, 4).to(DEVICE)
    paths = codec.sub.random_paths(4000).view(1000, 4)
    parts = codec.encode(paths)
    gram = parts @ parts.transpose(1, 2)
    assert (gram - torch.diag_embed(gram.diagonal(dim1=1, dim2=2))).abs().max() == 0
    assert torch.equal(codec.decode(parts.sum(1)), paths)


def test_swarm_gate_and_leave_one_out_rewards():
    swarm = LatentAgentSwarm(d_llm=32, vocab_symbols=10, steps=4, workers=2, d=64).to(DEVICE)
    good, bad = torch.tensor([0, 3, 1, 2], device=DEVICE), torch.tensor([1, 3, 3, 3], device=DEVICE)
    paths = swarm.codec.sub.pack_int64(torch.stack([good, bad]))[None]
    out = swarm(paths, torch.tensor([[1, 2]], device=DEVICE))
    assert out["valid"].tolist() == [[True, False]]
    assert (out["slots"][0, 1] == 0).all() and (out["slots"][0, 0] != 0).any()
    grader = SubtractiveMatrixGrader(out["parts"][0, :1])
    rewards = swarm.marginal_rewards(out["parts"], grader)
    assert rewards[0].tolist() == pytest.approx([1.0, 0.0], abs=1e-5)


def test_latent_orchestrator_exchanges_only_other_workers_states():
    torch.manual_seed(7)
    orchestrator = LatentSwarmOrchestrator(workers=3, d_agent=8, d_bus=24).to(DEVICE)
    states = torch.randn(2, 3, 8, device=DEVICE)
    before = orchestrator(states)

    changed = states.clone()
    changed[:, 0] += 2
    after = orchestrator(changed)
    assert torch.allclose(before["incoming"][:, 0], after["incoming"][:, 0])
    assert not torch.allclose(before["incoming"][:, 1], after["incoming"][:, 1])
    assert before["bus"].shape == (2, 24) and before["incoming"].shape == (2, 3, 8)
    assert torch.equal(before["parts"][:, 0, 8:16], torch.zeros_like(before["parts"][:, 0, 8:16]))

    active = torch.tensor([[False, True, True], [True, True, False]], device=DEVICE)
    masked = orchestrator(states, active)
    assert torch.equal(masked["parts"][~active], torch.zeros_like(masked["parts"][~active]))
    assert torch.equal(masked["active"], active)


def test_latent_orchestrator_rejects_wrong_shapes_and_masks():
    orchestrator = LatentSwarmOrchestrator(workers=2, d_agent=8, d_bus=16)
    with pytest.raises(ValueError, match="states must have shape"):
        orchestrator(torch.randn(1, 2, 7))
    with pytest.raises(ValueError, match="floating-point latent vectors"):
        orchestrator(torch.ones(1, 2, 8, dtype=torch.long))
    with pytest.raises(ValueError, match="active must be a bool tensor"):
        orchestrator(torch.randn(1, 2, 8), torch.ones(1, 2))


# bridge and RL


def test_bridge_norm_and_corruption():
    weight = torch.randn(50, 24, device=DEVICE) * 3
    bridge = BitWalkSoftTokenBridge(64, weight).to(DEVICE)
    norms = bridge(torch.randn(7, 64, device=DEVICE)).norm(dim=-1)
    assert torch.allclose(norms, weight.norm(dim=-1).mean().expand_as(norms), rtol=1e-4)
    for paths in (torch.tensor([5, 5, 7]), torch.tensor([9])):
        assert (corrupt_paths(paths) != paths).all()


def test_alignment_step_teaches_a_tiny_llm_to_read_the_token():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=16,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    llm = Qwen2ForCausalLM(config).to(DEVICE)
    codec = make_codec(d=64, steps=4)
    bridge = BitWalkSoftTokenBridge(64, llm.get_input_embeddings().weight, hidden=64).to(DEVICE)
    optimizer = torch.optim.AdamW([*llm.parameters(), *bridge.parameters()], lr=2e-3)
    for _ in range(150):
        paths = codec.random_paths(64)
        answer = codec.unpack_int64(paths) + 4
        prompt = torch.ones(64, 2, dtype=torch.long, device=DEVICE)
        ids = torch.cat([prompt, answer], 1)
        labels = torch.cat([prompt * -100, answer], 1)
        stats = forced_latent_alignment_step(llm, bridge, codec, paths, ids, labels, soft_pos=1, optimizer=optimizer)
    assert stats["ce"] < 0.7  # chance is ln 4 = 1.39
    assert stats["kl"] > 0.5


def test_grpo_improves_score_and_finds_valid_walks():
    codec = make_codec(steps=8)
    goal = codec.pack_int64(torch.tensor([[0, 3, 2, 3, 1, 3, 2, 3]], device=DEVICE))
    replay = ReplayGoals(codec.encode(goal))
    policy = LatentBitWalkGRUProposer(steps=8, hidden=64).to(DEVICE)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
    history = [grpo_rl_step(policy, codec, replay, optimizer, update_replay=False) for _ in range(150)]
    assert history[0]["score"] < 0.4
    assert history[-1]["score"] > 0.95 and history[-1]["exact"] > 0.95
    grpo_rl_step(policy, codec, replay, optimizer, evolve_population=2000)
    assert 0 < len(replay.goals) + len(replay.anti) <= 2 * replay.capacity


def test_evolution_finds_the_goal():
    codec = make_codec()
    goal = codec.random_paths(1)
    grader = SubtractiveMatrixGrader(codec.encode(goal))
    best = evolve(codec, codec.random_paths(256), grader, generations=40)
    assert best[0] == goal[0]


def test_halt_codec_drops_everything_after_the_stop():
    codec = RoPEBitWalkCodec(d=256, steps=32, halt=True)
    symbols = torch.randint(0, 3, (500, 32))
    stop = torch.randint(0, 33, (500,))  # 32: no HALT at all
    late = torch.arange(32) >= stop[:, None]
    noisy = torch.where(torch.arange(32) == stop[:, None], 3, symbols)  # random moves after the HALT
    clean = codec.pack_int64(symbols.masked_fill(late, 3))
    v = codec.encode(codec.pack_int64(noisy))
    assert v.equal(codec.encode(clean)) and codec.decode(v).equal(clean)
    assert torch.allclose(v.norm(dim=-1), torch.ones(500), atol=1e-5)
