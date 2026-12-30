"""The fused kernels must match the PyTorch reference; without a GPU the same checks run on the fallback."""

import pytest
import torch

from bitwalk import BitWalkThinkingCore, RoPEBitWalkCodec
from bitwalk.fsq_language import LearnedBitWalkFSQ
from bitwalk.triton_kernels import available, fused_int64_rope_embed, fused_ste_bitpack

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]
EDGES = torch.tensor([0, -1, 2**63 - 1, -(2**63), 1, 2])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steps,d", [(32, 256), (32, 128), (7, 60), (1, 4)])
def test_embedding_and_its_gradient_match_the_codec(device, steps, d):
    codec = RoPEBitWalkCodec(d, steps).to(device)
    codes = torch.cat([EDGES, torch.randint(-(2**62), 2**62, (300,))]).to(device).view(2, -1)
    assert torch.allclose(fused_int64_rope_embed(codes, codec), codec.encode(codes), atol=1e-5, rtol=0)
    bits = ((codes[..., None] >> torch.arange(2 * steps, device=device)) & 1).float()
    a, b, pull = bits.clone().requires_grad_(), bits.clone().requires_grad_(), torch.randn(*codes.shape, d, device=device)
    fused, plain = fused_int64_rope_embed(codes, codec, a), codec.encode_bits(b)
    fused.backward(pull)
    plain.backward(pull)
    assert torch.allclose(fused, plain, atol=1e-5, rtol=0) and torch.allclose(a.grad, b.grad, atol=1e-5, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tau", [1.0, 0.3, 0.05])
@pytest.mark.parametrize("n", [64, 10])
def test_bitpack_and_its_gradient_match_pytorch(device, tau, n):
    z = 3 * torch.randn(5, 40, n, device=device)
    z[0, 0, :2] = torch.tensor([0.0, -0.0])  # zero is not above zero
    z[0, 1], z[0, 2] = 1e4, -1e4
    a, b, pull = z.clone().requires_grad_(), z.clone().requires_grad_(), torch.randn_like(z)
    codes, bits = fused_ste_bitpack(a, tau)
    p = (b / tau).sigmoid()
    hard = (b > 0).float() + (p - p.detach())
    bits.backward(pull)
    hard.backward(pull)
    assert codes.dtype == torch.int64 and bits.equal(hard) and torch.allclose(a.grad, b.grad, atol=1e-5, rtol=1e-5)
    if n == 64:
        assert codes.equal(LearnedBitWalkFSQ(8).to(device).pack(hard))


@pytest.mark.parametrize("device", DEVICES)
def test_slices_empty_batches_and_halting_codecs_work(device):
    codec = RoPEBitWalkCodec(256, 32).to(device)
    codes = torch.randint(-(2**62), 2**62, (6, 8), device=device)
    assert torch.allclose(fused_int64_rope_embed(codes[:, ::2], codec), codec.encode(codes[:, ::2]), atol=1e-5)
    assert fused_int64_rope_embed(codes[:0], codec).shape == (0, 8, 256)
    halting = RoPEBitWalkCodec(256, 32, halt=True).to(device)
    assert fused_int64_rope_embed(codes, halting).equal(halting.encode(codes))
    assert available(codes) == (device == "cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("memory,half", [(True, False), (False, False), (True, True)])
def test_a_captured_rollout_gives_the_same_thoughts_and_gradients(memory, half):
    torch.manual_seed(0)
    core = BitWalkThinkingCore(torch.randn(50, 32).cuda(), d=64, layers=2, heads=4, memory=memory)
    core.eval()  # the running statistics must not move between the two ways
    mask = torch.ones(3, 9, device="cuda", dtype=torch.long)
    mask[0, :4] = 0

    def run(graph: bool, seed: int):
        torch.manual_seed(seed)
        core.zero_grad()
        start, facts = core.begin(torch.randn(3, 9, 32).cuda(), torch.randn(3, 9, 32).cuda(), mask)
        with torch.autocast("cuda", torch.bfloat16, enabled=half):
            states = core.think(start, facts, mask, 5, use_cuda_graph=graph)
        sum((i + 1) * (s.v.sin().sum() + s.logits.cos().sum()) for i, s in enumerate(states)).backward()
        return states, {n: p.grad.clone() for n, p in core.named_parameters() if p.grad is not None}

    limit = 2e-2 if half else 1e-4  # BF16 rounds: both ways are 8% from full precision and 0.4% from each other
    for seed in (1, 2):  # the second call replays the graph on new numbers
        (plain, want), (fast, got) = run(False, seed), run(True, seed)
        assert all(a.codes.equal(b.codes) and torch.allclose(a.v, b.v, atol=1e-5) for a, b in zip(plain, fast))
        assert want.keys() <= got.keys() and all((want[n] - got[n]).norm() <= limit * want[n].norm() + 1e-6 for n in want)
        assert all(not got[n].any() for n in got.keys() - want.keys())
    assert len(core.graphs) == 1
    with torch.no_grad():
        start, facts = core.begin(torch.randn(3, 9, 32).cuda(), torch.randn(3, 9, 32).cuda(), mask)
        first = core.think(start, facts, mask, 5, use_cuda_graph=True)
        kept = first[-1].v.clone()
        core.think(start._replace(v=-start.v), facts, mask, 5, use_cuda_graph=True)
    assert first[-1].v.equal(kept)  # a later call does not overwrite earlier results


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("snap", [True, False])
def test_a_captured_lesson_gives_the_same_loss_and_gradients(snap):
    torch.manual_seed(0)
    core = BitWalkThinkingCore(torch.randn(50, 32).cuda(), d=64, layers=2, heads=4, snap=snap, words=torch.randn(20, 32).cuda())
    mask, goal = torch.ones(3, 9, device="cuda", dtype=torch.long), torch.randint(0, 20, (3, 4, 8)).cuda()
    hidden, words = torch.randn(3, 9, 32).cuda(), torch.randn(3, 9, 32).cuda()

    def run(graph: bool, teacher: float):
        core.zero_grad()
        core.eval()  # the running statistics must not move between the two ways
        start, facts = core.begin(hidden, words, mask)
        last, loss, bits = core.guided(start, facts, mask, goal, teacher, match=1.0, rosetta=0.25, use_cuda_graph=graph)
        (loss + bits.square().mean()).backward()
        return last, loss.detach(), {n: p.grad.clone() for n, p in core.named_parameters() if p.grad is not None and p.grad.any()}

    for teacher in (1.0, 0.0):  # certain, so both ways draw the same; the recording must follow the new value
        (a, x, want), (b, y, got) = run(False, teacher), run(True, teacher)
        assert torch.allclose(x, y, atol=1e-5) and a.codes.equal(b.codes) and torch.allclose(a.v, b.v, atol=1e-5)
        assert want.keys() == got.keys() and all((want[n] - got[n]).norm() <= 1e-3 * want[n].norm() + 1e-6 for n in want)
    assert len(core.graphs) == 1
    draws = []
    for _ in range(3):  # chance must be drawn anew at every replay
        start, facts = core.begin(hidden, words, mask)
        _, loss, _ = core.guided(start, facts, mask, goal, 0.5, corrupt=0.9, use_cuda_graph=True)
        loss.backward()
        draws.append(loss.item())
    assert len(set(draws)) == 3
    core.forget()
    torch.cuda.empty_cache()
    with torch.no_grad():
        assert len(core.think(*core.begin(hidden, words, mask), mask, 3, use_cuda_graph=True)) == 3
