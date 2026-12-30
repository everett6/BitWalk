import pytest
import torch

from bitwalk.fsq_language import LearnedBitWalkFSQ, RunningNorm, annealed, bit_usage_loss, hamming_distance, unique_thoughts


def fsq(**kw):
    torch.manual_seed(0)
    return LearnedBitWalkFSQ(32, **kw)


def test_bits_int64_and_rotary_vector_hold_the_same_thought():
    f = fsq()
    codes = torch.tensor([0, -1, 2**63 - 1, -(2**63), *torch.randint(-(2**62), 2**62, (500,)).tolist()])
    bits = f.unpack(codes)
    assert f.pack(bits).dtype == torch.int64 and f.pack(bits).equal(codes)
    v = f.codec.encode_bits(bits)
    assert torch.allclose(v, f.codec.encode(codes), atol=1e-5) and f.codec.decode(v).equal(codes)
    v, codes, bits, _ = f(torch.randn(3, 5, 32))
    assert codes.shape == (3, 5) and f.codec.decode(v).equal(codes) and set(bits.unique().tolist()) == {0.0, 1.0}


def test_every_loss_reaches_the_encoder():
    f = fsq(words=torch.randn(20, 16), tokens=8)
    target = torch.randint(0, 20, (6, 8))
    for loss in (lambda v, b: v[:, 0].square().sum(), lambda v, b: bit_usage_loss(b), lambda v, b: f.rosetta_loss(b, target)):
        f.zero_grad()
        before = f.encoder.weight.detach().clone()
        v, _, bits, _ = f(torch.randn(6, 32))
        loss(v, bits).backward()
        assert f.encoder.weight.grad.isfinite().all()
        torch.optim.SGD(f.encoder.parameters(), 0.1).step()
        assert not f.encoder.weight.equal(before)


def test_the_usage_loss_punishes_dead_and_repeated_bits_and_revives_them():
    good = torch.randint(0, 2, (4096, 64)).float()
    dead, twins = good.clone(), good.clone()
    dead[:, :32] = 1
    twins[:, 32:] = twins[:, :32]
    low = bit_usage_loss(good)
    assert low < 0.01 and bit_usage_loss(dead) > 0.4 and bit_usage_loss(twins) > low + 0.01
    assert bit_usage_loss(torch.ones(9, 64)) == 1 and bit_usage_loss(good[:, :1].expand(-1, 64)) > 0.9
    f, x = fsq(), torch.randn(512, 32)
    torch.nn.init.constant_(f.encoder.bias, 1.5)  # nearly every bit starts at 1
    optimizer, first = torch.optim.Adam(f.parameters(), 0.02), bit_usage_loss(f(x)[2]).item()
    for _ in range(60):
        optimizer.zero_grad()
        bit_usage_loss(f(x)[2]).backward()
        optimizer.step()
    assert bit_usage_loss(f(x)[2]) < first / 3


def test_the_rosetta_head_learns_from_bits_and_is_off_at_inference():
    f, x, target = fsq(words=torch.randn(20, 16), tokens=8), torch.randn(16, 32), torch.randint(0, 20, (16, 8))
    optimizer = torch.optim.Adam(f.parameters(), 3e-3)
    for _ in range(200):
        optimizer.zero_grad()
        loss = f.rosetta_loss(f(x)[2], target)
        loss.backward()
        optimizer.step()
    assert loss < 0.1
    f.eval()
    with pytest.raises(RuntimeError):
        f.rosetta_loss(f(x)[2], target)
    codes = f(x)[1]
    f.rosetta = None
    assert f(x)[1].equal(codes)


def test_hash_helpers():
    codes = torch.tensor([[[1, 2], [1, 3], [1, 2], [-1, 2]], [[5, 5], [5, 5], [5, 5], [0, 0]]])
    assert unique_thoughts(codes).tolist() == [[True, True, False, True], [True, False, False, True]]
    assert unique_thoughts(codes[1], torch.tensor([False, True, True, True])).tolist() == [False, True, False, True]
    assert hamming_distance(torch.tensor([0, 5, -1]), torch.tensor([-1, 4, -1])).tolist() == [64, 1, 0]


def test_soft_bits_harden_as_tau_falls_and_are_never_used_at_inference():
    f, x = fsq(), torch.randn(200, 32)
    hard, codes, _, _ = f.eval()(x)
    f.train()
    gaps = []
    for progress in (0, 0.5, 1):
        f.tau = annealed(progress)
        v, same, bits, _ = f(x)
        assert same.equal(codes) and ((bits > 0) & (bits < 1)).any()
        gaps.append((v - hard).norm(dim=-1).mean().item())
        f.zero_grad()
        v[:, 0].sum().backward()
        assert f.encoder.weight.grad.isfinite().all() and f.encoder.weight.grad.abs().sum() > 0
    assert annealed(0) == 1 and abs(annealed(1) - 0.05) < 1e-9 and gaps[0] > gaps[1] > gaps[2]
    assert f.eval()(x)[0].equal(hard)
    assert bit_usage_loss(torch.full((100, 64), 0.51)) == 1  # nearly balanced as numbers, but every bit is always 1


def test_bits_differ_between_problems_even_if_the_states_share_a_large_offset():
    offset, f, norm = 20 * torch.randn(32), fsq(), RunningNorm(32)
    draw = lambda: offset + torch.randn(64, 32)  # noqa: E731
    for _ in range(50):
        norm(draw())
    used = lambda x: ((f.quantize(f.logits(x)).mean(0) - 0.5).abs() < 0.45).sum()  # noqa: E731
    x = draw()
    assert used(norm.eval()(x)) > 55 > 40 > used(x)
    assert norm(x).equal(norm(x))  # nothing moves at inference
