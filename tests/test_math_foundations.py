"""Numerical checks behind docs/BITWALK_MATHEMATICAL_FOUNDATIONS.md. A passing test is evidence, not a proof: the proofs are in
that document and in formal/BitWalkFoundations.lean. Everything here runs on the CPU."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch

from bitwalk.codec import HALT, RoPEBitWalkCodec, after_halt
from bitwalk.fsq_language import bit_usage_loss
from bitwalk.unified_cell import UnifiedBitWalkCell, workspace_metrics
from bitwalk.unified_kernels import fused_rmsnorm, fused_scaled_rope_embed, fused_scaled_ste_bitpack
from scripts.bench_unified_cell import OPS

MIN64, MAX64 = -(2**63), 2**63 - 1


def _bits(codec, codes):
    s = codec.unpack_int64(codes)
    return torch.stack([s & 1, s >> 1 & 1], -1).flatten(-2).float()


# --- packing and codec ------------------------------------------------------------------------------------------------


def test_packing_is_a_bijection_at_the_sign_bit_and_edges():
    c = RoPEBitWalkCodec()
    edge = torch.tensor([0, 1, -1, MIN64, MIN64 + 1, MAX64, 1 << 62, 3 << 61])
    words = torch.cat([edge, torch.randint(MIN64, MAX64, (2000,))])
    assert c.pack_int64(c.unpack_int64(words)).equal(words)
    assert c.unpack_int64(torch.tensor(MIN64)).tolist() == [0] * 31 + [2]
    assert c.decode(c.encode(words)).equal(words)


def _fp32_radius(codec):
    """Noise radius of the table as it is stored, over all 4**T words. Every float32 is an integer times 2**-149, so the Gram matrix
    is exact. Words need no enumeration: the worst symbol at each other step can be chosen on its own."""
    T, atoms = codec.steps, codec.atoms.flatten(0, 1).double().numpy()
    table = np.vectorize(lambda x: int(x * 2**149), otypes=[object])(atoms)
    assert (np.vectorize(lambda i: i / 2**149, otypes=[float])(table) == atoms).all()
    G, best = table.dot(table.T), math.inf
    for t in range(T):
        for right in range(4):
            for wrong in set(range(4)) - {right}:
                a, b = 4 * t + right, 4 * t + wrong
                gap = G[a, a] - G[b, a] + sum(min(G[a, 4 * u + v] - G[b, 4 * u + v] for v in range(4)) for u in range(T) if u != t)
                best = min(best, gap / 2**298 / math.sqrt(T) / math.sqrt((G[a, a] + G[b, b] - 2 * G[a, b]) / 2**298))
    return best


@pytest.mark.parametrize("d,T", [(256, 32), (96, 32), (64, 32)])
def test_stored_float32_table_keeps_the_radius(d, T):
    r = 1 / math.sqrt(2 * T)
    assert r - 2e-8 < _fp32_radius(RoPEBitWalkCodec(d, T)) <= r


@pytest.mark.parametrize("d,T", [(256, 32), (128, 32), (96, 32), (64, 32), (12, 4), (8, 2), (2, 1)])
def test_radius_is_sharp_also_with_opposite_atoms(d, T):
    c, r = RoPEBitWalkCodec(d, T), 1 / math.sqrt(2 * T)
    w = c.random_paths(256)
    v, s = c.encode(w), c.unpack_int64(w)
    assert torch.allclose(v.norm(dim=-1), torch.ones(256), atol=1e-5)
    noise = torch.randn_like(v)
    assert c.decode(v + 0.998 * r * noise / noise.norm(dim=-1, keepdim=True)).equal(w)
    # Aim at a wrong symbol whose atom is orthogonal to the right one. Every symbol has one.
    right, atoms = c.atoms[0, s[:, 0]], c.atoms[0]
    wrong = atoms[(right @ atoms.T).abs().argmin(-1)]
    aim = (wrong - right) / math.sqrt(2)
    assert c.decode(v + 0.998 * r * aim).equal(w)
    assert (c.decode(v + 1.002 * r * aim) != w).all()


def test_opposite_atoms_are_d_over_T_symbols_apart_not_always_two():
    for d, T, apart in ((64, 32, 2), (96, 32, 3)):
        a = RoPEBitWalkCodec(d, T).atoms.flatten(0, 1).double()
        t, s = np.divmod(np.arange(4 * T), 4)
        want = (t[:, None] == t) * ((s[:, None] == s) * 1.0 - (abs(s[:, None] - s) == apart) * 1.0)
        assert np.abs((a @ a.T).numpy() - want).max() < 1e-6


def test_why_steps_must_divide_d_in_the_tight_case():
    # d=8, T=3 passes 4T <= 2d but 3 does not divide 8: two different paths then have the same vector.
    with pytest.raises(ValueError, match="exact mode"):
        RoPEBitWalkCodec(8, 3)
    w = np.pi * (np.arange(4) + 0.5) / 4

    def path(symbols):
        return sum(np.exp(1j * (t + 1 + 3 * c) * w) for t, c in enumerate(symbols))

    assert np.abs(path((0, 1, 2)) - path((1, 1, 3))).max() < 1e-12


def test_bf16_rounding_of_a_code_stays_inside_the_radius():
    c = RoPEBitWalkCodec()
    w = c.random_paths(5000)
    v = c.encode(w)
    assert (v.bfloat16().float() - v).norm(dim=-1).max() < 2**-8 < 1 / 8
    assert c.decode(v.bfloat16()).equal(w)


def test_halt_codec_reads_and_writes_the_same_vector():
    c = RoPEBitWalkCodec(halt=True)
    w = c.decode(c.encode(c.random_paths(200)))
    early = c.pack_int64(torch.tensor([HALT] * 32))  # stops at once
    w = torch.cat([w, early[None], torch.zeros(1, dtype=torch.long)])  # and one that never stops
    bits = _bits(c, w).requires_grad_()
    v = c.encode_bits(bits)
    assert torch.allclose(v, c.encode(w), atol=1e-6)
    assert torch.allclose(fused_scaled_rope_embed(w, c, bits=bits), fused_scaled_rope_embed(w, c), atol=1e-6)
    v.square().sum().backward()
    assert bits.grad.isfinite().all()
    # The signal is 1/sqrt(steps in use), so the radius only grows.
    used = (~after_halt(c.unpack_int64(w))).sum(-1, keepdim=True)
    noise = torch.randn(len(w), 256)
    assert c.decode(c.encode(w) + 0.998 / (2 * used).sqrt() * noise / noise.norm(dim=-1, keepdim=True)).equal(w)


# --- RMSNorm ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("d", [1, 2, 64])
@pytest.mark.parametrize("size", [0.0, 1e-4, 1e-2, 1.0, 100.0])
def test_rmsnorm_jacobian_matches_the_formula_and_its_bounds(d, size):
    eps = 1e-6
    gamma, x = torch.rand(d) + 0.5, torch.randn(d)
    x = size * x / x.norm()
    jac = torch.autograd.functional.jacobian(lambda v: fused_rmsnorm(v, gamma, eps), x).double()
    g, x = gamma.double(), x.double()
    r = (x.square().mean() + eps).sqrt()
    want = torch.diag(g / r) @ (torch.eye(d, dtype=torch.double) - x[:, None] * x / (d * r**2))
    assert torch.allclose(jac, want, rtol=1e-4, atol=1e-6 * float(g.max() / r))  # the two parts of an entry can cancel
    top, slack = torch.linalg.matrix_norm(jac, 2), 1 + 1e-4
    assert top <= slack * g.max() / r <= slack**2 * g.max() / eps**0.5
    if size == 0:  # finite at zero, and the global bound is reached there
        assert top == pytest.approx(float(g.max()) / eps**0.5, rel=1e-4)


# --- the sign quantizer -----------------------------------------------------------------------------------------------


def test_sign_quantizer_margin_is_sharp_and_bit_63_is_the_sign_bit():
    z = torch.randn(500, 64)
    code, _, zs = fused_scaled_ste_bitpack(z, scale=3.0)
    mu = zs.abs().amin(-1, keepdim=True)
    shake = (torch.rand_like(z) * 2 - 1) * mu * 0.999
    assert fused_scaled_ste_bitpack(zs + shake, scale=1.0)[0].equal(code)
    j = zs.abs().argmin(-1, keepdim=True)
    push = torch.zeros_like(z).scatter(-1, j, -1.001 * zs.gather(-1, j))
    assert (fused_scaled_ste_bitpack(zs + push, scale=1.0)[0] ^ code).equal(torch.ones_like(code) << j[:, 0])
    only63 = -torch.ones(64)
    only63[63] = 1.0
    assert fused_scaled_ste_bitpack(only63, scale=3.0)[0].item() == MIN64
    assert fused_scaled_ste_bitpack(torch.ones(64), scale=3.0)[0].item() == -1


def test_sign_quantizer_at_zero_and_nan():
    # The rule is z > 0, so 0 and -0.0 give bit 0. NaN also gives 0 without any warning: a code is no sign of a healthy cell.
    z = torch.full((64,), -1.0)
    z[:4] = torch.tensor([0.0, -0.0, math.nan, 1e-30])
    assert fused_scaled_ste_bitpack(z, scale=3.0)[0].item() == 0b1000


def test_logged_margin_is_a_mean_and_not_a_guarantee():
    z = torch.ones(2, 1, 1, 64)
    z[0] = 9.0
    z[1, 0, 0, 5] = 0.0
    assert workspace_metrics(torch.zeros(2, 1, 1, dtype=torch.long), z)["z_min_margin"] == 4.5  # the worst one is 0


# --- valid states -----------------------------------------------------------------------------------------------------


def test_halt_projection_lands_in_the_valid_set_and_keeps_valid_words():
    cell = UnifiedBitWalkCell(d_llm=8, d_w=32, heads=4, halt_codec=True)
    codes, _, _ = cell._quantize(torch.randn(50, 3, 4, 32))
    assert (cell.codec.unpack_int64(codes)[after_halt(cell.codec.unpack_int64(codes))] == HALT).all()
    assert cell.codec.decode(cell.codec.encode(codes)).equal(codes)


def test_a_valid_state_can_be_the_wrong_state():
    # v = 3 and one flipped bit: 2 is also below 97, so no projection onto 0..96 can notice the error.
    assert 0 <= 3 ^ 1 < 97 and 3 ^ 1 != 3
    # 96 and one flipped bit: 97 is invalid. A projection returns some valid state, but 96, 33 and others are all one flip away.
    assert sum((97 ^ 1 << i) < 97 for i in range(7)) > 1


# --- exact composition ------------------------------------------------------------------------------------------------


@torch.no_grad()
def _hand_built_cell() -> UnifiedBitWalkCell:
    """The real cell at its default size, with weights written by hand so that one call computes v -> op(v) mod 97.

    Input position j of ``H_tilde`` names the operation (one-hot in the first four entries). The MLP has one unit per pair
    (v, op): 97 * 4 = 388 of its 512 units. Nothing is trained, and no operation is read from text.
    """
    cell, beta = UnifiedBitWalkCell(d_llm=64).eval(), 8.0
    d, block, atoms = cell.d_w, cell.block_disc, cell.codec.atoms
    for p in (cell.W_r.weight, cell.E_reg, cell.W_M.weight, cell.W_M0.weight, cell.q_d_mem.weight, cell.kv_d_mem.weight,
              cell.o_d_mem.weight, block.out_own.weight, block.out_ctx.weight, block.mlp[0].weight, block.mlp[2].weight,
              block.mlp[2].bias, cell.W_q.weight):  # fmt: skip
        p.zero_()
    for j in range(7):  # channel j = bit j of v, as -1 or 1
        ones = atoms[j // 2, 1] + atoms[j // 2, 3] if j % 2 == 0 else atoms[j // 2, 2] + atoms[j // 2, 3]
        cell.W_r.weight[j] = 2 * math.sqrt(32 / d) * ones
        cell.E_reg[:, j] = -1
    for o in range(4):  # channels 7 and 8 = the two bits of the operation
        cell.W_M.weight[7, o], cell.W_M.weight[8, o] = (2 * (o & 1) - 1) / 8, (2 * (o >> 1) - 1) / 8
    for j in (7, 8):
        cell.kv_d_mem.weight[d + j, j] = cell.o_d_mem.weight[j, j] = 1
    block.mlp[0].bias.fill_(-beta)
    for v in range(97):
        for o, f in enumerate(OPS.values()):
            i, key = 4 * v + o, [2 * (v >> j & 1) - 1 for j in range(7)] + [2 * (o & 1) - 1, 2 * (o >> 1) - 1]
            # All 9 signs agree: 9 - 8 = 1. Otherwise at most 7 - 8 = -1, where GELU is almost 0.
            block.mlp[0].weight[i, :9] = beta * torch.tensor(key) / math.sqrt(d / 9)
            block.mlp[0].bias[i] = -8 * beta
            block.mlp[2].weight[9:16, i] = torch.tensor([2 * (f(v) >> j & 1) - 1 for j in range(7)]) / beta
    cell.W_q.bias.fill_(-4)
    for j in range(7):
        cell.W_q.weight[j, 9 + j], cell.W_q.bias[j] = 1, 0
    return cell


@pytest.fixture(scope="module")
def built():
    cell = _hand_built_cell()
    v, o = torch.arange(97).repeat_interleave(4), torch.arange(4).repeat(97)
    want = torch.tensor([f(s) for s in range(97) for f in OPS.values()])
    return cell, torch.eye(4, 64)[o][:, None], v[:, None, None].expand(-1, 1, 4).contiguous(), want[:, None, None]


@torch.no_grad()
def test_real_cell_class_can_hold_the_mod97_machine(built):
    cell, h, b, want = built
    out = cell(h, h, None, b)
    assert len(want) == 388 and (out.B_codes == want).all()
    assert out.z_logits.abs().min() > 11.9
    # Zero weights cut C and H0 off, so the next code depends on (code, operation) only. That is what makes 388 checks enough.
    again = cell(h, 50 * torch.randn_like(h), 50 * torch.randn_like(out.C), b)
    assert again.z_logits.equal(out.z_logits)


@torch.no_grad()
def test_real_cell_class_composes_exactly_over_many_steps(built):
    cell, h, _, _ = built
    rng, v, code, c = random.Random(0), 41, torch.full((1, 1, 4), 41), None
    for _ in range(1000):
        o = rng.randrange(4)
        out = cell(h[o : o + 1], h[o : o + 1], c, code)
        v, code, c = list(OPS.values())[o](v), out.B_codes, out.C
        assert (code == v).all()


@torch.no_grad()
def test_lipschitz_margin_bound_on_the_real_read_out(built):
    cell, h, b, _ = built
    seen = []
    hook = cell.norm_q.register_forward_pre_hook(lambda _m, a: seen.append(a[0]))
    code, z = (out := cell(h, h, None, b)).B_codes, out.z_logits
    hook.remove()
    s, d = seen[0].float(), cell.d_w
    slope = 3 * cell.W_q.weight.norm(dim=-1).max() * cell.norm_q.weight.abs().max()
    size = s.norm(dim=-1, keepdim=True)
    for share in (0.05, 0.3, 0.6, 0.9):  # the slope must hold on the whole ball, so it uses the smallest norm inside
        rho = share * size
        fits = slope * rho / (((1 - share) * size).square() / d + cell.norm_q.eps).sqrt() < z.abs().amin(-1, keepdim=True)
        noise = torch.randn_like(s)
        got = cell._quantize(s + rho * noise / noise.norm(dim=-1, keepdim=True))[0]
        assert (got == code)[fits[..., 0]].all()
        assert fits.all() or share > 0.05


# --- noise ------------------------------------------------------------------------------------------------------------


def test_a_continuous_map_reaches_the_least_possible_stretch():
    # x -> clip(L x, -1, 1) keeps one bit forever under noise up to eps with L = 1 + 2 eps / gap, the lower bound of must_expand.
    eps = 0.25
    gap = 2 * (1 - eps)
    L = 1 + 2 * eps / gap
    for sign in (1, -1):
        x = sign * 1.0
        for k in range(1000):
            x = max(-1.0, min(1.0, L * x)) - sign * eps  # the worst noise pushes toward zero
            assert sign * x >= 1 - eps
    x = y = 1.0
    for _ in range(4):  # no stretch: the same noise brings +1 and -1 together after gap / (2 eps) = 4 steps
        x -= eps
    assert x == y - 1.0 == 0.0


def test_bit_usage_gradient_formula():
    n, D = 32, 64
    z = (torch.randn(n, D, dtype=torch.double) * 2).requires_grad_()
    x = 2 * (z > 0).double() - 1
    soft = z.sigmoid()
    bits = (z > 0).double() + soft - soft.detach()
    (grad,) = torch.autograd.grad(bit_usage_loss(bits), z)
    m = x.mean(0)
    C = x.T @ x / n - m[:, None] * m
    C.fill_diagonal_(0)
    slope = (soft * (1 - soft)).detach()
    want = 8 * slope / (n * D * (D - 1)) * ((x - m) @ C) + 4 * slope / (n * D) * m
    assert torch.allclose(grad, want, atol=1e-12)
