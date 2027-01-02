"""CUDA/Triton kernel parity, BF16 safety, and CUDA-Graph-capture tests for ``bitwalk.unified_kernels``."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from bitwalk.codec import RoPEBitWalkCodec
from bitwalk.unified_cell import UnifiedBitWalkCell, UnifiedQwenDesignD, chunked_ce, chunked_ce_per_seq, stage_b_losses
from bitwalk.unified_kernels import (
    fused_bit_margin_loss,
    fused_gated_residual_rmsnorm,
    fused_online_ce_sum,
    fused_online_ce_vec,
    fused_rmsnorm,
    fused_scaled_rope_embed,
    fused_scaled_ste_bitpack,
    rotation_ste_bitpack,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def _ref_gated_res_rmsnorm(
    c: torch.Tensor, g: torch.Tensor, s: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    u = c.float() + torch.sigmoid(g.float()) * (s.float() - c.float())
    y = u * torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + eps)
    return (y * w.float()).to(c.dtype)


def _tiny_qwen_bf16(layers: int = 6, d: int = 64, heads: int = 4, kv_heads: int = 2, vocab: int = 128):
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
    return Qwen2ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 64), (7, 256), (2, 5, 896), (2, 3, 4, 256)])
def test_fused_rmsnorm_fwd_bwd(dtype, shape):
    torch.manual_seed(0)
    x0 = torch.randn(shape, device="cuda", dtype=dtype)
    w0 = torch.randn(shape[-1], device="cuda", dtype=dtype)
    dy = torch.randn(shape, device="cuda", dtype=dtype)

    x_ref, w_ref = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y_ref = _ref_rmsnorm(x_ref, w_ref)
    y_ref.backward(dy)

    x_got, w_got = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y_got = fused_rmsnorm(x_got, w_got)
    y_got.backward(dy)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    assert y_got.dtype == dtype and x_got.grad.dtype == dtype and w_got.grad.dtype == dtype
    assert torch.allclose(y_got, y_ref, atol=atol, rtol=atol)
    assert torch.allclose(x_got.grad, x_ref.grad, atol=atol, rtol=atol)
    assert torch.allclose(w_got.grad, w_ref.grad, atol=atol, rtol=atol * 2)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 32), (2, 5, 4, 256)])
def test_fused_gated_residual_rmsnorm_fwd_bwd(dtype, shape):
    torch.manual_seed(1)
    c0 = torch.randn(shape, device="cuda", dtype=dtype)
    g0 = torch.randn(shape, device="cuda", dtype=dtype)
    s0 = torch.randn(shape, device="cuda", dtype=dtype)
    w0 = torch.randn(shape[-1], device="cuda", dtype=dtype)
    dy = torch.randn(shape, device="cuda", dtype=dtype)

    vals_r = [t.clone().requires_grad_(True) for t in (c0, g0, s0, w0)]
    y_ref = _ref_gated_res_rmsnorm(*vals_r)
    y_ref.backward(dy)

    vals_g = [t.clone().requires_grad_(True) for t in (c0, g0, s0, w0)]
    y_got = fused_gated_residual_rmsnorm(*vals_g)
    y_got.backward(dy)

    atol = 1e-5 if dtype == torch.float32 else 3e-2
    assert torch.allclose(y_got, y_ref, atol=atol, rtol=atol)
    for got, ref in zip(vals_g, vals_r):
        assert got.grad.dtype == dtype
        assert torch.allclose(got.grad, ref.grad, atol=atol, rtol=atol)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_bits", [1, 6, 64])
def test_fused_scaled_ste_bitpack_fwd_bwd(dtype, n_bits):
    torch.manual_seed(2)
    z0 = torch.randn(3, 4, n_bits, device="cuda", dtype=dtype)
    if n_bits == 64:
        # Force sign bit 63 both positive and negative to verify two's complement packing.
        z0[0, 0, 63] = 2.5
        z0[0, 1, 63] = -2.5
    scale, tau = 3.0, 0.7
    gb = torch.randn(3, 4, n_bits, device="cuda")
    gz = torch.randn(3, 4, n_bits, device="cuda")

    zr = z0.clone().requires_grad_(True)
    zsr = zr.float() * scale
    onr = zsr > 0
    pr = (zsr / tau).sigmoid()
    bitsr = onr.to(torch.float32) + (pr - pr.detach())
    codesr = (onr.long() << torch.arange(n_bits, device="cuda")).sum(-1)
    ((bitsr * gb).sum() + (zsr * gz).sum()).backward()

    zg = z0.clone().requires_grad_(True)
    codesg, bitsg, zsg = fused_scaled_ste_bitpack(zg, scale=scale, tau=tau)
    ((bitsg * gb).sum() + (zsg * gz).sum()).backward()

    assert torch.equal(codesg, codesr)
    assert torch.equal(bitsg, bitsr)
    assert torch.allclose(zsg, zsr, atol=1e-6)
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    assert zg.grad.dtype == dtype
    assert torch.allclose(zg.grad, zr.grad, atol=atol, rtol=atol)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_bit_margin_loss_fwd_bwd(dtype):
    torch.manual_seed(3)
    z0 = torch.randn(5, 4, 64, device="cuda", dtype=dtype) * 2.5
    z0[0, 0, 0] = 0.0  # exact zero subgradient check
    g_out = torch.tensor(3.7, device="cuda", dtype=torch.float32)

    zr = z0.clone().requires_grad_(True)
    zf = zr.float().abs()
    lr = (F.relu(1.5 - zf).square() + F.relu(zf - 4.0).square()).mean()
    (lr * g_out).backward()

    zg = z0.clone().requires_grad_(True)
    lg = fused_bit_margin_loss(zg, tau_min=1.5, tau_max=4.0)
    (lg * g_out).backward()

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(lg, lr, atol=1e-5)
    assert zg.grad.dtype == dtype
    assert torch.allclose(zg.grad, zr.grad, atol=atol, rtol=atol)


@CUDA
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_fused_scaled_rope_embed_fwd_bwd(out_dtype):
    torch.manual_seed(4)
    codec = RoPEBitWalkCodec(d=256, steps=32, mode="exact", halt=False).cuda()
    z = torch.randn(2, 5, 4, 64, device="cuda")
    z[0, 0, 0, 63] = 3.0  # sign bit 63 set
    scale = math.sqrt(256)
    g = torch.randn(2, 5, 4, 256, device="cuda", dtype=out_dtype)

    # Without bits (no grad)
    codes, _, _ = fused_scaled_ste_bitpack(z, scale=1.0, tau=1.0)
    ref_nb = (codec.encode(codes) * scale).to(out_dtype)
    got_nb = fused_scaled_rope_embed(codes, codec, scale=scale, out_dtype=out_dtype)
    atol = 1e-5 if out_dtype == torch.float32 else 2e-2
    assert got_nb.dtype == out_dtype
    assert torch.allclose(got_nb, ref_nb, atol=atol, rtol=atol)

    # With bits (STE grad)
    codes_r, bits_r, _ = fused_scaled_ste_bitpack(z.clone(), scale=1.0, tau=1.0)
    bits_r = bits_r.detach().requires_grad_(True)
    ref_b = (codec.encode_bits(bits_r) * scale).to(out_dtype)
    ref_b.backward(g)

    bits_g = bits_r.detach().clone().requires_grad_(True)
    got_b = fused_scaled_rope_embed(codes_r, codec, scale=scale, bits=bits_g, out_dtype=out_dtype)
    got_b.backward(g)

    assert got_b.dtype == out_dtype and bits_g.grad.dtype == torch.float32
    assert torch.allclose(got_b, ref_b, atol=atol, rtol=atol)
    if out_dtype == torch.float32:
        assert torch.allclose(bits_g.grad, bits_r.grad, atol=1e-4, rtol=1e-3)
    else:
        # Backward runs matched-filter matmul in BF16 tensor cores (~10x faster); verify high cosine & bounded error.
        cos = F.cosine_similarity(bits_g.grad.flatten(), bits_r.grad.flatten(), dim=0).item()
        assert cos > 0.9999 and torch.allclose(bits_g.grad, bits_r.grad, atol=1.5e-1, rtol=2e-2)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vocab", [128, 1000, 151936])
def test_fused_online_ce_sum_fwd_bwd(dtype, vocab):
    torch.manual_seed(5)
    n = 16 if vocab < 100000 else 8
    logits0 = torch.randn(n, vocab, device="cuda", dtype=dtype)
    targets = torch.randint(0, vocab, (n,), device="cuda", dtype=torch.int64)
    targets[0] = -100
    targets[-1] = -100
    g_out = torch.tensor(1.0 / max(n - 2, 1), device="cuda", dtype=torch.float32)

    lr = logits0.clone().requires_grad_(True)
    loss_r = F.cross_entropy(lr.float(), targets, ignore_index=-100, reduction="sum")
    (loss_r * g_out).backward()

    lg = logits0.clone().requires_grad_(True)
    loss_g = fused_online_ce_sum(lg, targets)
    (loss_g * g_out).backward()

    assert torch.allclose(loss_g, loss_r, atol=1e-3, rtol=1e-4)
    assert lg.grad.dtype == dtype
    atol = 1e-5 if dtype == torch.float32 else 1e-3
    assert torch.allclose(lg.grad, lr.grad, atol=atol, rtol=atol)
    assert (lg.grad[targets == -100] == 0).all()


@CUDA
def test_fused_online_ce_all_ignored_and_strided():
    logits0 = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)[:, :257]
    targets = torch.full((4,), -100, device="cuda", dtype=torch.int64)
    lg = logits0.detach().requires_grad_(True)
    loss = fused_online_ce_sum(lg, targets)
    loss.backward()
    assert loss.item() == 0.0 and torch.isfinite(lg.grad).all() and (lg.grad == 0).all()


@CUDA
def test_all_six_kernels_are_cuda_graph_safe():
    """Captures fwd+bwd of all 6 Triton kernels inside a single CUDA Graph (fails immediately on any host sync)."""
    torch.manual_seed(6)
    codec = RoPEBitWalkCodec(d=256, steps=32, mode="exact", halt=False).cuda()
    x = torch.randn(4, 256, device="cuda", requires_grad=True)
    w = torch.ones(256, device="cuda", requires_grad=True)
    c = torch.randn(4, 256, device="cuda", requires_grad=True)
    g = torch.randn(4, 256, device="cuda", requires_grad=True)
    s = torch.randn(4, 256, device="cuda", requires_grad=True)
    z = torch.randn(4, 64, device="cuda", requires_grad=True)
    logits = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    targets = torch.tensor([1, 2, -100, 5], device="cuda", dtype=torch.int64)

    def step():
        y1 = fused_rmsnorm(x, w)
        y2 = fused_gated_residual_rmsnorm(c, g, s, w)
        codes, bits, zs = fused_scaled_ste_bitpack(z, scale=3.0, tau=1.0)
        lm = fused_bit_margin_loss(zs, tau_min=1.5, tau_max=4.0)
        emb = fused_scaled_rope_embed(codes, codec, scale=1.0, bits=bits, out_dtype=torch.bfloat16)
        ce = fused_online_ce_sum(logits, targets)
        return y1.sum() + y2.sum() + lm + emb.float().sum() + ce

    # Warmup (compiles Triton kernels)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            for t in (x, w, c, g, s, z, logits):
                t.grad = None
            step().backward()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for t in (x, w, c, g, s, z, logits):
            t.grad = None
        total = step()
        total.backward()

    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(total)
    for t in (x, w, c, g, s, z, logits):
        assert t.grad is not None and torch.isfinite(t.grad).all()


@CUDA
@pytest.mark.parametrize("chunk_size", [1, 4])
def test_design_d_bf16_cuda_end_to_end_and_precision_guards(chunk_size):
    torch.manual_seed(7)
    lm = _tiny_qwen_bf16()
    model = UnifiedQwenDesignD(
        lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", chunk_size=chunk_size
    )
    # RoPE atoms, quantization head, and halt head must stay FP32 even on BF16 Qwen!
    assert model.cell.codec.atoms.dtype == torch.float32
    assert model.cell.norm_q.weight.dtype == torch.float32
    assert model.cell.W_q.weight.dtype == torch.float32
    assert model.cell.halt_head.weight.dtype == torch.float32
    assert model.cell.W_gu.weight.dtype == torch.bfloat16

    with torch.no_grad():
        model.cell.g_out.fill_(0.5)
    x = torch.randint(0, 128, (2, 10), device="cuda")

    # 1. Exact prefix causality on CUDA (exercises enable_gqa + is_causal + chunked mask cache)
    x_alt = x.clone()
    cut = 5
    x_alt[:, cut + 1 :] = (x_alt[:, cut + 1 :] + 19) % 128
    model.eval()
    with torch.no_grad():
        o1 = model(input_ids=x, K=2)
        o2 = model(input_ids=x_alt, K=2)
    diff = (o1.hidden[:, : cut + 1] - o2.hidden[:, : cut + 1]).abs().max().item()
    assert diff < 5e-2, f"BF16 causal diff={diff}"

    # 2. Checkpointed fwd+bwd with fused stage_b_losses & fused chunked_ce
    model.train()
    out = model(input_ids=x, K=2, use_checkpoint=True)
    loss = chunked_ce(out.hidden[:, :-1], lm.lm_head.weight, x[:, 1:], chunk_toks=4)
    loss = loss + stage_b_losses(out.z_by_k[-1], tau_min=1.5, tau_max=4.0)["total"]
    loss.backward()
    for name, p in [
        ("g_out", model.cell.g_out),
        ("W_q", model.cell.W_q.weight),
        ("W_gu", model.cell.W_gu.weight),
        ("W_gs", model.cell.W_gs.weight),
        ("norm_c_out", model.cell.norm_c_out.weight),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"Bad grad {name}"

    # 3. KV-cache decode parity on CUDA (no host sync!)
    model.eval()
    with torch.no_grad():
        full = model(input_ids=x, K=2).hidden
        pref = model(input_ids=x[:, :5], K=2, use_cache=True)
        pieces, cache = [pref.hidden], pref.cache
        for t in range(5, 10):
            st = model(input_ids=x[:, t : t + 1], K=2, cache=cache, use_cache=True)
            pieces.append(st.hidden)
            cache = st.cache
        cat = torch.cat(pieces, dim=1)
    assert (full - cat).abs().max().item() < 1e-1


def test_kernel_guards():
    with pytest.raises(ValueError, match="64 bits"):
        fused_scaled_ste_bitpack(torch.zeros(2, 65))
    with pytest.raises(ValueError, match="64 bits"):
        rotation_ste_bitpack(torch.zeros(2, 65))
    with pytest.raises(ValueError, match="Shape mismatch"):
        fused_gated_residual_rmsnorm(torch.zeros(2, 8), torch.zeros(2, 4), torch.zeros(2, 8), torch.ones(8))


def test_rotation_ste_bitpack_exact_and_non_vanishing():
    torch.manual_seed(9)
    # 1. Exact forward match & sign-bit-63 packing & zero-input safety
    z0 = torch.randn(3, 64) * 3.0
    z0[0, 63] = 2.0
    z0[1, 63] = -2.0
    z0[2].zero_()
    c_ste, b_ste, zs_ste = fused_scaled_ste_bitpack(z0, scale=1.0)
    c_rot, b_rot, zs_rot = rotation_ste_bitpack(z0, scale=1.0)
    assert torch.equal(c_rot, c_ste) and torch.equal(b_rot, b_ste) and torch.equal(zs_rot, zs_ste)
    assert ((b_rot == 0.0) | (b_rot == 1.0)).all()

    # 2. At |z| = 10, sigmoid-STE vanishes (~4.5e-5) while SO(N) rotation trick preserves O(1/||z||) gradient!
    z_big = torch.full((4, 64), 10.0) * torch.sign(torch.randn(4, 64).clamp(min=0.01) - 0.5)
    z_big = z_big.where(z_big != 0, torch.full_like(z_big, 10.0))
    gb = torch.randn_like(z_big)

    z_s = z_big.clone().requires_grad_(True)
    (_, b_s, _) = fused_scaled_ste_bitpack(z_s, scale=1.0, tau=1.0)
    (b_s * gb).sum().backward()

    z_r = z_big.clone().requires_grad_(True)
    (_, b_r, _) = rotation_ste_bitpack(z_r, scale=1.0)
    (b_r * gb).sum().backward()

    assert torch.isfinite(z_r.grad).all()
    assert z_r.grad.norm() > 100.0 * z_s.grad.norm()

    # 3. Exact zero input produces finite gradient (no antipodal/zero-norm NaN)
    zz = torch.zeros(2, 64, requires_grad=True)
    (_, bz, _) = rotation_ste_bitpack(zz)
    bz.sum().backward()
    assert torch.isfinite(zz.grad).all()

    # 4. Zero-parameter-overhead drop-in inside UnifiedBitWalkCell
    c_base = UnifiedBitWalkCell(64, 32, 4, 2, 2, 128, mode="hybrid", quant_mode="ste")
    c_rotn = UnifiedBitWalkCell(64, 32, 4, 2, 2, 128, mode="hybrid", quant_mode="rotation")
    assert sum(p.numel() for p in c_base.parameters()) == sum(p.numel() for p in c_rotn.parameters())
    with torch.no_grad():
        c_rotn.g_out.fill_(0.5)
    h = torch.randn(2, 5, 64)
    c_rotn(h, h).H.sum().backward()
    assert c_rotn.W_q.weight.grad is not None and c_rotn.W_q.weight.grad.abs().sum() > 0


def _ref_rotation_bitpack(z: torch.Tensor, scale: float = 1.0, eps: float = 1e-6):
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
    q_rot = (
        zs - 2.0 * (zs * r).sum(dim=-1, keepdim=True) * r + 2.0 * (zs * z_hat).sum(dim=-1, keepdim=True) * q_hat
    ) * (q_norm / z_norm).detach()
    bits = 0.5 * (q + (q_rot - q_rot.detach()) + 1.0)
    return codes, bits, zs


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_bits", [1, 6, 64])
def test_fused_rotation_bitpack_cuda_parity_and_graph(dtype, n_bits):
    torch.manual_seed(13)
    z0 = torch.randn(4, 3, n_bits, device="cuda", dtype=dtype) * 2.5
    if n_bits == 64:
        z0[0, 0, 63] = 3.0
        z0[0, 1, 63] = -3.0
    z0[3, 0].zero_()
    gb = torch.randn(4, 3, n_bits, device="cuda")
    gz = torch.randn(4, 3, n_bits, device="cuda")

    zr = z0.clone().requires_grad_(True)
    cr, br, zsr = _ref_rotation_bitpack(zr, scale=3.0)
    ((br * gb).sum() + (zsr * gz).sum()).backward()

    zg = z0.clone().requires_grad_(True)
    cg, bg, zsg = rotation_ste_bitpack(zg, scale=3.0)
    ((bg * gb).sum() + (zsg * gz).sum()).backward()

    assert torch.equal(cg, cr) and torch.equal(bg, br) and torch.allclose(zsg, zsr, atol=1e-6)
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    assert zg.grad.dtype == dtype and torch.isfinite(zg.grad).all()
    assert torch.allclose(zg.grad, zr.grad, atol=atol, rtol=atol)

    if dtype == torch.float32 and n_bits == 64:
        zc = z0.clone().requires_grad_(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                zc.grad = None
                _, bc, zsc = rotation_ste_bitpack(zc, scale=3.0)
                ((bc * gb).sum() + (zsc * gz).sum()).backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            zc.grad = None
            _, bc, zsc = rotation_ste_bitpack(zc, scale=3.0)
            ((bc * gb).sum() + (zsc * gz).sum()).backward()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.allclose(zc.grad, zr.grad, atol=1e-5, rtol=1e-5)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vocab", [128, 1000, 151936])
def test_fused_online_ce_vec_cuda_parity_and_graph(dtype, vocab):
    torch.manual_seed(14)
    n = 16 if vocab < 100000 else 8
    logits0 = torch.randn(n, vocab, device="cuda", dtype=dtype)
    targets = torch.randint(0, vocab, (n,), device="cuda", dtype=torch.int64)
    targets[0] = -100
    targets[-1] = -100
    g_vec = torch.linspace(0.2, 1.5, n, device="cuda", dtype=torch.float32)

    lr = logits0.clone().requires_grad_(True)
    loss_r = F.cross_entropy(lr.float(), targets, ignore_index=-100, reduction="none")
    (loss_r * g_vec).sum().backward()

    lg = logits0.clone().requires_grad_(True)
    loss_g = fused_online_ce_vec(lg, targets)
    (loss_g * g_vec).sum().backward()

    assert loss_g.shape == (n,) and loss_g.dtype == torch.float32
    assert torch.allclose(loss_g, loss_r, atol=1e-3, rtol=1e-4)
    assert lg.grad.dtype == dtype
    atol = 1e-5 if dtype == torch.float32 else 1e-3
    assert torch.allclose(lg.grad, lr.grad, atol=atol, rtol=atol)
    assert (lg.grad[targets == -100] == 0).all()

    if dtype == torch.bfloat16 and vocab == 128:
        lc = logits0.clone().requires_grad_(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                lc.grad = None
                (fused_online_ce_vec(lc, targets) * g_vec).sum().backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            lc.grad = None
            (fused_online_ce_vec(lc, targets) * g_vec).sum().backward()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.allclose(lc.grad, lr.grad, atol=1e-3, rtol=1e-3)

    if vocab == 128:
        h = torch.randn(3, 5, 32, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.randn(128, 32, device="cuda", dtype=dtype, requires_grad=True)
        y = torch.randint(0, 128, (3, 5), device="cuda")
        y[0, :2] = -100
        y[2, 3:] = -100
        got_s = chunked_ce_per_seq(h, w, y, chunk_toks=4)
        ref_s = torch.stack([F.cross_entropy(F.linear(h[b], w).float(), y[b], ignore_index=-100) for b in range(3)])
        assert torch.allclose(got_s, ref_s, atol=1e-3, rtol=1e-3)
