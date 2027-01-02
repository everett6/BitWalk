"""Unit tests verifying the formal theorems & engineering guarantees of ``bitwalk.unified_cell`` on CPU."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from bitwalk.codec import HALT, after_halt
from bitwalk.unified_cell import (
    UnifiedBitWalkCell,
    UnifiedQwenDesignD,
    chunked_ce,
    stage_b_losses,
    stage_d_halt_loss,
    workspace_metrics,
)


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


@pytest.mark.parametrize("mode", ["hybrid", "continuous", "discrete"])
@pytest.mark.parametrize("chunk_size", [1, 4])
def test_theorem1_shapes_and_finite_outputs(mode, chunk_size):
    torch.manual_seed(0)
    cell = UnifiedBitWalkCell(d_llm=64, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode=mode, chunk_size=chunk_size).eval()
    h = torch.randn(3, 10, 64)
    out = cell(h, h)
    assert out.H.shape == (3, 10, 64) and torch.isfinite(out.H).all()
    assert out.B_codes.dtype == torch.int64 and torch.isfinite(out.C).all()
    assert out.p_halt.shape == (3,) and ((out.p_halt > 0) & (out.p_halt < 1)).all()
    n_ws = 10 if chunk_size == 1 else 3
    assert out.C.shape == (3, n_ws, cell.m_c, 32)
    assert out.B_codes.shape == (3, n_ws, cell.m_b)


def test_theorem2_discrete_validity_halt_retraction():
    torch.manual_seed(1)
    cell = UnifiedBitWalkCell(d_llm=64, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", halt_codec=True).eval()
    h = torch.randn(4, 5, 64)
    out = cell(h, h)
    sym = cell.codec.unpack_int64(out.B_codes)
    # Every symbol strictly after the first HALT must equal HALT.
    assert (sym[after_halt(sym)] == HALT).all()


@pytest.mark.parametrize("mode", ["hybrid", "continuous"])
@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("K", [1, 2, 4])
def test_theorem3_exact_prefix_causality(mode, chunk_size, K):
    """Altering tokens strictly after index ``cut`` must leave H, C, B at indices <= cut identical."""
    torch.manual_seed(2)
    lm = _tiny_qwen()
    model = UnifiedQwenDesignD(lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode=mode, chunk_size=chunk_size).eval()
    with torch.no_grad():
        model.cell.g_out.fill_(0.8)  # activate W -> T so workspace leakage would immediately show up!
    x = torch.randint(0, 128, (2, 12))
    x_alt = x.clone()
    cut = 6
    x_alt[:, cut + 1 :] = (x_alt[:, cut + 1 :] + 17) % 128
    with torch.no_grad():
        o1 = model(input_ids=x, K=K)
        o2 = model(input_ids=x_alt, K=K)
    diff = (o1.hidden[:, : cut + 1] - o2.hidden[:, : cut + 1]).abs().max().item()
    assert diff < 1e-5, f"Causal leakage detected: mode={mode}, chunk={chunk_size}, K={K}, diff={diff}"
    for b1, b2 in zip(o1.codes_by_k, o2.codes_by_k):
        if chunk_size == 1:
            assert torch.equal(b1[:, : cut + 1], b2[:, : cut + 1])
        else:
            # Chunk index covering position ``cut`` sees only chunks strictly < c_cut.
            c_cut = cut // chunk_size
            assert torch.equal(b1[:, : c_cut + 1], b2[:, : c_cut + 1])


def test_exact_identity_at_zero_gate_init():
    torch.manual_seed(3)
    lm = _tiny_qwen()
    x = torch.randint(0, 128, (2, 9))
    with torch.no_grad():
        ref = lm.model(input_ids=x).last_hidden_state
    model = UnifiedQwenDesignD(lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid").eval()
    assert model.cell.g_out.item() == 0.0
    with torch.no_grad():
        got = model(input_ids=x, K=1).hidden
    assert torch.allclose(ref, got, atol=1e-5), (ref - got).abs().max()


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_kv_cache_matches_eager_prefill_for_k1_and_k2(chunk_size):
    """Autoregressive 1-token cached decode must match full parallel forward for K=1 and K=2 (unshared mid KV)."""
    torch.manual_seed(4)
    lm = _tiny_qwen()
    model = UnifiedQwenDesignD(lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", chunk_size=chunk_size).eval()
    with torch.no_grad():
        model.cell.g_out.fill_(0.5)
    x = torch.randint(0, 128, (2, 10))
    for K in (1, 2):
        with torch.no_grad():
            full = model(input_ids=x, K=K).hidden
            pref = model(input_ids=x[:, :5], K=K, use_cache=True)
            pieces = [pref.hidden]
            cache = pref.cache
            for t in range(5, 10):
                step = model(input_ids=x[:, t : t + 1], K=K, cache=cache, use_cache=True)
                pieces.append(step.hidden)
                cache = step.cache
            cat = torch.cat(pieces, dim=1)
        diff = (full - cat).abs().max().item()
        assert diff < 1e-4, f"KV cache mismatch at chunk={chunk_size}, K={K}: max diff {diff}"


def test_gradients_flow_to_all_streams_and_ste():
    torch.manual_seed(5)
    lm = _tiny_qwen()
    model = UnifiedQwenDesignD(lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid").train()
    with torch.no_grad():
        model.cell.g_out.fill_(0.3)
    x = torch.randint(0, 128, (2, 6))
    out = model(input_ids=x, K=2, use_checkpoint=True)
    loss = chunked_ce(out.hidden[:, :-1], lm.lm_head.weight, x[:, 1:], chunk_toks=4)
    loss.backward()
    for name, param in [
        ("g_out", model.cell.g_out),
        ("W_M", model.cell.W_M.weight),
        ("W_M0", model.cell.W_M0.weight),
        ("W_q", model.cell.W_q.weight),
        ("W_gu", model.cell.W_gu.weight),
        ("W_gs", model.cell.W_gs.weight),
        ("mid_layer", lm.model.layers[2].mlp.down_proj.weight),
    ]:
        assert param.grad is not None and param.grad.abs().sum() > 0, f"Zero grad at {name}"


def test_stage_b_losses_scale_invariant_and_chunked_ce_exact():
    torch.manual_seed(6)
    z = torch.randn(16, 4, 64) * 2.5
    l1 = stage_b_losses(z, z)
    l2 = stage_b_losses(0.1 * z, z)
    assert torch.allclose(l1["align"], l2["align"], atol=1e-5)
    assert l1["margin"] < l2["margin"]  # 0.25 violates tau_min=1.5!

    same = z[:, :1, :1].expand_as(z)
    assert stage_b_losses(z)["decorr"] < stage_b_losses(same)["decorr"]

    # Chunked CE exactness
    h = torch.randn(3, 7, 64, requires_grad=True)
    w = torch.randn(128, 64, requires_grad=True)
    y = torch.randint(0, 128, (3, 7))
    y[0, 0] = -100
    ref = F.cross_entropy(F.linear(h, w).float().view(-1, 128), y.view(-1), ignore_index=-100)
    got = chunked_ce(h, w, y, chunk_toks=5)
    assert torch.allclose(ref, got, atol=1e-5)


def test_stage_d_halt_loss_and_interventions_and_metrics():
    torch.manual_seed(7)
    losses_k = torch.tensor([[2.0, 1.0, 0.5, 0.4], [1.5, 1.2, 0.8, 0.3]])
    hp = torch.tensor([[0.9, 0.5, 0.5, 0.2], [0.1, 0.3, 0.7, 0.9]])
    lh = stage_d_halt_loss(losses_k, hp, K_min=2)
    assert torch.isfinite(lh) and lh > 0

    lm = _tiny_qwen()
    model = UnifiedQwenDesignD(lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid").eval()
    with torch.no_grad():
        model.cell.g_out.fill_(0.8)
    x = torch.randint(0, 128, (2, 6))
    with torch.no_grad():
        base = model(input_ids=x, K=2).hidden
        no_w2t = model(input_ids=x, K=2, interventions={"disable_w2t": True}).hidden
        sw_d = model(input_ids=x, K=2, interventions={"swap_disc": True}).hidden
        sw_c = model(input_ids=x, K=2, interventions={"swap_cont": True}).hidden
        out_k2 = model(input_ids=x, K=2)
    assert (base - no_w2t).abs().max() > 1e-4
    assert (base - sw_d).abs().max() > 1e-4
    assert (base - sw_c).abs().max() > 1e-4
    m = workspace_metrics(out_k2.codes_by_k[-1], out_k2.z_by_k[-1])
    assert {"z_abs", "z_min_margin", "erank", "dead_bits", "unique_frac"} <= set(m)


def test_parameter_parity_across_arms_c_and_d():
    p_d = sum(p.numel() for p in UnifiedBitWalkCell(896, 256, 8, 4, 4, 256, mode="hybrid").parameters())
    p_c = sum(p.numel() for p in UnifiedBitWalkCell(896, 256, 8, 4, 4, 256, mode="continuous").parameters())
    assert abs(p_c - p_d) / p_d < 0.01, f"Arm C ({p_c}) vs Arm D ({p_d}) exceeds 1% tolerance"


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("K", [1, 2])
def test_attention_mask_applied_to_workspace_memory(chunk_size, K):
    """Padded tokens (left- or right-padded) must not affect valid workspace memory or hidden states."""
    torch.manual_seed(10)
    lm = _tiny_qwen()
    model = UnifiedQwenDesignD(
        lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", chunk_size=chunk_size
    ).eval()
    with torch.no_grad():
        model.cell.g_out.fill_(0.8)

    # Left-padding: altering pad tokens at [0, :2] must leave valid positions [0, 2:] identical.
    x = torch.randint(0, 128, (2, 12))
    mask_l = torch.ones_like(x)
    mask_l[0, :2] = 0
    x_alt = x.clone()
    x_alt[0, :2] = (x_alt[0, :2] + 37) % 128
    pos_l = torch.stack([torch.tensor([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), torch.arange(12)])
    with torch.no_grad():
        o1 = model(input_ids=x, attention_mask=mask_l, position_ids=pos_l, K=K, use_cache=True)
        o2 = model(input_ids=x_alt, attention_mask=mask_l, position_ids=pos_l, K=K, use_cache=True)
    diff_l = (o1.hidden[0, 2:] - o2.hidden[0, 2:]).abs().max().item()
    assert diff_l < 1e-5, f"Left-pad leaked into workspace/hidden: chunk={chunk_size}, K={K}, diff={diff_l}"
    for m_hist in o1.cache.M_hist:
        assert (m_hist[0, :2] == 0).all(), "Left-padded workspace memory entries must be zeroed"

    # For chunk_size=1, left-padded sequence must match unpadded sequence exactly.
    if chunk_size == 1:
        with torch.no_grad():
            o_unpad = model(input_ids=x[0:1, 2:], K=K).hidden
        diff_u = (o1.hidden[0:1, 2:] - o_unpad).abs().max().item()
        assert diff_u < 1e-5, f"Left-padded differs from unpadded: K={K}, diff={diff_u}"

    # Right-padding: padded workspace memory rows must be zeroed and valid positions untouched.
    mask_r = torch.ones_like(x)
    mask_r[0, -2:] = 0
    x_ralt = x.clone()
    x_ralt[0, -2:] = (x_ralt[0, -2:] + 53) % 128
    with torch.no_grad():
        r1 = model(input_ids=x, attention_mask=mask_r, K=K, use_cache=True)
        r2 = model(input_ids=x_ralt, attention_mask=mask_r, K=K, use_cache=True)
    assert (r1.hidden[0, :-2] - r2.hidden[0, :-2]).abs().max().item() < 1e-5
    for m_hist in r1.cache.M_hist:
        assert (m_hist[0, -2:] == 0).all(), "Right-padded workspace memory entries must be zeroed"


@pytest.mark.parametrize("force_continuous", [False, True])
def test_disable_disc_cuts_input_to_continuous_block(force_continuous):
    """Under disable_disc, neither B_prev nor u_disc (E_reg / W_r / memory readout) may affect C or H."""
    torch.manual_seed(11)
    cell = UnifiedBitWalkCell(d_llm=64, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid").eval()
    with torch.no_grad():
        cell.g_out.fill_(0.8)
    h = torch.randn(2, 6, 64)
    c_prev = torch.randn(2, 6, 2, 32)
    b_prev = torch.randint(-(2**60), 2**60, (2, 6, 2), dtype=torch.int64)
    iv = {"disable_disc": True}

    with torch.no_grad():
        o1 = cell(h, h, c_prev, b_prev, interventions=iv, force_continuous=force_continuous)
        # Perturb every discrete-stream input path (B_prev, E_reg, W_r, o_d_mem).
        b_alt = torch.randint(-(2**60), 2**60, b_prev.shape, dtype=torch.int64)
        cell.E_reg.add_(1.5)
        cell.W_r.weight.add_(0.5)
        cell.o_d_mem.weight.add_(0.5)
        o2 = cell(h, h, c_prev, b_alt, interventions=iv, force_continuous=force_continuous)

    assert torch.allclose(o1.C, o2.C, atol=1e-6), f"disable_disc leaked into C: max diff {(o1.C - o2.C).abs().max().item()}"
    assert torch.allclose(o1.H, o2.H, atol=1e-6), f"disable_disc leaked into H: max diff {(o1.H - o2.H).abs().max().item()}"


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("K", [1, 2])
@pytest.mark.parametrize("use_left_pad", [False, True])
def test_cached_multitoken_matches_eager_prefill(chunk_size, K, use_left_pad):
    """Cached multi-token chunks (n > 1) must match full eager forward with and without padding."""
    torch.manual_seed(12)
    lm = _tiny_qwen()
    model = UnifiedQwenDesignD(
        lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", chunk_size=chunk_size
    ).eval()
    with torch.no_grad():
        model.cell.g_out.fill_(0.5)
    x = torch.randint(0, 128, (2, 12))
    mask = None
    pos = None
    if use_left_pad:
        mask = torch.ones_like(x)
        mask[0, :2] = 0
        pos = torch.stack([torch.tensor([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), torch.arange(12)])

    with torch.no_grad():
        full = model(input_ids=x, attention_mask=mask, position_ids=pos, K=K).hidden
        p1 = model(
            input_ids=x[:, :5],
            attention_mask=None if mask is None else mask[:, :5],
            position_ids=None if pos is None else pos[:, :5],
            K=K, use_cache=True,
        )
        p2 = model(
            input_ids=x[:, 5:9],
            attention_mask=None if mask is None else mask[:, :9],
            position_ids=None if pos is None else pos[:, 5:9],
            K=K, cache=p1.cache, use_cache=True,
        )
        p3 = model(
            input_ids=x[:, 9:],
            attention_mask=mask,
            position_ids=None if pos is None else pos[:, 9:],
            K=K, cache=p2.cache, use_cache=True,
        )
        cat = torch.cat([p1.hidden, p2.hidden, p3.hidden], dim=1)
    if use_left_pad:
        diff = (full[0, 2:] - cat[0, 2:]).abs().max().item()
        diff2 = (full[1] - cat[1]).abs().max().item()
        diff = max(diff, diff2)
    else:
        diff = (full - cat).abs().max().item()
    assert diff < 1e-4, f"Multi-token cache mismatch (chunk={chunk_size}, K={K}, pad={use_left_pad}): diff={diff}"


@pytest.mark.parametrize("mode", ["hybrid", "continuous"])
@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("K", [1, 2])
def test_incremental_kv_mem_cache_parity(mode, chunk_size, K):
    """Incremental KV_mem_hist must match eager forward across chunk-0 -> chunk-1 -> token-by-token decode."""
    torch.manual_seed(21)
    lm = _tiny_qwen()
    model = UnifiedQwenDesignD(
        lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode=mode, chunk_size=chunk_size
    ).eval()
    with torch.no_grad():
        model.cell.g_out.fill_(0.6)
    x = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        full = model(input_ids=x, K=K).hidden
        # Start inside chunk 0 (n=2 < 4) then cross chunk boundary (n=3) then 1-token decode!
        p0 = model(input_ids=x[:, :2], K=K, use_cache=True)
        p1 = model(input_ids=x[:, 2:5], K=K, cache=p0.cache, use_cache=True)
        pieces = [p0.hidden, p1.hidden]
        cache = p1.cache
        for t in range(5, 10):
            st = model(input_ids=x[:, t : t + 1], K=K, cache=cache, use_cache=True)
            pieces.append(st.hidden)
            cache = st.cache
        cat = torch.cat(pieces, dim=1)
    assert len(cache.KV_mem_hist) == K
    for kv_tuple in cache.KV_mem_hist:
        assert kv_tuple is not None
        for entry in kv_tuple:
            if entry is not None:
                assert entry.shape[1] == 10
    diff = (full - cat).abs().max().item()
    assert diff < 1e-4, f"Incremental KV_mem_hist mismatch (mode={mode}, chunk={chunk_size}, K={K}): diff={diff}"


def test_step_emb_zero_init_identity_and_grad():
    """Zero-init step_emb preserves exact output at init and receives distinct grads per loop under checkpointing."""
    torch.manual_seed(22)
    lm = _tiny_qwen()
    x = torch.randint(0, 128, (2, 6))
    m_off = UnifiedQwenDesignD(lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", use_step_emb=False)
    torch.manual_seed(22)
    m_on = UnifiedQwenDesignD(lm, prelude=2, mid_end=4, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", use_step_emb=True)
    m_on.cell.load_state_dict(m_off.cell.state_dict(), strict=False)
    with torch.no_grad():
        m_off.cell.g_out.fill_(0.5)
        m_on.cell.g_out.fill_(0.5)
        o_off = m_off.eval()(input_ids=x, K=3).hidden
        o_on = m_on.eval()(input_ids=x, K=3).hidden
    assert torch.allclose(o_off, o_on, atol=1e-6)
    assert sum(p.numel() for p in m_off.cell.parameters()) < sum(p.numel() for p in m_on.cell.parameters())

    m_on.train()
    out = m_on(input_ids=x, K=3, use_checkpoint=True)
    out.hidden.sum().backward()
    g = m_on.cell.step_emb.weight.grad
    assert g is not None
    assert g[0].abs().sum() > 0 and g[1].abs().sum() > 0 and g[2].abs().sum() > 0
    assert not torch.allclose(g[0], g[2])
    assert g[3:].abs().sum() == 0


def test_workspace_metrics_margin_band_frac():
    z = torch.tensor([[[[0.5, 2.0, 3.5, 5.0]]]])
    codes = torch.zeros(1, 1, 1, dtype=torch.int64)
    m = workspace_metrics(codes, z)
    assert abs(m["margin_band_frac"] - 0.5) < 1e-6


@pytest.mark.parametrize(
    "pos_start,n,use_mask",
    [
        (0, 16, False),  # aligned chunks
        (0, 16, True),   # aligned chunks + padding mask
        (4, 8, False),   # offset aligned chunks
        (2, 9, True),    # unaligned spanning 3 chunks + mask
        (7, 1, False),   # single-token decode
    ],
)
def test_hoisted_kv_out_exact_fwd_bwd_parity(pos_start, n, use_mask):
    """Hoisted chunk-level kv_out & chunk-grouped SDPA must match naive token-expanded U_tok fwd+bwd identically."""
    torch.manual_seed(31)
    cell = UnifiedBitWalkCell(d_llm=64, d_w=32, heads=4, m_b=2, m_c=2, d_code=128, mode="hybrid", chunk_size=4)
    with torch.no_grad():
        cell.g_out.fill_(0.7)
    bsz, l_past = 2, pos_start
    h_in = torch.randn(bsz, n, 64)
    m_past = torch.randn(bsz, l_past, 32) if l_past > 0 else None
    m_mask = None
    if use_mask:
        m_mask = torch.ones(bsz, l_past + n, dtype=torch.bool)
        m_mask[0, : l_past + 2] = False
        m_mask[1, : l_past + 5] = False

    # Capture kv_out input shape and run hoisted path.
    kv_shapes = []
    hk = cell.kv_out.register_forward_pre_hook(lambda _m, a: kv_shapes.append(tuple(a[0].shape)))
    h1 = h_in.clone().requires_grad_(True)
    out1 = cell(h1, h1, M_past=m_past, pos_start=pos_start, m_mask=m_mask)
    loss1 = out1.H.square().mean() + out1.p_halt.mean()
    loss1.backward()
    hk.remove()

    n_ws = (pos_start + n - 1) // 4 - pos_start // 4 + 1
    assert kv_shapes == [(bsz, n_ws, 4, 32)], f"Expected hoisted kv_out shape {(bsz, n_ws, 4, 32)}, got {kv_shapes}"
    g_h1 = h1.grad.clone()
    g_kv1 = cell.kv_out.weight.grad.clone()
    g_q1 = cell.q_out.weight.grad.clone()
    g_halt1 = cell.halt_head.weight.grad.clone()

    # Compare against exact naive token-expanded U_tok reference using captured (H_tilde, U) of the same forward pass.
    cell.zero_grad(set_to_none=True)
    u_cap, ht_cap = [], []
    hk_u = cell.norm_ws_out.register_forward_pre_hook(lambda _m, a: u_cap.append(a[0].detach().clone()))
    hk_ht = cell.norm_out.register_forward_pre_hook(lambda _m, a: ht_cap.append(a[0].detach().clone()))
    with torch.no_grad():
        cell(h_in, h_in, M_past=m_past, pos_start=pos_start, m_mask=m_mask)
    hk_u.remove()
    hk_ht.remove()
    tok_c = torch.arange(pos_start, pos_start + n) // 4 - (pos_start // 4)
    ht = ht_cap[0].requires_grad_(True)
    u_r = u_cap[0].requires_grad_(True)
    ut = u_r[:, tok_c]
    qo = cell.q_out(cell.norm_out(ht)).view(bsz * n, 1, cell.exch_heads, cell.dh_llm).transpose(1, 2)
    ko, vo = cell.kv_out(cell.norm_ws_out(ut)).chunk(2, dim=-1)
    dl = F.scaled_dot_product_attention(
        qo,
        ko.view(bsz * n, 4, cell.exch_heads, cell.dh_llm).transpose(1, 2),
        vo.view(bsz * n, 4, cell.exch_heads, cell.dh_llm).transpose(1, 2),
    ).transpose(1, 2).reshape(bsz, n, 64)
    h_exact = ht + torch.tanh(cell.g_out) * cell.o_out(dl)
    if m_mask is not None:
        w = m_mask[:, -n:].float()
        denom = w.sum(dim=1, keepdim=True).clamp(min=1.0)
        um = (ut.mean(dim=2) * w[:, :, None]).sum(dim=1) / denom
        hm = (ht * w[:, :, None]).sum(dim=1) / denom
    else:
        um, hm = ut.mean(dim=(1, 2)), ht.mean(dim=1)
    p_exact = torch.sigmoid(cell.halt_head(torch.cat([um, hm], dim=-1)).squeeze(-1))
    assert torch.allclose(out1.H, h_exact, atol=1e-5), (out1.H - h_exact).abs().max()
    assert torch.allclose(out1.p_halt, p_exact, atol=1e-6), (out1.p_halt - p_exact).abs().max()
    (h_exact.square().mean() + p_exact.mean()).backward()
    assert torch.allclose(g_kv1, cell.kv_out.weight.grad, atol=1e-5), (g_kv1 - cell.kv_out.weight.grad).abs().max()
    assert torch.allclose(g_q1, cell.q_out.weight.grad, atol=1e-5), (g_q1 - cell.q_out.weight.grad).abs().max()
    assert torch.allclose(g_halt1, cell.halt_head.weight.grad, atol=1e-5), (g_halt1 - cell.halt_head.weight.grad).abs().max()
    assert torch.isfinite(g_h1).all()
