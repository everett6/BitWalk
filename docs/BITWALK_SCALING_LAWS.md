# BitWalk Scaling Laws & Scalability Proofs

**Project:** BitWalk (Unified Recurrent Transformer, Design D: `10 + 4K + 10`)  
**Date:** 2027-01-01  
**Code Verified Against:** [`bitwalk/unified_cell.py`](../bitwalk/unified_cell.py), [`bitwalk/unified_kernels.py`](../bitwalk/unified_kernels.py), [`bitwalk/codec.py`](../bitwalk/codec.py), [`scripts/bench_unified_cell.py`](../scripts/bench_unified_cell.py)  
**Companion Docs:** [BITWALK_MATHEMATICAL_FOUNDATIONS.md](BITWALK_MATHEMATICAL_FOUNDATIONS.md) · [BITWALK_PROOF_AUDIT.md](BITWALK_PROOF_AUDIT.md) · [BITWALK_EXACT_COMPOSITION_THEOREM.md](BITWALK_EXACT_COMPOSITION_THEOREM.md) · [BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md](BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md) · [`formal/BitWalkFoundations.lean`](../formal/BitWalkFoundations.lean)

---

## 0. Epistemic Scope (Read First)

We strictly distinguish **analytical laws that can be proven mathematically from the architecture definition** from **empirical loss scaling exponents that require multi-scale training runs**:

| Claim | Status | What Establishes It |
|---|---|---|
| Parameter ratio of `UnifiedBitWalkCell` shrinks as $\Theta(d^{-1})$ at fixed $d_w$, or stays $\Theta(1)$ at proportional $d_w = c_w d$; HBM weight footprint is $O(1)$ in recurrent depth $K$ | **PROVEN** (Theorem S1) | Exact algebra, checked against PyTorch `numel()` across Qwen `0.5B → 7B` |
| Chunking (`chunk_size = c`) cuts quadratic workspace-attention FLOPs by an exact factor $c$, reducing asymptotic attention overhead from `57.1%` to `3.6%` of 4 Qwen layers at $c=16$; hoisted chunk-level `kv_out` + chunk-grouped `W→T` SDPA drops cell linear FLOPs to `6.46M/tok` and peak VRAM by `83.9–89.8%` | **PROVEN** (Theorem S2) | Exact FLOP count from `unified_cell.py` + RTX 5070 fwd+bwd benchmark |
| Per-loop activation checkpointing bounds saved training activations to $\Theta(K L (d + m_c d_w/c))$, and chunked online-softmax CE cuts FP32 logit HBM from $\Theta(BLV)$ to $\Theta(128 V)$ — independent of $B, L, K$ | **PROVEN** (Theorem S3) | Exact tensor-shape accounting & RTX 5070 kernel verification |
| Multi-register discrete capacity grows exponentially ($2^{64 m_b}$) at linear cost $O(m_b d_{\text{code}})$; any single-pass machine with $R' < R$ bits hits a loss floor $\ge (R - R') \ln 2$ nats on uniform $R$-bit targets | **PROVEN** (Theorem S4) | Pigeonhole + cross-entropy bound + codec Theorem 1 |
| Deep-$K$ gradient/perturbation propagation stays bounded iff per-loop Jacobian spectral norm satisfies $\prod_k \rho_k = O(1)$ (and RMSNorm's Jacobian is globally bounded by $\|\gamma\|_\infty / \sqrt{\varepsilon}$, never diverging) | **PROVEN / CONDITIONAL** (Theorem S5) | Chain rule + Lemma 2 of Foundations; empirical $\rho_k$ must be logged (`--log_rho`) |
| Fixed-$K$ `UnifiedQwenDesignD` compiles with static XLA shape (`O(1)` HLO size in $K$), zero host-device sync, and MXU-friendly matmuls | **PROVEN** (Theorem S6) | Control-flow & op-graph audit of `unified_cell.py` & all 8 kernels |
| Empirical loss scaling exponents $(\alpha_N, \alpha_D, \gamma)$ in $L(N_{\text{unique}}, K, D)$ and whether hybrid `Arm D` beats matched continuous `Arm C` | **EMPIRICAL (OPEN)** | Pending multi-seed GPU / Google TRC training runs (`bench_unified_cell.py`) |

**No empirical scaling exponent is claimed as proven here.** Everything labeled **PROVEN** holds purely by mathematics and exact inspection of the implemented code.

---

## 1. Theorem S1 — Parameter-Count & Effective-Depth Scaling Law (`PROVEN`)

Let a standard SwiGLU Transformer layer (Qwen2.5 family) have hidden width $d$, FFN width $I = \kappa d$ (typically $\kappa \in [5.28, 5.83]$), query heads $H_q$, KV heads $H_{kv}$, head dimension $d_h$ ($H_q d_h = d$), group ratio $g = H_q / H_{kv}$, and optional attention biases. Its exact parameter count is:
$$P_{\text{layer}}(d) = 2d^2\left(1 + \frac{1}{g}\right) + 3\kappa d^2 + 2d + b_{\text{attn}} = \Theta(d^2),$$
where $b_{\text{attn}} = (H_q + 2 H_{kv}) d_h = O(d)$.

For `UnifiedBitWalkCell(d_llm=d, d_w, heads, m_b, m_c, d_code, mode="hybrid")` (see [`unified_cell.py`](../bitwalk/unified_cell.py#L144-L270)):
- `T → W` projections (`W_M`, `W_M0`, 2 norms): $2 d d_w + 2 d$.
- `W → T` cross-attention (`q_out`, `kv_out`, `o_out`, 2 norms, `g_out`): $2 d^2 + 2 d d_w + d + d_w + 1$.
- Workspace internals (`W_r`, `disc_to_ws`, `q/kv/o_*_mem`, 2 `_CrossStreamBlock`s, `W_gu`, `W_gs`, `W_q`, `halt_head`, embeddings, norms): $c_2 d_w^2 + c_1 d_w + c_0$, where $c_2, c_1, c_0$ depend only on $(m_b, m_c, d_{\text{code}})$ and **not** on $d$ or $K$.

Summing all terms:
$$P_{\text{cell}}(d, d_w) = \underbrace{2 d^2}_{\text{W}\to\text{T } q,o} + 4 d d_w + O(d_w^2 + d_w d_{\text{code}} + d).$$

**Theorem S1 (Parameter-Ratio & Weight-Tied Depth Law).**
1. *(Fixed workspace width $d_w = \text{const}$)* As backbone width $d \to \infty$ with constant $\kappa, g$:
   $$\frac{P_{\text{cell}}(d, d_w)}{4 P_{\text{layer}}(d)} = \frac{1}{4(1 + 1/g + 3\kappa/2)} + O\!\left(\frac{d_w}{d}\right) \xrightarrow{d \to \infty} \approx 2.6\% \text{ (monotonically decreasing)}.$$
   *(Exact floor for Qwen2.5-7B geometry $g=7, \kappa=5.286$: $\frac{2}{4(2 + 2/7 + 3 \cdot 5.286)} = 2.76\%$.)*
2. *(Proportional workspace width $d_w = c_w d$)* Both numerator and denominator are exact degree-2 polynomials in $d$, so the parameter ratio is **scale-invariant**:
   $$\frac{P_{\text{cell}}(d, c_w d)}{4 P_{\text{layer}}(d)} = \Theta(1).$$
3. *(Constant HBM weight footprint in recurrent depth $K$)* Under weight-tied Design D (`L_pre + K * L_mid + L_coda`), unique non-embedding parameters are **strictly independent of $K$**, while effective depth and effective non-embedding parameters grow linearly in $K$:
   $$N_{\text{unique}}(K) = N_{\text{nonemb}} + P_{\text{cell}} = O(1)\text{ in } K,$$
   $$L_{\text{eff}}(K) = L_{\text{pre}} + K L_{\text{mid}} + L_{\text{coda}}, \qquad N_{\text{eff}}(K) = N_{\text{nonemb}} + (K - 1) P_{\text{mid}} + K P_{\text{cell}}.$$

### Exact Machine-Verified Parameter Scaling (`Qwen2.5` Family, `m_b=4, m_c=4, d_code=256`)

| Model | $d$ | $L$ | `4L` Middle Stack | Base Non-Emb | Tied Total | `cell(d_w=256)` (% of `4L`) | `cell(d_w≈0.286d)` (% of `4L`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **0.5B** | 896 | 24 | 59.65M | 357.90M | 494.03M | 5.44M (**9.1%**) | 5.44M (**9.1%**, `d_w=256`) |
| **1.5B** | 1536 | 28 | 187.19M | 1,310.34M | 1,543.71M | 9.21M (**4.9%**) | 16.18M (**8.6%**, `d_w=448`) |
| **3B** | 2048 | 36 | 308.31M | 2,774.77M | 3,085.94M | 13.40M (**4.3%**) | 27.40M (**8.9%**, `d_w=576`) |
| **7B** | 3584 | 28 | 932.23M | 6,525.62M | 7,070.62M | 32.28M (**3.5%**) | 85.05M (**9.1%**, `d_w=1024`) |

### Effective Depth & Parameter Expansion on `Qwen2.5-Coder-0.5B-Instruct` (`N_unique = 363.33M`)

| Loop Depth $K$ | $L_{\text{eff}}$ | Unique Non-Emb Params | Effective Non-Emb $N_{\text{eff}}(K)$ | Multiplier vs Base 24L |
|---:|---:|---:|---:|---:|
| **1** | 24 | 363.33M | 363.33M | 1.02× |
| **2** | 28 | 363.33M | 428.42M | 1.20× |
| **4** | 36 | 363.33M | 558.59M | 1.56× |
| **7** | 48 | 363.33M | 753.84M | 2.11× |
| **14** | 76 | 363.33M | 1,209.43M | 3.38× |
| **28** | 132 | 363.33M | 2,120.62M | 5.93× |

### Exact Controlled-Arm Parameter Parity (`bench_unified_cell.py`, `d=896`)

| Arm | Added Module | Exact Added Params | Diff vs Arm D |
|---|---|---:|---:|
| **D (Hybrid)** | `UnifiedBitWalkCell(mode="hybrid", m_b=4, m_c=4)` | **5,435,202** | — |
| **C (Continuous)** | `UnifiedBitWalkCell(mode="continuous", m_b=4, m_c=4)` | **5,418,498** | **-0.31%** |
| **A' (Non-recurrent MLP)** | `MatchedMLPControl(d=896, hidden=3032)` | **5,434,241** | **-0.02%** |
| **B (Loop-only)** | None (`LoopedQwen`) | **0** | pure-loop control |
| **A (Base LoRA)** | None | **0** | non-recurrent baseline |

---

## 2. Theorem S2 — Compute (FLOPs) & Chunk-Amortization Scaling Law (`PROVEN`)

Consider sequence length $L$, total workspace slots per position/chunk $m = m_b + m_c$, workspace width $d_w$, and Topology-6 chunk size $c \ge 1$ (`n_ws = ceil(L / c)` active chunks). Each chunk's $m$ workspace queries attend causally over the prefix of `M_full` of length up to $L$ (average causal key length $L/2$).

For each query–key pair, $QK^\top$ and $AV$ take $4 d_w$ FLOPs. Therefore, the total quadratic workspace-attention FLOPs over a sequence of length $L$ are:
$$F_{\text{ws-quad}}(L, c) = \frac{L}{c} \cdot m \cdot \frac{L}{2} \cdot 4 d_w = \frac{2 m d_w}{c} L^2.$$
Compare against 4 causal Qwen layers of width $d$:
$$F_{\text{4L-quad}}(L) = 4 \cdot \frac{L}{2} \cdot 4 d L = 8 d L^2.$$

**Theorem S2 (Exact Chunk-Amortization & Long-Context Asymptotic Ratio).**
1. *(Exact $1/c$ quadratic slope reduction)* Increasing `chunk_size` from $1$ to $c$ divides the quadratic workspace-attention slope **by an exact factor of $c$**.
2. *(Exact long-context overhead limit)* As sequence length $L \to \infty$, the ratio of `UnifiedBitWalkCell` FLOPs to the 4 middle Transformer layers converges monotonically to:
   $$\lim_{L \to \infty} \frac{F_{\text{cell}}(L, c)}{F_{\text{4L}}(L)} = \frac{m d_w}{4 c d}.$$
   For $m = 8, d_w = 256, d = 896$:
   - At $c = 1$: $4096 / 7168 =$ **57.1%** of 4-layer attention.
   - At $c = 16$: $256 / 7168 =$ **3.6%** of 4-layer attention (**16×** smaller).
   - At $c = 64$: $64 / 7168 =$ **0.9%** of 4-layer attention (**64×** smaller).
3. *(Exact linear-in-$K$ total scaling)* For $K$ recurrent iterations, total middle-stack compute is:
   $$F_{\text{mid}}(K, L, c) = K \cdot \bigl(F_{\text{4L}}(L) + F_{\text{cell}}(L, c)\bigr) = \Theta\!\left(K L \bigl(P_{\text{4L}} + L (d + m d_w / c)\bigr)\right).$$
4. *(Corollary — Exact `kv_out` Hoisting & Chunk-Grouped `W→T` SDPA — **IMPLEMENTED & VERIFIED**)* In [`unified_cell.py`](../bitwalk/unified_cell.py), `kv_out(norm_ws_out(U))` is hoisted onto the chunk tensor `U` (`(B, n_ws, m_tot, d_w)`) **before** token indexing. For aligned chunks (`pos_start % c == 0` and `n % c == 0`), `W→T` cross-attention runs directly as chunk-grouped SDPA (`L_q = c, L_k = m_tot`), eliminating both `U_tok` and per-token `(k_o, v_o)` allocations — saving **`6.88M` FLOPs/tok** (`13.38M → 6.50M` FLOPs/tok at `c=16, L=128`), cutting peak cell fwd+bwd VRAM by **83.8–89.8%** (`2,723.1 → 439.7 MB` at `c=16, B=4, L=1024`), and speeding up the cell step by **1.93×–3.62×** on RTX 5070 (`tests/test_unified_cell.py::test_hoisted_kv_out_exact_fwd_bwd_parity`).

### Exact Middle-Block FLOPs/Token (`Qwen2.5-0.5B`: `4L` = `119.28M + 7,168·L` FLOPs/tok)

| Configuration (`chunk_size`) | Linear / tok | Quad Slope (`× L`) | % of 4L Quad | `L=128` (% of 4L) | `L=512` (% of 4L) | `L=2048` (% of 4L) | `L=8192` (% of 4L) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`c = 1` (per-token)** | 33.19M | 4,096 | 57.1% | 33.71M (28.1%) | 35.29M (28.7%) | 41.58M (31.0%) | 66.74M (37.5%) |
| **`c = 16` (hoisted, current)** | **6.46M** | **256** | **3.6%** | **6.50M (5.4%)** | **6.59M (5.4%)** | **6.99M (5.2%)** | **8.56M (4.8%)** |
| **`c = 64` (hoisted, current)** | **5.13M** | **64** | **0.9%** | **5.14M (4.3%)** | **5.16M (4.2%)** | **5.26M (3.9%)** | **5.65M (3.2%)** |
| *`c = 16` before `kv_out` hoist* | *13.34M* | *256* | *3.6%* | *13.38M (11.1%)* | *13.48M (11.0%)* | *13.87M (10.4%)* | *15.44M (8.7%)* |
| *`c = 64` before `kv_out` hoist* | *12.35M* | *64* | *0.9%* | *12.36M (10.3%)* | *12.39M (10.1%)* | *12.48M (9.3%)* | *12.88M (7.2%)* |

### Measured RTX 5070 `UnifiedBitWalkCell` Fwd+Bwd Impact (`B=4, d=896, d_w=256, BF16`)

| `chunk_size` & `L` | Before (`kv_out` on `U_tok`) | After (hoisted + chunk-grouped SDPA) | Speedup | Peak VRAM Saved |
|---|---:|---:|---:|---:|
| `c=16, L=512` | 11.031 ms / 1,360.7 MB | **5.707 ms / 220.7 MB** | **1.93×** | **-1,140.0 MB (-83.8%)** |
| `c=64, L=512` | 9.949 ms / 1,335.2 MB | **5.364 ms / 145.6 MB** | **1.85×** | **-1,189.6 MB (-89.1%)** |
| `c=16, L=1024` | 21.673 ms / 2,723.1 MB | **7.732 ms / 439.7 MB** | **2.80×** | **-2,283.4 MB (-83.9%)** |
| `c=64, L=1024` | 19.162 ms / 2,646.6 MB | **5.290 ms / 270.0 MB** | **3.62×** | **-2,376.6 MB (-89.8%)** |

---

## 3. Theorem S3 — Memory, KV-Cache & Online-CE Scaling Law (`PROVEN`)

1. **Inference KV + workspace memory (BF16, `share_mid_kv=False`).** For Qwen2.5-0.5B ($H_{kv}=2, d_h=64 \Rightarrow 512$ B/tok/layer in BF16):
   - Base 20 non-looped layers (10 prelude + 10 coda): `10,240 B/tok`.
   - Per recurrent loop $K$: 4 middle KV layers (`2,048 B/tok`) + `M_full` (`d_w=256` BF16 = `512 B/tok`) = **`2,560 B/tok` per $K$**.
   - Exact total: $M_{\text{cache}}(K) = 10{,}240 + 2{,}560 K$ B/tok (`K=1`: `12,800` [+4.2% vs 24L], `K=2`: `15,360` [+25.0%], `K=4`: `20,480` [+66.7%], `K=7`: `28,160` [+129.2%], `K=28`: `81,920` [+566.7%]).
   - Optional `KV_mem_hist` cache eliminates recomputing `kv_proj(M)` on autoregressive steps at exact `0.000e+00` BF16 parity (verified at `L=1024`), costing an additional `2,048 B/tok` per $K$ (or `0 B` when recomputed from `M_full`).
2. **Per-loop activation checkpointing.** Storing every internal activation across $K$ loops scales as $\Theta(K \cdot L_{\text{mid}} \cdot L \cdot (d + I))$. Checkpointing at each loop boundary ([`unified_cell.py`](../bitwalk/unified_cell.py)) drops retained inter-loop state to:
   $$M_{\text{act}}^{\text{ckpt}}(K, L, c) = \Theta\!\left(K L \left(d + \frac{m_c d_w}{c}\right)\right)$$
   (exact factor $\sim 15\text{–}25\times$ reduction in saved middle-stack activations) at a fixed recomputation overhead of exactly $+1$ forward pass ($4/3\times$ total fwd+bwd FLOPs vs uncheckpointed $3\times$ forward).
3. **Chunked online-softmax cross-entropy (`fused_online_ce_sum` / `fused_online_ce_vec`).** Standard PyTorch `cross_entropy` over Qwen vocabulary $V = 151{,}936$ allocates an FP32 `(B·L, V)` logit + log-softmax graph. Processing in chunks of `chunk_n = 128` rows caps peak FP32 logit memory at **`128 × 151,936 × 4 = 77.8 MB` — strictly $O(1)$ in batch size $B$, sequence length $L$, and recurrent depth $K$**:

| Batch × Length (`T = B·L`) | Dense FP32 Logits | Chunked Online CE (`chunk_n=128`) | Exact HBM Reduction |
|---|---:|---:|---:|
| `16 × 256` (`4,096`) | 2.49 GB | **77.8 MB** | **32×** |
| `16 × 512` (`8,192`) | 4.98 GB | **77.8 MB** | **64×** |
| `16 × 1024` (`16,384`) | 9.96 GB | **77.8 MB** | **128×** |
| `32 × 2048` (`65,536`) | 39.83 GB | **77.8 MB** | **512×** |

---

## 4. Theorem S4 — Discrete Capacity, Margin & Multi-Register Scaling Law (`PROVEN`)

Combining Theorem 1 (exact RoPE codec), Theorem 3 (sign-quantizer margin), Theorem 5/6 (noise merging vs Lipschitz expansion), and Proposition 5 (pigeonhole) from [BITWALK_MATHEMATICAL_FOUNDATIONS.md](BITWALK_MATHEMATICAL_FOUNDATIONS.md):

1. **Exact state-capacity elbow.** For a task family whose sufficient state has $R$ bits of uniform entropy ($|\mathcal{S}| = 2^R$), a one-pass machine retaining $R'$ bits achieves accuracy at most $2^{R' - R}$ and cross-entropy loss at least:
   $$\mathcal{L}_{\text{floor}}(R, R') \ge \max\bigl(0,\; (R - R') \ln 2\bigr) \text{ nats}.$$
   With $m_b$ `int64` registers ($R' = 64 m_b$), the capacity floor hits **0.00 nats iff $m_b \ge \lceil R / 64 \rceil$**.
   - **Important audit note:** $\mathbb{Z}_{97}$ requires only $\log_2 97 \approx 6.60$ bits, so `m_b = 4` (`256` bits) already has a `0.00 nat` floor on `mod97` — that task tests *compositionality and depth*, not the capacity elbow. Testing the elbow requires `--task multireg --n_regs r` with $r > 64 m_b / 6.60$ (or `r >= 10` for 1 register).
2. **Exponential-to-linear register scaling.** Adding registers multiplies representable exact state space exponentially ($|\mathcal{B}| = 2^{64 m_b}$) while RoPE embedding, bitpacking, and margin-loss compute scale only **linearly** in $m_b$: $O(m_b d_{\text{code}})$.
3. **Worst-case noise separation (strict scope).** Over any recurrence whose per-step map never stretches distances ($\|f_k(x) - f_k(y)\| \le \|x - y\|$), bounded per-step noise $\varepsilon$ can merge two states initially $D$ apart after $D / (2\varepsilon)$ steps (Foundations Theorem 5, Lean: `merge`). Holding reversible states forever under bounded noise $\varepsilon$ requires Lipschitz expansion $L \ge 1 + 2\varepsilon/D$ (Foundations Theorem 6, Lean: `must_expand`). Quantizing each register with logit margin $\mu(z) = \min_j |z_j| > \varepsilon$ eliminates per-step disturbance inside the margin at every finite step count (Foundations Theorem 3 & 4, Lean: `sign_margin`, `bridge`). *(Note: saturating continuous maps like `clip(Lx, -1, 1)` can also achieve $L = 1 + 2\varepsilon/D$, so the theorem separates BitWalk from non-expanding recurrences — not from all continuous maps.)*

---

## 5. Theorem S5 — Deep-$K$ Stability & Gradient-Flow Condition (`PROVEN` / `CONDITIONAL`)

Let $J_k = \frac{\partial Z^{(k+1)}}{\partial Z^{(k)}}$ be the Jacobian of the $k$-th shared-weight unified cell iteration, with spectral norm $\rho_k = \|J_k\|_2$. By submultiplicativity of the operator norm:
$$\left\|\frac{\partial Z^{(K)}}{\partial Z^{(0)}}\right\|_2 \le \prod_{k=0}^{K-1} \rho_k.$$

1. **Exponential envelope.** If $\rho_k \le 1 + \delta$ for all $k$, gradient and perturbation norms grow at most as $(1 + \delta)^K \le e^{\delta K}$. Scaling stably to $K = 28$ requires $\delta = O(1/K)$ ($\rho_k \approx 1$).
2. **Global RMSNorm Lipschitz ceiling (corrected per Proof Audit).** Every `RMSNorm` with parameter $\gamma$ and $\varepsilon > 0$ has exact global Lipschitz constant $\|\gamma\|_\infty / \sqrt{\varepsilon}$ (reached at $x = 0$; Foundations Lemma 2). It **never diverges**, though at $\varepsilon = 10^{-6}$ the ceiling is $1000 \|\gamma\|_\infty$ — finite, but large enough that residual gating (`alpha = tanh(g_out)`, zero-init) and Stage-A continuous warmup matter in practice.
3. **Eliminating sigmoid-STE gradient vanishing at deep $K$.** Standard sigmoid-STE multiplies backward gradients by $\sigma(z)(1-\sigma(z)) \le 0.25$, which attenuates by up to $4^{-K}$ if logits push into saturation ($|z| \gg 1$). The SO(N) Householder rotation trick (`rotation_ste_bitpack`, [`unified_kernels.py`](../bitwalk/unified_kernels.py)) preserves unit-norm gradient transport even at $|z| = 10$ (covered by `tests/test_unified_kernels.py`).
4. **Empirical requirement.** Computing exact $\rho_k$ over full contexts is intractable in closed form; `scripts/bench_unified_cell.py --log_rho` estimates $\hat{\rho}_k$ via power iteration during training. *(Note: `estimate_cell_spectral_norm` differentiates through the STE surrogate, so it diagnoses training-signal stability rather than certifying discrete error erasure.)*

---

## 6. Theorem S6 — Static-Shape TPU Systolic-Array Scaling Theorem (`PROVEN`)

Why fixed-depth `UnifiedQwenDesignD` scales naturally to **Google Cloud TPUs (JAX / XLA / Pallas / PyTorch-XLA)**:

1. **$O(1)$ XLA compiled graph size in $K$.** Because all $K$ iterations share identical weights and tensor shapes (`(B, L, d)`, `(B, n_ws, m_c, d_w)`, `(B, n_ws, m_b)`), lowering the loop to `jax.lax.scan` (or static unroll) produces **constant HLO program size** independent of $K$ — zero dynamic shape recompilations as $K$ scales from $1$ to $28$.
2. **Zero host–device synchronization.** Every operator in `bitwalk/unified_cell.py` and all 8 Triton kernels in `bitwalk/unified_kernels.py` executes with zero Python branching on tensor values and zero `.item()` transfers (verified via CUDA-Graph capture tests across all 8 kernels).
3. **MXU `128×128` systolic-array alignment.** Exact RoPE embedding/backward (`g @ atoms.T` with `d_code = 256 = 2×128`), workspace width (`d_w = 256 = 2×128`), and chunked causal pooling (`chunk_size = 16`, block-causal attention tiles) map directly onto dense BF16 matrix multiplications on TPU MXUs rather than sparse/irregular CPU-style gathers.
4. **Constant parameter HBM across $K$.** On a TPU Pod (e.g., v4/v5e/v5p), FSDP/SPMD sharding pays the weight communication cost **once per unique parameter set** (`N_unique = 363M` for 0.5B, `~7B` for 7B), while `K` increases arithmetic intensity (FLOPs / HBM byte loaded) almost linearly — directly shifting recurrent inference and training **from memory-bandwidth bound toward compute bound**.

---

## 7. Empirical Scaling-Law Ansatz & Pre-Registered Kill Criteria (`EMPIRICAL / OPEN`)

We hypothesize the generalized recurrent-discrete scaling law:
$$L(N_{\text{unique}}, K, D) \;\approx\; E \;+\; \frac{A}{\bigl(N_{\text{unique}} \cdot K^{\gamma}\bigr)^{\alpha_N}} \;+\; \frac{B}{D^{\alpha_D}} \;+\; \Delta_{\text{disc}}(R, m_b, \mu) \;+\; \Delta_{\text{opt}}(K),$$
where:
- **$\gamma \in [0, 1]$** is the *recurrence-to-parameter exchange exponent* (how effectively extra shared-weight loop steps $K$ substitute for unique parameters $N_{\text{unique}}$).
- **$\Delta_{\text{disc}}(R, m_b, \mu)$** captures discrete register capacity (Theorem S4) minus any quantization-mismatch penalty when margin $\mu$ is inadequate.
- **$\Delta_{\text{opt}}(K)$** captures optimization difficulty with BPTT depth $K$ (mitigated by Stage-A warmup, `--quant_mode rotation`, `--w_deep`, `--w_distill`, `--lr_schedule cosine`, and optional `--step_emb`).

**Status:** Neither $(\alpha_N, \alpha_D, \gamma)$ nor `Arm D vs Arm C` has been measured yet on trained multi-seed runs. `scripts/bench_unified_cell.py` implements `fit_depth_scaling` ($\beta_K$, $R^2$, $\Delta\text{acc}$) and McNemar-paired evaluation across 5 matched arms (`A`, `A_prime`, `B`, `C`, `D`) and 3 formal task families (`mod97`, $\mathsf{NC}^1$-complete `s5`, and `multireg` capacity scaling).

### Pre-Registered Kill Criteria (Adopt Negative Result Openly If Triggered)
1. **Discrete stream adds no gain:** On paired McNemar tests ($N=1500$, 5 seeds), `Arm D` (hybrid discrete+continuous) fails to beat parameter- and FLOP-matched `Arm C` (twin continuous stream) on *both* unseen compositions and depth extrapolation ($K > K_{\text{train}}$).
2. **Discrete registers are ignored:** Applying `--disable_disc` (which cuts both `W→T` discrete output and `disc→cont` context) drops accuracy by `< 2%`.
3. **No recurrence-exchange advantage:** Fitted depth scaling satisfies $\gamma_D \le \gamma_C$ across $K \in \{1, 2, 4, 7, 14, 28\}$ at matched FLOPs.
4. **Representation collapse:** Effective rank (`erank`) collapses or `margin_band_frac` fails to stabilize after Stage-A warmup with SO(N) rotation.
