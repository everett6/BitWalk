# BITWALK: UNIFIED RECURRENT TRANSFORMER

**Architecture Research, Mathematical Derivation, and Adversarial Validation**

> **Epistemic Status & Non-Negotiable Constraints**
> - **Research & design only.** No models were trained, no GPU jobs were launched, no CUDA benchmarks were run, no repository files or checkpoints were modified, and the independent preregistered **Version 2** one-step experiment was **never read, altered, or cited as evidence** for this architecture.
> - **Semantic codec gate:** Remains **CLOSED** (`results/semantic_codec.md`: `91.4%` new equations, `16.8%` unseen wordings, `9.0%` 6-ops; `4k` ablations locked at `erank ≈ 12.0–13.0/256`).
> - **Claim labels used throughout:** `[PROOF]` (follows deductively from stated definitions/assumptions), `[ASSUMPTION]` (unproven precondition required for a proof or design), `[ENGINEERING GUARANTEE]` (holds by construction / type / kernel / bound check), `[HYPOTHESIS]` (testable empirical claim), `[UNVERIFIED]` (not publicly disclosed or unmeasured).
> - **Mathematics corrected on 2027-01-01.** Full statements: [BITWALK_MATHEMATICAL_FOUNDATIONS.md](BITWALK_MATHEMATICAL_FOUNDATIONS.md). List of errors: [BITWALK_PROOF_AUDIT.md](BITWALK_PROOF_AUDIT.md).
> - **Central epistemic rule:** Nothing in this document proves that the Unified Recurrent Transformer improves reasoning. Proofs establish **validity, causality, conditional invariance, error/margin bounds, and termination**—nothing more.

---

## 1. Executive Architecture Proposal

### Overall Verdict: **CONDITIONAL GO**

Integrating a Transformer and BitWalk into a single weight-shared recurrent computational cell $Z^{(k+1)} = F_\theta(Z^{(k)}, X)$ is **mathematically well-defined** and **computationally feasible on an RTX 5070 12 GB**, *provided* four structural mistakes are avoided:

1. **Do NOT use a single sequence-global workspace during parallel causal training.** It mathematically violates autoregressive causality ($H_i^{(k)}$ leaks $x_{>i}$). Use a **causal per-position prefix workspace** for parallel teacher-forced training, or a **prompt-frozen/segment-sequential workspace** where causality is structurally enforced (Section 5).
2. **Do NOT repeat a single Transformer layer 28 times (Design A) or retrofit a full 28-layer unshared stack (Design C).** For **retrofitting `Qwen2.5-Coder-0.5B-Instruct`**, recommend **Design D** (`10` prelude layers + `K` loops of `[4-layer middle micro-stack + BitWalk workspace]` + `10` coda layers, so $K=2 \Rightarrow \mathbf{28}$ effective layer applications using all 24 pretrained layers exactly once at $K=1$). For **from-scratch algorithmic validation** (Prototype 1), recommend a **compact Design B** (`4`-layer micro-stack + BitWalk workspace looped $K$ times; $K=7 \Rightarrow 28$ effective layers, `200.66M` total params).
3. **Do NOT deploy exploration, hypothesis pruning, dimension pruning, or adaptive halting in Prototype 1.** None of them can be validated until a single-trajectory (`W=1`), fixed-depth (`K` swept offline) **hybrid discrete–continuous cell (Arm D)** beats an equally capable **continuous-only cell (Arm C)** across ≥3 seeds with causal swap verification.
4. **Do NOT assume the existing `SemanticCodec` or raw step-0 STE works.** Previous experiments show raw step-0 STE collapses either logits (`mean|logit| = 0.14` under soft-BCE alignment + `tau` annealing) or effective rank (`erank = 12.0/256` with `mean|logit| = 4.57` saturation). Prototype 1 must use **Stage A continuous warmup** and **scale-guarded hard quantization with margin monitoring**.

```text
Existing BitWalk pattern (external):
  prompt -> [Frozen LLM x24] -> [BitWalk Core xK] -> [Soft Token] -> [LLM x24]

Proposed Unified Recurrent Cell (internal):
  x -> [Prelude] -> Z^(0)=(H^(0), C^(0), B^(0), A^(0))
       -> [Unified Cell F_theta]^(K)    <-- shared weights theta, optional K <= 28
       -> [Coda / LM Head] -> logits
```

**Confidence levels:**
- Mathematical well-definedness & causality conditions: **High** `[PROOF]`
- Feasibility of `Design D` ($K=2$, $W=1$) and compact `Design B` ($K=7$, $W=1$) on RTX 5070 12 GB (with chunked CE + activation checkpointing): **High** `[ENGINEERING GUARANTEE / ESTIMATE]`
- Hybrid discrete–continuous cell beating parameter- and FLOP-matched continuous-only cell on open-domain language/math: **Low–Moderate (25–40%)** `[HYPOTHESIS]`
- Latent hypothesis pruning beating single-trajectory compute-matched scaling *without* an external verifier: **Low (15–25%)** `[HYPOTHESIS]`

---

## 2. Mathematical State Definition

Define input token sequence $X = (x_1, \dots, x_n) \in \{1,\dots,V\}^n$ with causal mask $M_{\text{causal}} \in \{0,1\}^{n\times n}$, $(M_{\text{causal}})_{ij} = \mathbf{1}[j \le i]$.

### 2.1 Joint State Space

$$Z^{(k)} = \bigl(H^{(k)},\; C^{(k)},\; B^{(k)},\; A^{(k)}\bigr) \in \mathcal{Z} = \mathcal{H} \times \mathcal{C} \times \mathcal{B} \times \mathcal{A}$$

| Symbol | Domain | Dimensions (Prototype 1 / Qwen-0.5B) | Role & Representation | Existing BitWalk Mapping |
|---|---|---|---|---|
| $H^{(k)}$ | $\mathbb{R}^{n \times d}$ | $n \times 896$ (`BF16`) | Transformer residual stream carrying lexical, positional, and contextual features | `Qwen2ForCausalLM` decoder hidden states |
| $C^{(k)}$ | $\mathbb{R}^{n \times m_c \times d_w}$ *(causal)* or $\mathbb{R}^{m_c \times d_w}$ *(prompt/seg)* | $m_c=4,\; d_w=256$ (`BF16`, FP32 norm/acc) | Continuous workspace scratchpad; supports frontier **superposition** (Zhu et al., 2025) and smooth numerical magnitudes | `BitWalkThinkingCore(snap=False)` free slots |
| $B^{(k)}$ | $\mathcal{B} = \{0,1\}^{n \times m_b \times 64}$ *(causal)* $\cong \mathbb{Z}_{[-2^{63},2^{63})}^{n \times m_b}$ | $m_b=4$ `int64` registers (`256` bits/pos) | Discrete BitWalk registers; exact lattice snapping, state identity/hash, zero-drift error reset | `LearnedBitWalkFSQ` + `RoPEBitWalkCodec(mode="exact", d=256, steps=32)` |
| $A^{(k)}$ | $\mathcal{A}_W \subseteq (\mathcal{C}_{\text{unit}} \times \mathcal{B}_{\text{unit}})^W$ | $W=1$ in P1; $W \in \{2,4,8,16\}$ later | Optional bank of $W$ alternative `(C_w, B_w)` hypotheses sharing $H^{(k)}$ (plus metadata: log-score $s_w$, alive mask $a_w \in \{0,1\}$, halt flag $u_w$) | `Tree` in `bitwalk/thinking_core.py:135-140` & `Thoughts` in `bitwalk/latent_tree.py:59-67` |

**Crucial distinction on $\mathcal{B}$ (codebook validity vs. semantic validity):**
In the existing BitWalk codebase:
- For `RoPEBitWalkCodec(d=256, steps=32, mode="exact", halt=False)` (`bitwalk/codec.py:39-87`): **every** 64-bit signed integer `int64` is a valid code, so $\mathcal{B}_{\text{syntax}} = \{0,1\}^{64}$ (all $2^{64}$ bitstrings pack/unpack bijectively with zero cross-talk, `135.6 dB` SNR verified in `results/theorem1_snr.md`).
- For `halt=True` (`bitwalk/codec.py:81-87, 133-136`): valid codes require canonical zero/HALT suffix after the first `HALT = 3` symbol (strict subset $\mathcal{B}_{\text{halt}} \subsetneq \{0,1\}^{64}$).
- For `domain="AST"` (`bitwalk/codec.py:139-147`): valid codes must satisfy running parenthesis/scope depth $\ge 0$ everywhere and $= 0$ at step $T$ ($\mathcal{B}_{\text{AST}} \subsetneq \{0,1\}^{64}$).
- **Semantic validity** $\mathcal{B}_{\text{sem}} \subseteq \mathcal{B}_{\text{syntax}}$ (codes corresponding to true, reachable, consistent task states) is **not guaranteed** by `pack_int64` or `LearnedBitWalkFSQ`.

### 2.2 Discrete Register Encoding & Injectivity Analysis
For a single register $b \in \{0,1\}^{64}$, unpack into $T_s = 32$ 2-bit symbols $c_t = b_{2t} + 2 b_{2t+1} \in \{0,1,2,3\}$. With `mode="exact"` and $D = d_{\text{code}} = 256$:
$$\omega_k = \frac{\pi(k + \tfrac{1}{2})}{D/2}, \quad u_c = \frac{1}{\sqrt{D/2}}\bigl(\cos(c T_s \omega_k), \sin(c T_s \omega_k)\bigr)_{k=0}^{D/2-1}, \quad \operatorname{Enc}(b) = \frac{1}{\sqrt{T_s}} \sum_{t=1}^{T_s} R_t u_{c_t}$$

- **Condition for exact orthogonality / injectivity** (`bitwalk/codec.py:47-48`): $4 T_s \le D$ gives 128 pairwise orthogonal atoms (`T_s=32, D=128` hits $4T_s = D$ exactly; at $D=256$ there is $2\times$ slack). When $T_s \mid D$ and $4T_s \le 2D$, antipodal pairs differ by exact negation, preserving `argmax` decoding.
- **Pairwise Euclidean–Hamming distortion (exact orthogonal case, $D \ge 4 T_s$):**
  If two codes $b, b'$ differ in $h \in \{0,\dots,32\}$ two-bit symbols:
  $$\|\operatorname{Enc}(b) - \operatorname{Enc}(b')\|_2^2 = \frac{2h}{T_s} = \frac{h}{16}$$
  **Weakness (flat geometry):** Flipping bit 0 and flipping bit 63 cause the *exact same* Euclidean jump ($\sqrt{1/16} = 0.25$ for 1 symbol flip). Unlike binary positional integers or learned continuous embeddings, **no bit naturally carries MSB vs. LSB magnitude significance**—a direct explanation for constant-corruption errors like `57 → 56` and `6 → 7` in `results/semantic_codec.md`.
- **Decoding:** $\operatorname{Dec}_{\text{int}}(v) = \operatorname{pack}\bigl((\arg\max_c \langle R_t^\top v, u_c\rangle)_{t=1}^{T_s}\bigr)$ recovers $b$ exactly whenever input perturbation $\|\eta\|_2 < \frac{1}{\sqrt{2 T_s}} = 0.125$ (`T_s=32`), because matched-filter signal is $1/\sqrt{T_s}$ and worst-case perturbation projection difference between two orthogonal unit atoms is $\sqrt{2}\|\eta\|_2$.

### 2.3 Initialization ($k = 0$)
For input embeddings $H^{(0)} = \operatorname{Emb}(X) + \text{pos/RoPE}$ (or Prelude output $H^{(0)} = \operatorname{Prelude}(X)$ in Design D):
- $C^{(0)} = \operatorname{Norm}\bigl(\operatorname{CrossAttn}_{\text{causal}}(Q_C, W_M H^{(0)}, M_{\text{causal}})\bigr)$, where $Q_C \in \mathbb{R}^{m_c \times d_w}$ are learned slot seeds.
- $B^{(0)} = Q\bigl(W_Q^{\text{init}}\,\operatorname{Norm}(\operatorname{CrossAttn}_{\text{causal}}(Q_B, W_M H^{(0)}, M_{\text{causal}}))\bigr) \in \mathcal{B}$, with $V_B^{(0)} = \operatorname{Enc}(B^{(0)})$.
- **Alternative (zero-state init):** $C^{(0)} = 0$, $B^{(0)} = \mathbf{0} \in \mathcal{B}$, forcing the cell to populate registers exclusively on iteration $k=1$. Safer when proving valid-state invariant $B^{(0)} \in \mathcal{B}$ trivially.
- $A^{(0)} = \{(C^{(0)}, B^{(0)})\}$ for $W=1$ (or $W$ distinct seeded hypotheses when $W > 1$).

### 2.4 Why Existing Whole-Sentence `SemanticCodec` Is *Not* Suitable
Observed directly in `/home/everett/BitWalk/bitwalk/semantic_codec.py` and `results/semantic_codec*.md`:
1. **Surface-word shortcut:** `EncodeBridge` mixes `Contrast(152 training tokens) + Conv1d(4)` with `last_hidden_state`; `35.1%` of unseen-wording tokens were OOV.
2. **Wrong target abstraction:** Compressing an entire sentence into 4 static `int64` words demands *surface reconstruction* entropy rather than *working-state* sufficient statistics (PSRs; Section 4).
3. **Effective-rank collapse:** `bit_usage_loss` yields high marginal entropy (`241/256`) but low covariance effective rank (`49.5/256` at 10k; `12.0–13.0/256` in all three 4k runs).
4. **Logit-scale fragility:** Soft-BCE alignment + `tau` annealing collapsed `mean|logit|` to `0.14` (train/eval mismatch), while scale-invariant alignment without warmup drifted to `mean|logit| = 4.57` (gradient saturation).

---

## 3. Complete Unified-Cell Equations

Let $\theta = (\theta_{\text{TF}}, \theta_{\text{in}}, \theta_{\text{bw}}, \theta_{\text{out}}, \theta_{\text{halt}}, \theta_{\text{val}})$ be the **shared** parameters of one unified cell $F_\theta$. For any iteration $k \in \{0,\dots,K-1\}$, define the **exact execution order** (no undefined modules, zero cyclic dependencies):

### Step 1 — Transformer Language Computation (causal micro-stack of $L_c \in \{1, 4\}$ layers)
$$\widetilde{H}^{(k)} = \operatorname{TF}_{\theta_{\text{TF}}}\bigl(H^{(k)},\; M_{\text{causal}}\bigr) \in \mathbb{R}^{n \times d}$$
where each layer uses pre-RMSNorm GQA self-attention (RoPE) + SwiGLU MLP, identical to Qwen2:
$$H' = H + \operatorname{GQA}(\operatorname{RMSNorm}(H), M_{\text{causal}}), \qquad H'' = H' + \operatorname{SwiGLU}(\operatorname{RMSNorm}(H')).$$
*(Input re-injection option, adapted from Huginn `arXiv:2502.05171`: replace input to $\operatorname{TF}$ with $\operatorname{Adapter}([H^{(k)};\, H^{(0)}])$ or keep $H^{(0)}$ read-only in Step 2 so the loop cannot overwrite original prompt facts.)*

### Step 2 — Transformer-to-Workspace Exchange ($\text{T}\to\text{W}$, causal)
Project both current and anchor (initial) hidden states into workspace memory:
$$M^{(k)} = W_M\,\operatorname{RMSNorm}\bigl(\widetilde{H}^{(k)}\bigr) + W_{M_0}\,\operatorname{RMSNorm}\bigl(H^{(0)}\bigr) \in \mathbb{R}^{n \times d_w}$$
*(Zero-initializing $W_{M}$ and reading $H^{(0)}$ anchors facts; keeping $W_{M}\neq 0$ lets the workspace observe newly computed language features each iteration!)*
For each hypothesis $w \in \{1,\dots,W_k\}$ at causal position $i \in \{1,\dots,n\}$:
- Embed discrete registers via **exact RoPE** (FP32, scaled by $\sqrt{d_{\text{code}}}$ per `bitwalk/thinking_core.py:199` so norm matches learned projections!):
  $$V_{w,i}^{(k)} = \sqrt{d_{\text{code}}}\,\operatorname{Enc}\bigl(B_{w,i}^{(k)}\bigr) \in \mathbb{R}^{m_b \times d_{\text{code}}}$$
- Form separated two-stream inputs (following Discrete NAR, ICML 2025):
  $$u_{w,i}^{\text{disc}} = W_r V_{w,i}^{(k)} + E_{\text{reg}}, \qquad u_{w,i}^{\text{cont}} = C_{w,i}^{(k)} + E_{\text{slot}}$$
- **Causal cross-attention** reads prefix $M_{\le i}^{(k)}$:
  $$\tilde{u}_{w,i}^{\text{disc}} = u_{w,i}^{\text{disc}} + \operatorname{Attn}\bigl(\operatorname{LN}(u_{w,i}^{\text{disc}}),\; M_{\le i}^{(k)}\bigr)$$
  $$\tilde{u}_{w,i}^{\text{cont}} = u_{w,i}^{\text{cont}} + \operatorname{Attn}\bigl(\operatorname{LN}(u_{w,i}^{\text{cont}}),\; M_{\le i}^{(k)}\bigr)$$

### Step 3 — BitWalk Two-Stream State Transition
Each stream updates via self-attention + cross-stream read (no unnormalized concat prior to quantization!) + FFN, **without** a step-index embedding (time-homogeneous operator):
$$s_{w,i}^{\text{disc}} = \operatorname{Block}_{\text{disc}}\bigl(\tilde{u}_{w,i}^{\text{disc}},\; \text{ctx}=\tilde{u}_{w,i}^{\text{cont}}\bigr) \in \mathbb{R}^{m_b \times d_w}$$
$$s_{w,i}^{\text{cont}} = \operatorname{Block}_{\text{cont}}\bigl(\tilde{u}_{w,i}^{\text{cont}},\; \text{ctx}=\tilde{u}_{w,i}^{\text{disc}}\bigr) \in \mathbb{R}^{m_c \times d_w}$$

**Continuous update (gated residual for stability, cf. GRU/Highway):**
$$g_{c} = \sigma\bigl(W_g [\tilde{u}_{w,i}^{\text{cont}};\, s_{w,i}^{\text{cont}}] + b_g\bigr), \qquad \widehat{C}_{w,i}^{(k+1)} = \operatorname{RMSNorm}\!\Bigl(C_{w,i}^{(k)} + g_c \odot \bigl(s_{w,i}^{\text{cont}} - C_{w,i}^{(k)}\bigr)\Bigr)$$
*(Initialize $b_g = -2$ so early steps make conservative updates; $\|C\|_\infty$ stays bounded.)*

**Discrete update (scale-guarded quantization + optional validity projection):**
$$z_{w,i}^{(k+1)} = \gamma_z \cdot W_q\,\operatorname{LN}\bigl(s_{w,i}^{\text{disc}}\bigr) \in \mathbb{R}^{m_b \times 64}, \qquad \widehat{B}_{w,i}^{(k+1)} = \Pi_{\mathcal{B}}\!\Bigl(Q_{\text{STE}}\bigl(z_{w,i}^{(k+1)}\bigr)\Bigr) \in \mathcal{B}$$
where:
- $\gamma_z$ is fixed (e.g., `3.0`, per `fsq_language.py:100`) **plus** an explicit **logit-norm regularizer** $\mathcal{L}_{\text{margin}} = \mathbb{E}\bigl[\operatorname{relu}(\tau_{\min} - |z|)^2 + \operatorname{relu}(|z| - \tau_{\max})^2\bigr]$ keeping `mean|z| ∈ [1.5, 4.0]` (preventing *both* the `0.14` collapse and the `4.57` saturation!).
- $Q_{\text{STE}}(z)$: forward pass returns hard $\mathbf{1}[z > 0]$ packed to `int64` via `fused_ste_bitpack`; backward pass uses **clipped straight-through surrogate** $\frac{\partial \hat{b}}{\partial z} = \sigma'(z / \tau_b)$ with fixed $\tau_b = 1.0$ (hard forward matches eval identically!).
- $\Pi_{\mathcal{B}}$: identity for unconstrained `int64` ($\mathcal{B} = \{0,1\}^{64}$), canonical `after_halt` masking for `halt=True`, or grammar projection for `AST`.
- **Note on gradient estimation alternatives** (critical because existing STE collapsed `erank`!): evaluate (i) **clipped identity STE** $\mathbf{1}[|z| \le c]$, (ii) **sigmoid-derivative STE** (existing), (iii) **Gumbel-Softmax ST** (`ThoughtQuantizerHead`, categorical 2-bit symbols instead of independent bits), and (iv) **FSQ multi-level scalar grid** (Mentzer et al., 2024: e.g. levels `[8,5,5,5]` packed into fewer bits with smoother ordinal gradients!).

### Step 4 — Optional Latent Exploration ($W_k \to W_k \cdot G$, disabled in P1: $G=1, W=1$)
Given surviving bank $A^{(k)}$ of size $W_k$, expand each candidate $w$ into $G$ children $(w, j)$ by adding learned branch embeddings $e_j \in \mathbb{R}^{d_w}$ (per `thinking_core.py:161, 199`) or controlled Gumbel noise to $z_{w,i}^{(k+1)}$ (categorical branch) / Gaussian perturbation $\epsilon_j$ to $\widehat{C}_{w,i}^{(k+1)}$ (Section 9). Exact formal spec:
$$\mathcal{E}^{(k+1)} = \bigcup_{w=1}^{W_k} \bigl\{(\widehat{C}_{w,j}^{(k+1)},\, \widehat{B}_{w,j}^{(k+1)})\bigr\}_{j=1}^G, \qquad |\mathcal{E}^{(k+1)}| = W_k G.$$

### Step 5 — Optional Latent Pruning ($W_k G \to W_{k+1}$, disabled in P1)
Compute score $r(y) = V_{\theta_{\text{val}}}(y)$ (learned value logit or exact verifier if available), remove exact duplicate discrete states (`unique_thoughts` on $B$ when $d_C$ also below threshold $\delta_C$, Section 10!), and select $W_{k+1} \le W_{\max}$ survivors $A^{(k+1)}$. Define the **readout mixture/winner**:
$$y_i^\star = \arg\max_{y \in A_i^{(k+1)}} r(y) \quad \text{(hard winner; never average discrete codes!)}$$

### Step 6 — Workspace-to-Transformer Exchange ($\text{W}\to\text{T}$, causal)
Decode the active state $y_i^\star = (C_i^\star, B_i^\star)$ into $M_{\text{ws}} = m_b + m_c$ vectors in $\mathbb{R}^{d_w}$:
$$U_i^{(k+1)} = \bigl[\operatorname{Enc}(B_i^\star);\; C_i^\star\bigr] \in \mathbb{R}^{(m_b + m_c) \times d_w}$$
Write back into $\widetilde{H}_i^{(k)}$ via **zero-initialized gated cross-attention** (position $i$ reads *only* its own causal workspace $U_i^{(k+1)}$!):
$$H_i^{(k+1)} = \widetilde{H}_i^{(k)} + \tanh(g_{\text{out}}) \odot W_O\,\operatorname{CrossAttn}\!\Bigl(\operatorname{RMSNorm}(\widetilde{H}_i^{(k)}),\; K{=}W_K U_i^{(k+1)},\; V{=}W_V U_i^{(k+1)}\Bigr)$$
with $g_{\text{out}} = 0$ at initialization (`tanh(0) = 0`), ensuring exact identity preservation for pretrained Qwen weights at step 0!

### Step 7 — Halting / Continuation Check (fixed $K$ in P1)
Compute halting logit (per-sequence or per-position; Section 8):
$$h_k = \sigma\bigl(g_{\theta_{\text{halt}}}(U^{(k+1)}, \widetilde{H}^{(k)})\bigr) \in (0, 1).$$
Emit $Z^{(k+1)} = (H^{(k+1)}, C^{(k+1)}, B^{(k+1)}, A^{(k+1)})$. Hard stop at $k + 1 = K_{\max} = 28$ or when halting predicate triggers (with $k + 1 \ge K_{\min}$).

### Reference Pseudocode (Single Unified Cell, `W=1` Core Path)

```python
def unified_cell(H, C, B_codes, H0, mask_causal, params, k_step, K_min=1, K_max=28):
    # 1. Transformer micro-stack (L_c = 1 or 4 layers, causal RoPE GQA + SwiGLU)
    H_tilde = tf_micro_stack(H, mask_causal, params.tf)           # (B, n, d)

    # 2. T -> W causal memory projection (re-anchors H0 every step)
    M = params.W_M(rmsnorm(H_tilde)) + params.W_M0(rmsnorm(H0))   # (B, n, d_w)
    V_B = sqrt(d_code) * exact_rope_embed(B_codes)                # (B, n, m_b, d_code)
    u_disc = params.W_r(V_B) + params.E_reg                       # (B, n, m_b, d_w)
    u_cont = C + params.E_slot                                    # (B, n, m_c, d_w)
    # Causal cross-attn: position i sees ONLY M[:, :i+1]
    u_disc = u_disc + causal_ws_xattn(ln(u_disc), M, mask_causal)
    u_cont = u_cont + causal_ws_xattn(ln(u_cont), M, mask_causal)

    # 3. Separated two-stream BitWalk transition (time-homogeneous: no k_step input!)
    s_disc = block_disc(u_disc, ctx=u_cont)                       # (B, n, m_b, d_w)
    s_cont = block_cont(u_cont, ctx=u_disc)                       # (B, n, m_c, d_w)
    g_c = sigmoid(params.W_g(cat(u_cont, s_cont)))
    C_next = rmsnorm(C + g_c * (s_cont - C))                      # (B, n, m_c, d_w)
    z_next = 3.0 * params.W_q(ln(s_disc))                         # (B, n, m_b, 64) FP32
    B_next, bits_next = ste_bitpack_and_project(z_next, valid_fn) # (B, n, m_b) int64

    # 4-5. Exploration & pruning (no-op for W=1 in Prototype 1)
    # A_next = prune(explore(C_next, B_next, ...))
    U = cat(exact_rope_embed(B_next), C_next, dim=-2)             # (B, n, m_b+m_c, d_w)

    # 6. W -> T exchange (position i reads ONLY U[:, i]; alpha = tanh(g_out), init 0)
    H_next = H_tilde + tanh(params.g_out) * ws_to_tf_xattn(rmsnorm(H_tilde), U)

    # 7. Halting score (optional; fixed K in Prototype 1)
    p_halt = sigmoid(params.halt_head(U, H_tilde))                # scalar or (B,) or (B, n)
    return (H_next, C_next, B_next), z_next, p_halt
```

---

## 4. Formal Proofs and Proof Obligations

> **Notice:** Every proof below states its exact `[ASSUMPTION]`s and separates what is *deductively proven* from what is *empirically hypothesized*.

### 4.A Well-Definedness `[PROOF]`
**Theorem 1 (Type & Dimension Closure).** Assume:
1. $H^{(0)} \in \mathbb{R}^{n \times d}$, $C^{(0)} \in \mathbb{R}^{n \times m_c \times d_w}$, $B^{(0)} \in \mathcal{B}$, finite weights $\theta$, and `eps > 0` in all `RMSNorm`/`LayerNorm`.
2. Projection dimensions match: $W_M, W_{M_0} \in \mathbb{R}^{d_w \times d}$, $W_r \in \mathbb{R}^{d_w \times d_{\text{code}}}$, $W_q \in \mathbb{R}^{64 \times d_w}$, $W_K, W_V \in \mathbb{R}^{d \times d_w}$, $W_O \in \mathbb{R}^{d \times d}$.
3. `exact_rope_embed` runs in FP32 with $d_{\text{code}}$ even, $T_s = 32$, and $4 T_s \le d_{\text{code}}$, or $4 T_s \le 2 d_{\text{code}}$ with $T_s \mid d_{\text{code}}$ (the guard in `codec.py`).

*Proof (by step tracing):*
- Step 1 maps $\mathbb{R}^{n\times d} \to \mathbb{R}^{n\times d}$ (no NaN because `RMSNorm` denominator $\ge \sqrt{\varepsilon} > 0$, attention softmax over non-empty causal prefix $\{1,\dots,i\}$ is well-defined).
- Step 2 maps `int64` $\to$ `{0,1}^{64}` $\to$ $\mathbb{R}^{d_{\text{code}}}$ (finite, unit norm: $\|\operatorname{Enc}(b)\|_2 = 1$ `[PROOF: sum of 32 orthogonal norm-1/√32 vectors]`) $\to$ $\mathbb{R}^{n \times m_b \times d_w}$. Notice **no arithmetic mixes raw `int64` bits with floats**; all continuous/discrete crossings go strictly through `Enc: B -> R^{d_code}` and `Q: R^{64} -> B`.
- Step 3 produces finite $C^{(k+1)} \in \mathbb{R}^{n \times m_c \times d_w}$ (norm bounded by `RMSNorm`: $\|C_{w,i}^{(k+1)}\|_2 \le \sqrt{d_w}\|\gamma_C\|_\infty$) and $z^{(k+1)} \in \mathbb{R}^{n \times m_b \times 64}$ (finite because `RMSNorm` bounds the input of $W_q$, which also has a bias), mapped by $Q$ to $\{0,1\}^{64}$ $\cong$ `int64`.
- Step 6 maps $(U_i \in \mathbb{R}^{(m_b+m_c)\times d_w}, \widetilde{H}_i \in \mathbb{R}^d) \to \mathbb{R}^d$.
- By induction on $k$, $Z^{(k)} \in \mathcal{Z}$ with finite entries for all $k \ge 0$. $\square$ *(Over the real numbers. In floating point, entries can overflow, and a NaN logit silently gives bit 0.)*

*Numerical caveat `[ENGINEERING GUARANTEE]`:* `eps=1e-6` does **not** underflow in `BF16`, which has the exponent range of `FP32`. The problem is its 8-bit precision: in a running sum, terms below about $2^{-8}$ of the total are lost. `exp` overflows above `88.7` in both; `Enc`, `Q`, `RMSNorm`, and `softmax` must accumulate in `FP32` (matching `bitwalk/codec.py:78,105` and `fsq_language.py:98`).

### 4.B Discrete-State Validity `[PROOF]`
**Theorem 2 (Valid-State Invariant).** Let $\mathcal{B} \subseteq \{0,1\}^{m_b \times 64}$ be a non-empty valid state set equipped with a retraction (projection) $\Pi_{\mathcal{B}}: \{0,1\}^{m_b \times 64} \to \mathcal{B}$ satisfying $\Pi_{\mathcal{B}}(b) = b$ for all $b \in \mathcal{B}$. If $B^{(0)} \in \mathcal{B}$ and every discrete update outputs $B^{(k+1)} = \Pi_{\mathcal{B}}(Q(z^{(k+1)}))$, then $B^{(k)} \in \mathcal{B}$ for all $k \ge 0$.

*Proof:* Immediate induction. Base case $B^{(0)} \in \mathcal{B}$ holds by initialization. Inductive step: $\operatorname{im}(\Pi_{\mathcal{B}}) \subseteq \mathcal{B}$ directly implies $B^{(k+1)} \in \mathcal{B}$ regardless of $z^{(k+1)}$ or prior noise. $\square$

- **Special case 1 (Unconstrained `int64`):** $\mathcal{B} = \{0,1\}^{64}$, $\Pi_{\mathcal{B}} = \mathrm{id}$. Every 64-bit output of `(z > 0)` is syntactically valid (including the sign bit under two's complement, because unpacking masks `>> shifts & 0b11` — verified in `bitwalk/codec.py:74`).
- **Special case 2 (`halt=True`):** $\Pi_{\mathcal{B}}(b) = \operatorname{pack}(\operatorname{mask\_after\_halt}(\operatorname{unpack}(b)))$ guarantees canonical HALT suffix.
- **Special case 3 (`AST` grammar):** Naive `Q` **violates** $\mathcal{B}_{\text{AST}}$; valid-state invariance requires an explicit stack-repair/masking $\Pi_{\text{AST}}$ (e.g., masking illegal `UP` at depth 0 during autoregressive 2-bit decoding, as in `ThoughtQuantizerHead`, rather than parallel sign thresholding).
- **CRITICAL DISTINCTION:** Theorem 2 proves **syntactic/codebook validity** ($B^{(k)} \in \mathcal{B}_{\text{syntax}}$), **NOT semantic correctness** ($B^{(k)} \in \mathcal{B}_{\text{sem}}$). A completely meaningless garbage `int64` still satisfies Theorem 2!

### 4.C Causal Correctness `[PROOF]`
**Requirement:** For every position $i \in \{1,\dots,n\}$ and every iteration $k \ge 0$, $H_i^{(k)}, C_i^{(k)}, B_i^{(k)}$ must depend **only** on $x_{\le i} = (x_1,\dots,x_i)$ (and fixed $\theta$).

Let us prove which of the **5 workspace topologies** satisfy this requirement:

| Workspace Topology | Equation / Structure | Causal ($H_i^{(k)} = f(x_{\le i})$)? | Parallel Training? | Complexity / Iter (excl. TF) |
|---|---|---|---|---|
| **1. One global workspace per sequence** | $S^{(k)} = \operatorname{Pool}(H_{1:n}^{(k)})$, broadcast to all $i$ | **NO — FAILS!** $H_1^{(k)}$ reads $x_n$ via $S^{(k)}$! | Yes (but **leaks future!**) | $O(n R d_w)$ |
| **2. Prefix-specific causal workspaces** | $(C_i^{(k)}, B_i^{(k)})$ at each pos $i$, attending only to $M_{\le i}^{(k)}$; $\text{W}\to\text{T}$ reads only $U_i^{(k+1)}$ | **YES `[PROOF]`** | **Yes!** (FlashAttn-style causal mask) | $O(n^2 R d_w + n d^2)$ |
| **3. Position-aware causal memory** | Append workspace slots as virtual keys at positions $\le i$ in causal mask | **YES `[PROOF]`** (if slot $j$ only attends to $\le j$) | Yes (inflates seq len $n \to n(1+R)$) | $O(n^2 (1+R)^2 d)$ (expensive!) |
| **4. Token-order sequential workspace** | $S_i^{(k)} = f(S_{i-1}^{(k)}, M_i^{(k)})$, write $S_i^{(k)}$ to $H_i^{(k+1)}$ | **YES `[PROOF]`** | **NO** for nonlinear $Q$ (sequential loop over $n$!) | $O(n R^2 d_w)$ (slow train, $O(1)$ decode!) |
| **5. Bidirectional exchange under causal mask** | Workspace slots cross-attend to $M_{1:n}$ with mask `j <= i` + tokens cross-attend to slots `j <= i` | **YES `[PROOF]`** (reduces to #2/#3; *unsafe* if slot $j$ mixes tokens $>j$!) | Yes | Same as #2/#3 |
| **6. Chunked prefix-causal workspace** *(see Appendix C)* | Partition sequence into $n/C_{\text{blk}}$ chunks; chunk $c$ updates $(C_c, B_c)$ reading strictly chunks $< c$ | **YES `[PROOF]`** (strictly causal at chunk boundary; intra-chunk lags $\le C_{\text{blk}}-1$) | **Yes!** (GPU/TPU-friendly!) | $O(n^2 R d_w / C_{\text{blk}})$ (**`4.2–5.3×` cheaper** at $C_{\text{blk}}=16\text{--}64$!) |

**Theorem 3 (Causal Non-Leakage of Topology 2 — Prefix-Specific Causal Workspace).** `[PROOF]`
Assume $X = (x_1,\dots,x_n)$ and $X' = (x_1,\dots,x_i, x'_{i+1},\dots,x'_n)$ agree on the prefix $\le i$. Claim: for all $k \ge 0$ and all $j \le i$, $Z_j^{(k)}(X) = Z_j^{(k)}(X')$.
*Proof (by induction on $k$):*
- *Base case ($k=0$):* $H_j^{(0)}$ is a pointwise embedding (or causal Prelude output), so $H_j^{(0)}(X) = H_j^{(0)}(X')$ for $j \le i$. $C_j^{(0)}, B_j^{(0)}$ cross-attend exclusively to $H_{\le j}^{(0)}$, hence agree for $j \le i$.
- *Inductive step:* Assume $Z_j^{(k)}(X) = Z_j^{(k)}(X')$ for all $j \le i$.
  - Step 1 ($\operatorname{TF}$ with causal mask $M_{\text{causal}}$): $\widetilde{H}_j^{(k)}$ depends only on $H_{\le j}^{(k)}$, hence agrees for $j \le i$.
  - Step 2 ($\text{T}\to\text{W}$): $M_j^{(k)}$ is pointwise in $(\widetilde{H}_j^{(k)}, H_j^{(0)})$, and causal cross-attention at position $j$ reads only $M_{\le j}^{(k)}$; hence $u_j$ agrees for $j \le i$.
  - Step 3 (transition + $Q$ + $\Pi_{\mathcal{B}}$): operates **strictly pointwise across sequence index $j$** (self-attention only across registers $m_b, m_c$ *within* position $j$!), hence $(C_j^{(k+1)}, B_j^{(k+1)})$ agrees for $j \le i$.
  - Steps 4–5 (optional exploration/pruning): valid **iff** candidate scoring/dedup/pruning operates per position $j$ (global cross-position batch dedup would leak future positions!).
  - Step 6 ($\text{W}\to\text{T}$): position $j$ reads only $U_j^{(k+1)}$ and $\widetilde{H}_j^{(k)}$, hence $H_j^{(k+1)}$ agrees for $j \le i$.
- *Corollary (Warning against `RunningNorm` in training!):* Batch-normalizing or `RunningNorm`-updating statistics across positions $1\dots n$ during training creates a mild training-time dependence on future positions (not at eval if buffers are frozen!). Use **`RMSNorm` / `LayerNorm`** per token position, **not** batch/sequence-averaged statistics, for strict causality. $\square$

*(Special exception where Topology 1 **is** causally valid: **prompt-only prefill** where all prompt tokens $1\dots P$ are given prior to generation and no NTP loss is computed on positions $< P$ — exactly how `BitWalkThinkingCore` works!)*

### 4.D Stability Analysis (Continuous and Discrete Separately!)

#### 1. Continuous Stream Stability `[PROOF]`
Consider the residual update $z^{(k+1)} = z^{(k)} + \alpha G_\theta(z^{(k)})$ (where $G_\theta$ is Lipschitz with constant $L_G$ on the state domain).
- **Perturbation bound (forward):** Let $\delta^{(k)} = \tilde{z}^{(k)} - z^{(k)}$. Then:
  $$\|\delta^{(k+1)}\|_2 \le (1 + |\alpha| L_G)\,\|\delta^{(k)}\|_2 \implies \|\delta^{(K)}\|_2 \le (1 + |\alpha| L_G)^K \|\delta^{(0)}\|_2 \le e^{|\alpha| L_G K} \|\delta^{(0)}\|_2.$$
- **Contractive condition (fixed-point stability):** If $J_k = I + \alpha \frac{\partial G_\theta}{\partial z}\big|_{z^{(k)}}$ has spectral norm $\|J_k\|_2 \le \rho < 1$, perturbations decay exponentially ($\|\delta^{(K)}\|_2 \le \rho^K \|\delta^{(0)}\|_2$). **Crucial warning:** In `RMSNorm`-wrapped blocks, $\operatorname{RMSNorm}$ guarantees **bounded forward norm** ($\|z^{(k)}\|_2 \le \sqrt{d}\,\|\gamma\|_\infty$), **NOT** a small Jacobian. Its norm is at most $\|\gamma\|_\infty / \sqrt{\|x\|^2/d + \varepsilon} \le \|\gamma\|_\infty/\sqrt{\varepsilon}$. It grows like $\sqrt{d}/\|x\|$ while $\|x\| \gg \sqrt{d\varepsilon}$, then levels off at the finite value $1000\,\|\gamma\|_\infty$ for $\varepsilon = 10^{-6}$, reached at $x = 0$. It does not diverge.
- **Backward gradient bound (shared weights $\theta$):**
  $$\frac{\partial \mathcal{L}}{\partial z^{(0)}} = \frac{\partial \mathcal{L}}{\partial z^{(K)}} \prod_{k=0}^{K-1} J_k, \qquad \left\|\frac{\partial \mathcal{L}}{\partial z^{(0)}}\right\|_2 \le \left(\prod_{k=0}^{K-1} \|J_k\|_2\right) \left\|\frac{\partial \mathcal{L}}{\partial z^{(K)}}\right\|_2$$
  - If $\|J_k\|_2 > 1$ across $K=28$ iterations (e.g. `1.15^28 = 50.1×`): **exploding gradients** (unless residual gate $|\alpha| \le c / K$ — e.g. DeepNet / Fixup-style $\alpha = O(1/\sqrt{2K})$ or learnable $\tanh(g)$ init near 0).
  - If $\|J_k\|_2 < 1$ across $K=28$ iterations (e.g. `0.8^28 = 0.0019×`): **vanishing gradients** — early iterations receive near-zero learning signal without **deep supervision** (loss applied at intermediate $k$)!
  - **Parameter-gradient sharing hazard:** $\frac{\partial \mathcal{L}}{\partial \theta} = \sum_{k=0}^{K-1} \frac{\partial \mathcal{L}}{\partial z^{(k+1)}} \frac{\partial F_\theta(z^{(k)})}{\partial \theta}$. Summed over $K=28$ steps, gradient variance grows while optimal step direction mixes early-iteration (parsing) and late-iteration (refinement) objectives—often requiring smaller LR and gradient clipping.
- **Note on fixed points vs. algorithmic orbits:** If the *same* map is applied at every step and is a global contraction, all paths approach one fixed point, which rules out counting or traversal orbits. With an input that changes per step this argument does not apply, but a contraction still forgets its starting state. Stability of *orbits* requires **Lyapunov-bounded trajectories** (`RMSNorm` + gated residual `g_c`), not global contraction!

#### 2. Discrete Stream Stability `[PROOF + ASSUMPTION]`
Discrete codes live on the finite hypercube $\{0,1\}^{64 m_b}$, so **state norm is identically bounded ($\|\operatorname{Enc}(B^{(k)})\|_2 = \sqrt{m_b}$) for all $k \to \infty$**. Explosion is impossible; instead, stability fails in two completely different ways:
1. **Forward boundary sensitivity (bit-flip cliff):** For any pre-activation logit vector $z = z^\star + \eta$ perturbed by noise $\eta \in \mathbb{R}^{64 m_b}$:
   - **Zero-error snapping condition `[PROOF]`:** Define the **logit margin** $\mu(z^\star) = \min_j |z_j^\star|$. If $\|\eta\|_\infty < \mu(z^\star)$, then $\operatorname{sign}(z_j^\star + \eta_j) = \operatorname{sign}(z_j^\star)$ for all $j$, so **$Q(z^\star + \eta) = Q(z^\star)$ identically**—error drops to **exact zero** at every iteration!
   - **Cascade condition:** Conversely, if a single bit $j$ crosses $0$ ($|\eta_j| > |z_j^\star|$), then $\|V_B - V_B^\star\|_2 = 0.25\sqrt{d_{\text{code}}}$ (scaled input jump). Over $K$ steps, a bit-flip error is **discontinuous** (either `0` or full symbol jump, never infinitesimally small).
2. **Backward STE instability `[ASSUMPTION / Yin et al. ICLR 2019]`:**
   Let $\tilde{J}_k = \frac{\partial \tilde{z}^{(k+1)}}{\partial z^{(k)}}$ use surrogate derivative $\sigma'(z_j / \tau_b)$.
   - **Population descent requirement:** $\langle \mathbb{E}[\tilde{\nabla}\mathcal{L}(\theta)], \nabla \mathcal{L}_{\text{pop}}(\theta) \rangle > 0$.
   - **Recurrent product amplification:** Over $K$ iterations, $\prod_{k=0}^{K-1} \tilde{J}_k$ compounds angular bias between the surrogate and true discrete dynamics. At $K=1\text{--}4$, coarse gradient typically stays aligned if `mean|z| ∈ [1.5, 4.0]`; at $K=28$ **without intermediate supervision**, $\sigma'(z) \in (0, 0.25]$ gives a factor of at most $(0.25)^{28} \approx 10^{-17}$ on purely discrete paths *if all other weights have unit gain*. The code also multiplies logits by 3, so one quantizer contributes up to $0.75$ times the gain of the layers around it.
   - **Design motivation `[HYPOTHESIS]`:** This is a reason, not a proof, for letting the **continuous residual stream $(H^{(k)}, C^{(k)})$ run in parallel with $B^{(k)}$**: near the identity, its Jacobian can carry gradients over many loops.

### 4.E Exact Composition by Induction `[PROOF]`
**Theorem 4 (Exact Algorithmic Homomorphism).** Let $\mathcal{S}$ be a discrete task state space, $\mathcal{O}$ an operation alphabet, $T: \mathcal{S}\times \mathcal{O} \to \mathcal{S}$ the true transition, and $E: \mathcal{S} \to \mathcal{B}$ an injective encoder ($\exists E^{-1}$ on $E(\mathcal{S})$). Assume:
$$\text{(H1) Base:} \quad B^{(0)} = E(s_0) \qquad \text{(H2) Equivariance:} \quad \widehat{T}(E(s), o) = E(T(s, o)) \quad \forall s \in \mathcal{S},\, o \in \mathcal{O}$$
where $\widehat{T}$ is the discrete transition induced by one step of $F_\theta$ (with operation $o_k$ extracted without error from $M$). **In the hybrid cell one step also depends on $C$, $H$ and earlier positions, so such a $\widehat{T}$ exists only if (H2) holds in every context that occurs** (Theorem 4 of the foundations). Then for **every** sequence $(o_0, \dots, o_{K-1}) \in \mathcal{O}^K$ of **arbitrary length $K$**:
$$B^{(K)} = E\bigl(T(\cdots T(T(s_0, o_0), o_1)\cdots, o_{K-1})\bigr) \quad \text{and} \quad E^{-1}(B^{(K)}) = s_K.$$

*Proof:* Base case $k=0$ holds by (H1). Inductive step: assume $B^{(k)} = E(s_k)$. Then by (H2), $B^{(k+1)} = \widehat{T}(B^{(k)}, o_k) = \widehat{T}(E(s_k), o_k) = E(T(s_k, o_k)) = E(s_{k+1})$. Applying $E^{-1}$ yields $s_K$. $\square$

**Why high training accuracy does NOT imply (H2) `[CRITICAL CAVEAT]`:**
1. Training only checks $\widehat{T}(E(s), o) = E(T(s, o))$ on an empirical subset $\mathcal{D}_{\text{train}} \subset \mathcal{S}\times\mathcal{O}$ of measure $\approx 0$ (never "$\forall s \in \mathcal{S}, o \in \mathcal{O}$").
2. **Small step errors add up:** if each step fails with probability at most $p$, all $K$ steps are right with probability at least $1 - Kp$. Only if the steps are independent is it $(1-p)^K$: $(0.999)^{28} = 97.2\%$, $(0.99)^{28} = 75.5\%$, $(0.95)^{28} = 23.8\%$.
3. **Hidden non-Markovian leakage via $C^{(k)}$ or $H^{(k)}$ breaks (H2):** If $\widehat{T}$ depends on continuous residue or prompt-position artifacts instead of *only* $(B^{(k)}, o_k)$, then compositions unseen in training shift off-manifold—the exact failure observed in LoopLM diagnostics ("depth without composition") and `semantic_codec` (`91.4%` new → `9.0%` 6-ops).
4. Theorem 4 also requires **exact injectivity** of $E$ (no hash collisions on $\mathcal{S}$) and **exact readout of $o_k$** (which fails on unseen English wordings!).

### 4.F Termination `[PROOF]`
**Theorem 5 (Hard Computational Bound).** With hard cap $K_{\max} \in \mathbb{N}$ (`K_max = 28`), maximum candidate bank $W_{\max}$, and loop counter $k \in \{0,\dots,K_{\max}-1\}$ terminating when $k+1 = K_{\max}$ OR `halt(Z^{(k+1)}) = True`:
1. Every forward pass terminates in **at most $K_{\max}$ cell invocations** and at most $K_{\max} \cdot W_{\max} \cdot G$ transition evaluations. `[PROOF: strictly increasing finite integer loop]`
2. **Halting ≠ Correctness:** A learned confidence score $h_k = \sigma(g_\phi(Z^{(k)}))$ provides **zero guarantee** that $Z^{(k)}$ is correct when $h_k > \tau_{\text{halt}}$ (calibration error, shortcut halting, or overconfident OOD failure). Exact correctness at termination requires **either** (a) an external/exact state verifier $v(B^{(k)}, X) \in \{0,1\}$ (available only in verifiable domains like AST/arithmetic/puzzles), **or** (b) proof of Theorem 4's assumptions (unavailable for free-form language).

### 4.G Exploration and Pruning Guarantees `[PROOF]`
**Theorem 6 (Safe Elimination Criterion).** Let $f^*(y) \in \mathbb{R}$ be the optimal achievable terminal score of any descendant reachable from hypothesis $y$ within the remaining $K_{\max} - k$ steps. Eliminating $y$ from candidate bank $\mathcal{E}$ is **provably safe** (cannot drop a strictly optimal trajectory) **if at least one of these holds** (sufficient, not necessary):
1. **Exact verification failure:** An exact verifier proves $y$ violates an irreversible hard constraint ($f^*(y) = -\infty$; e.g., deadlocked Sokoban push or invalid syntax prefix).
2. **Exact state dominance (memoization):** $\exists y' \in \mathcal{E}_{\text{kept}}$ with identical Markov state $Z(y) = Z(y')$ (exact equality on $(H, C, B)$ — **note:** equality on $B$ alone is **NOT** sufficient if $C$ differs!) and cumulative path score $g(y') \ge g(y)$.
3. **Admissible upper bound ($A^*$/branch-and-bound):** $\exists$ a provably admissible bound $U(y) \ge f^*(y)$ and a complete solution $y_{\text{best}}$ with $f(y_{\text{best}}) > U(y)$.

**Corollary (Honest Label for Neural Pruning):** `[PROOF]`
When $V_{\theta_{\text{val}}}(y)$ is a *learned* value head without a proven error bound, **$V_\theta$ plus a margin is not known to be admissible**. Other admissible bounds may exist: with rewards at most $r_{\max}$, the constant $r_{\max}$ is one, though it prunes nothing. Likewise, **diversity-aware pruning** (maximizing $\text{score}(y) - \lambda\,\text{sim}(y, \text{kept})$) can provably discard the optimal candidate $y^\star$ if $y^\star$ sits close in distance $D$ to a slightly higher-scoring suboptimal neighbor! Therefore:
- **Exact duplicate pruning (when $C$ is deterministic/shared and $B_i = B_j$)** and **hard-constraint verifier pruning** are **GUARANTEED safe** (under state-sufficiency assumption).
- **Top-$k$ neural pruning, learned-value pruning, confidence pruning, and diversity-aware pruning** are strictly **HEURISTIC**.

---

## 5. 28-Layer Recurrent Architecture Comparison

First, **disambiguate terminology** — never conflate these four quantities:
- **Distinct parameterized layers ($L_{\text{param}}$):** Unique weight matrices stored in VRAM.
- **Effective layer applications ($L_{\text{eff}}$):** Total sequential Transformer layer executions per token (e.g., $4 \times 7 = 28$).
- **Recurrent cell iterations ($K$):** Number of times the unified cell $F_\theta$ executes (in Design B, $K=7 \Rightarrow L_{\text{eff}} = 28$).
- **Wall-clock latency multiplier:** Includes non-TF BitWalk overhead, memory traffic, and kernel launch overhead (not strictly linear in $L_{\text{eff}}$).

All four designs below use Qwen2.5-Coder-0.5B's exact per-layer geometry (`d=896, I=4864, H_q=14, H_kv=2, dh=64, V=151936` tied, `14.91M` params/layer, `emb=136.13M`), plus the `4.88M`-param BitWalk unified workspace adapter (`d_w=256, m_b=4, m_c=4`).

| Metric (`L=512, B=1`, BF16 weights) | **Design A: 1 Cell × 28** ($L_p=1, K=28$) | **Design B: 4-Layer × 7** ($L_p=4, K=7$) | **Design C: 28 Distinct** ($L_p=28$, non-rec ref) | **Design D: Qwen24 (`10 + 4×2 + 10`)** ($L_p=24, K=2$) |
|---|---:|---:|---:|---:|
| **Distinct TF layers** | 1 | 4 | 28 | 24 (all pretrained!) |
| **Effective TF layers ($L_{\text{eff}}$)** | 28 | 28 | 28 | 28 (`24` at $K=1$, `36` at $K=4$) |
| **Total params** | **`155.92M`** | **`200.66M`** | **`553.68M`** | **`498.91M`** |
| **Trainable params (mode)** | `155.92M` (full) | `200.66M` (full) | `553.68M` (full) | **`6.34M`** (mid-4 LoRA+BW) / **`13.68M`** (all LoRA+BW) |
| **BF16 weights** | `0.31 GB` | `0.40 GB` | `1.11 GB` | `1.00 GB` |
| **FP32 AdamW+grad (lower bound)** | `2.49 GB` | `3.21 GB` | `8.86 GB` (tight!) | **`0.10–0.22 GB`** (LoRA+BW) |
| **Fwd FLOPs (`L=512`, seq-ws)** | `~501 GF` *(28× BW!)* | **`455.7 GF`** *(7× BW)* | `~440.7 GF` *(no BW)* | **`445.0 GF`** *(2× BW)* |
| **Fwd FLOPs (`L=512`, per-tok causal)** | `~756 GF` *(28× BW!)* | **`519.6 GF`** *(7× BW)* | `~440.7 GF` *(no BW)* | **`463.2 GF`** *(2× BW)* |
| **Retains pretrained Qwen?** | **No** (scratch only) | **No** (scratch only) | Partial (requires adding 4 layers) | **YES — exact identity at $K=1$, $\alpha=0$!** |
| **Training stability** | **Worst** (28× shared-weight + 28× STE!) | Moderate (7× shared-weight; Huginn-like) | Best (standard Transformer) | **Best recurrent** (only $K=2\text{--}4$ loops, strong init) |
| **Inference latency overhead** | High (28 BW serial steps) | Moderate (7 BW steps) | Baseline (`1.0×` at 28L) | Lowest (`1.03–1.23×` vs Qwen24 at $K=1,2$) |
| **Impl. complexity** | Low | Low | Low | Low–Moderate (loop slices `layers[10:14]`) |

### Analysis & Recommendation
- **Reject Design A (1 cell × 28)** for Prototype 1: executing BitWalk quantization **28 times per token** inflates BW overhead to `~42%` of total FLOPs (per-token causal!) and compounds STE bias 28× through a single layer's weights.
- **Reject Design C (28 distinct layers)** as a primary proposal (keep only as a **matched non-recurrent baseline**): no weight sharing, no adaptive depth, and `9.97 GB` full-AdamW lower bound barely leaves room on a 12 GB RTX 5070.
- **Dual Recommendation:**
  - **For retrofitting `Qwen2.5-Coder-0.5B-Instruct` (Primary Prototype 1 — Section 18):** **Design D (`10 + 4×K + 10`)**, because it preserves **100%** of pretrained knowledge at $K=1, g_{\text{out}}=0$, hits **28 effective layers at $K=2$**, trains comfortably in `~1.2 GB` weights+optimizer (`LoRA+BW`), and tests depth extrapolation ($K=1,2,3,4,7$) with zero scratch-pretraining cost!
  - **For clean *from-scratch* algorithmic studies (no pretrained confounder):** **Design B (`4-layer × K`, $K=7 \Rightarrow 28$)**, where `200.66M` params (`3.61 GB` weights+AdamW) fits easily on the RTX 5070 12 GB and isolates true weight-shared recurrence.

*Note on the "28-layer" question:* Define **"28 layers" explicitly as `L_eff = 28` effective Transformer layer applications** (with $K=7$ cell iterations in Design B, or $K=2$ middle-stack loops in Design D). Do **not** conflate 28 effective layers with 28 quantized BitWalk transitions—fewer, cleaner BitWalk transitions per token (1 per 4 TF layers) sharply reduces STE bias amplification!

---

## 6. Adaptive Recurrent Depth and Loop Skipping ($K_{\max} = 28$)

Evaluate 7 strategies for allocating depth $k \le K_{\max}$:

| Strategy | Stopping Rule | Trainable? | Handles Discrete $B$? | Risk / Failure Mode |
|---|---|---|---|---|
| **1. Fixed depth** | Run exact $K$ | No | Yes | Wastes compute on easy tokens; under-computes hard ones |
| **2. Learned halting** | Stop when $h_k = \sigma(g_\phi(Z^{(k)})) > \tau$ | Yes | Yes (emit $Z^{(k^\star)}$) | Immediate collapse to $k=1$ without prior! |
| **3. ACT (Graves, 2016)** | Accumulate $\sum h_k \ge 1 - \epsilon$; **weighted avg** state | Yes | **Poor!** Averaging `int64` encodings produces invalid hybrid codes | Biased gradients; mixes incompatible states |
| **4. PonderNet (Banino, 2021)** | Sample/expectation under geometric prior $p_{\text{geom}}(\lambda_p)$ | Yes | **Yes!** Expectation over *losses* $\sum p_k \mathcal{L}(Z^{(k)})$, *not* averaged states! | High cost if unrolling all $K_{\max}=28$ in training |
| **5. Confidence-based** | Stop when LM-head max-prob / neg-entropy $> \tau$ | Post-hoc | Yes | **Confident-but-wrong shortcut** (OOD overconfidence) |
| **6. Value-based** | Stop when $\Delta V = V(Z^{(k)}) - V(Z^{(k-1)}) < \epsilon$ | Yes | Yes | Value head exploits surface cues; noisy delta |
| **7. Residual-change** | Stop when $\|C^{(k)} - C^{(k-1)}\| < \epsilon \;\wedge\; B^{(k)} = B^{(k-1)}$ | Post-hoc | **Very clean!** Detects exact discrete fixed point | Can halt prematurely on a 2-cycle or plateau |

### Mathematical Computation Budget & Regularization
Following **PonderNet** (`arXiv:2107.05407`) + **Ouro** (`arXiv:2510.25741`) + **LoopFormer** (`arXiv:2602.11451`):
- Conditional halt probability $h_k = \sigma(g_\phi(Z^{(k)})) \in (0,1)$, survival probability $S_{k-1} = \prod_{j=1}^{k-1}(1 - h_j)$, unconditional stopping mass:
  $$p_k = S_{k-1} h_k \;\;(1 \le k < K_{\max}), \qquad p_{K_{\max}} = S_{K_{\max}-1} \qquad \Bigl(\sum_{k=1}^{K_{\max}} p_k = 1\Bigr).$$
- Expected compute budget: $\mathbb{E}[K] = \sum_{k=1}^{K_{\max}} k\,p_k \in [K_{\min}, K_{\max}]$.
- **Preventing immediate termination ($k=1$ collapse) & unnecessary looping ($k=K_{\max}$):**
  $$\mathcal{L}_{\text{halt}} = \sum_{k=1}^{K_{\max}} p_k\,\mathcal{L}_{\text{task}}(Z^{(k)}) + \beta_{\text{KL}}\,D_{\text{KL}}\bigl(p \;\|\; p_{\text{geom}}(\lambda_p)\bigr) - \beta_H\,H(p)$$
  plus hard constraint $h_k \equiv 0$ for $k < K_{\min}$ (e.g., $K_{\min} = 2$).
  - $D_{\text{KL}}(p \| p_{\text{geom}})$ prevents looping to $K_{\max}$ on trivial inputs (PonderNet).
  - $-\beta_H H(p)$ (entropy bonus, Ouro) prevents early collapse to $p_1 = 1$.
  - **Multi-depth coverage (LoopFormer shortcut-consistency):** Sample target budget $K_{\text{train}}$ uniformly (or log-uniformly) from $\{1, 2, 4, 7, 14, 28\}$ during training and condition step updates optionally on residual budget or ensure intermediate states are directly supervised so **early exit yields valid answers, not gibberish**.
- **Granularity (per token vs. per sequence vs. per hypothesis):**
  - *Per-token halting* causes **ragged batches & dynamic tensor shapes**, breaking CUDA Graphs and forcing `max_i K_i` wait latency within a batch step!
  - *Per-sequence halting* keeps all $n$ positions synchronized for prefill, enables **clean CUDA Graph bucket dispatch** (`K ∈ {1,2,4,7,14,28}`), and matches **Prototype 1's hardware-efficiency priority**!
  - *Per-hypothesis halting* (freezing halted beams while others keep iterating) belongs exclusively to Stage E exploration.
- **Stop interaction with exploration:** Do not let an unverified single-beam halt terminate global exploration early; terminate exploration only when *all* alive beams hit `HALT` / exact verifier success, or `k = K_max`.

---

## 7. Latent-Space Exploration

Maintain $A^{(k)} = \{(C_w^{(k)}, B_w^{(k)})\}_{w=1}^W$ sharing a **single** Transformer hidden stream $H^{(k)}$ (sharing $H$ cuts KV/backbone cost by $W\times$!).

### Three Candidate-Generation Mechanisms

| Mechanism | Concrete Formula | Correctness Assumption | Extra Compute | Training Difficulty | Failure Modes |
|---|---|---|---|---|---|
| **A. Deterministic top-$k$ branching** | Branch each survivor with $G$ learned embeddings $e_1,\dots,e_G$ (`thinking_core.py:161`) or top-$G$ symbol flips on the lowest-margin bits $\{j : |z_j| \text{ smallest}\}$ | True alternative lies within learned branch subspace or low-margin bit flips | Exact $W \cdot G$ workspace passes | Low–Moderate (needs winner-takes-all + diversity loss so branches specialize) | **Branch collapse** (all $G$ branches output identical `B`); low-margin bits may just be noise |
| **B. Stochastic latent exploration** | Draw $G-1$ Gumbel-ST samples around $z^{(k+1)}$ (`greedy_first=True`, `latent_tree.py:53-55`) + $\sigma_c \epsilon$ on $C^{(k+1)}$ | Optimal transition has non-zero probability under sampling temp $\tau$ | $W \cdot G$ workspace passes + Gumbel RNG | Moderate (score-function / value head calibration required) | High variance; duplicate draws wasted on high-confidence peaks |
| **C. Diversity-aware generation** | Sequential group-wise generation (adapting **Diverse Beam Search**, Vijayakumar et al., 2016/2018): penalize $z_g$ via $-\lambda\,\operatorname{sim}(v_g, \{v_{<g}\})$ or `SubtractiveMatrixGrader` (`latent_tree.py:127`) | Distinct solutions are separated in $(B, C)$ space (not merely distinct bit encodings of same meaning!) | $O(G^2 R d_w)$ sequential repulsion | Moderate–High (tuning $\lambda$; avoiding invalid repulsion targets) | Pushes candidates into **valid-syntax garbage** purely to maximize Hamming distance! |

### Distinguishing Genuine Hypotheses from Numerical Variations
This is the **#1 unaddressed trap** in latent search:
- **Numerical variation:** Two candidates $(B_1, C_1)$ and $(B_2, C_2)$ with `B_1 == B_2` and `cos(C_1, C_2) > 0.99`, OR differing in a single noise bit that decodes to the **same** downstream prediction/next-token distribution.
- **Concrete operational test (behavioral equivalence, inspired by bisimulation/PSRs!):**
  Two hypotheses $y_1, y_2$ are **genuinely distinct** iff:
  $$\text{JS}\bigl(P_{\text{LM}}(\cdot \mid H, y_1)\;\|\; P_{\text{LM}}(\cdot \mid H, y_2)\bigr) > \delta_{\text{JS}} \quad \text{OR} \quad \text{VerifierOutcome}(y_1) \neq \text{VerifierOutcome}(y_2)$$
  (At training/audit time; at inference, exact `unique_thoughts` on `B` catches discrete clones cheaply, while `d_C(C_i, C_j)` catches continuous duplicates—**but remember BitWalk's own prior result (`README.md:54`): tree search over hidden thoughts gave `82.4%` vs `82.4%` single-path!** Never assume $W > 1$ helps until verified against a compute-matched $W=1$ baseline!)

---

## 8. Latent-Space Hypothesis Pruning

Define combined discrete–continuous distance:
$$D(z_i, z_j) = \lambda_b\,\frac{d_H(B_i, B_j)}{64 m_b} + \lambda_c\,\bigl(1 - \cos(C_i, C_j)\bigr), \qquad \lambda_b, \lambda_c \ge 0,\;\lambda_b+\lambda_c=1.$$
*(Compare alternatives: exact bit-equality indicator $\mathbf{1}[B_i \neq B_j]$ for discrete deduplication; learned behavioral distance $d_\psi(z_i, z_j) \approx \text{JS}(P(\cdot|z_i) \| P(\cdot|z_j))$ trained offline to measure functional difference rather than bit Hamming distance.)*

### Safety Classification of Pruning Methods

| Method | Rule | **Mathematically Safe?** | Key Condition / Flaw |
|---|---|---|---|
| **1. Top-$k$ pruning** | Keep highest $W$ by $V_\theta(z_i)$ | **Heuristic** | Discards late-blooming paths whenever $V_\theta$ misranks intermediate states |
| **2. Diversity-aware pruning** | Greedy max of $V_\theta(z_i) - \lambda \max_{j \in S} (1 - D(z_i, z_j))$ | **Heuristic** | Can drop the *unique* optimal path if near a slightly higher-scored decoy |
| **3. Dominance pruning** | Drop $i$ if $\exists j$: same Markov state $(B_j=B_i, C_j \approx C_i)$ & $g(j) \ge g(i)$ | **Safe iff** state is truly Markov-sufficient & exact equality | Dropping on $B_j=B_i$ alone is **unsafe** when $C_j \neq C_i$! |
| **4. Exact-verifier pruning** | Drop $i$ if $v_{\text{hard}}(B_i, X) = \text{INVALID}$ (irreversible) | **Guaranteed Safe** `[PROOF]` | Requires sound, irreversible constraint checker (e.g., syntax/deadlock) |
| **5. Admissible-bound pruning** | Drop $i$ if $U(z_i) < f(z_{\text{best}})$ where $U(z_i) \ge f^*(z_i)$ | **Guaranteed Safe** `[PROOF]` | A learned $U$ has no such guarantee without a proven error bound |

**Cheap regeneration of discarded candidates:** In a deterministic discrete branching scheme (top-$G$ low-margin flips), you can reconstruct pruned children cheaply **only** by storing `(parent_id, flip_mask)` (`~16 B`) and recomputing the transition—cheaper in RAM than keeping full continuous $C$ tensors, though trading compute if backtracking is triggered.

**Candidate-bank memory & FLOP cost** (`d_w=256, m_b=4 int64, m_c=4×256 BF16` → **`2,080 B`** per state; Design B `4L × K=7, L=512, B=1`, shared $H$):

| Candidates $W$ | Seq-Level Bank/item | Causal Per-Tok Bank (`L=512`, `7K`, `B=1`) | Same Bank (`B=16`) | Per-Tok `7K` Total FLOPs (`L=512`) | `W`-Overhead vs `W=1` |
|---:|---:|---:|---:|---:|---:|
| **`W=1`** | `2.0 KB` | `7.5 MB` | `0.12 GB` | `519.6 GF` | `1.00×` |
| **`W=2`** | `4.1 KB` | `14.9 MB` | `0.24 GB` | `583.5 GF` | `1.12×` |
| **`W=4`** | `8.1 KB` | `29.8 MB` | `0.48 GB` | `711.5 GF` | `1.37×` |
| **`W=8`** | `16.2 KB` | `59.6 MB` | `0.95 GB` | `967.4 GF` | `1.86×` |
| **`W=16`** | `32.5 KB` | `119.3 MB` | `1.91 GB` | `1,479.3 GF` | `2.85×` |

*(If $H$ is **not** shared—full beam KV cache across 4 layers at `L=1024`—add `2.10 MB × W` per item for KV alone, plus `W×` full Transformer FLOPs!)*

---

## 9. Latent Dimension Pruning (Distinct from Hypothesis Pruning!)

**Goal:** Identify and remove redundant *workspace coordinates* (unused bits, correlated discrete registers, redundant continuous slots) rather than candidate trajectories.

| Technique | Target | Risk of Collapse / Caveat |
|---|---|---|
| **Effective rank & SVD monitoring** | $\operatorname{erank}(\Sigma) = (\sum \sigma_i)^2 / \sum \sigma_i^2$ on `B` bits & `C` slots | Diagnostic first! (`semantic_codec`: `erank=49.5/256` at 10k, `12.0/256` at 4k) |
| **Structured sparsity / Group-lasso** | Penalize $\sum_r \|W_{:,r}\|_2$ on slot/register columns | **Dangerous** when combined with STE — accelerates dead-bit lock-in! |
| **Learned channel/slot gates** | $\sigma(\gamma_r)$ with L0/concrete penalty | Easily collapses all slots to 0 during residual bypass |
| **Low-rank factorization** | Factor $W_{\text{trans}} = UV$ or shrink $d_w: 256 \to 128$ | Cleanest static pruning; zero dynamic shape overhead |
| **Dynamic register allocation** | Only activate $m_b^{\text{eff}} \le m_b$ registers by complexity | Breaks static CUDA Graph shapes unless padded/masked |

**Strict Recommendation:** **Do NOT combine dimension pruning with hypothesis pruning or Prototype 1.** Given BitWalk's *existing* low-effective-rank failures (`12–49/256` bits!), the current problem is **under-utilization**, not excess capacity. First measure `erank`, singular-value spectra of $C$, and per-register mutual information on a working Prototype 1; only introduce dimension pruning in a **later prototype** if `erank` stays healthy and ablations prove surplus slots exist.

---

## 10. Adversarial Literature & Novelty Audit

| Architecture / Work | Year / Source | Recurrent State | Shared Weights | Memory Mechanism | Multi-Hypothesis Exploration | Depth Allocation | Key Difference vs. Proposed Unified BitWalk Cell |
|---|---|---|---|---|---|---|---|
| **Universal Transformer** | 2018/ICLR'19 (`arXiv:1807.03819`) | Full $H \in \mathbb{R}^{n\times d}$ | All layers shared across depth | Full causal/enc-dec self-attn | None | Per-token ACT (weighted avg) | Pure continuous, whole-model sharing; ACT averages states (incompatible with discrete `B`). |
| **ACT** | 2016 (`arXiv:1603.08983`) | RNN hidden state | RNN cell | Hidden vector | None | Sigmoid halt accumulation | Biased gradients, state averaging; pioneering halting primitive only. |
| **PonderNet** | 2021 (`arXiv:2107.05407`) | RNN/Conv/TF state | Cell weights | Cell state | None | Geometric-prior probabilistic halt | Trains halting via *expected loss* (compatible with discrete `B`!), no discrete registers. |
| **Transformer-XL** | 2019 (`arXiv:1901.02860`) | Frozen prev-segment $H$ | No (depth unshared) | Segment-level KV cache + rel. pos | None | Fixed depth | Recurrence across *sequence segments*, not *thinking depth*; read-only memory. |
| **RMT** (Bulatov et al.) | 2022 (`arXiv:2207.06881`) | $m$ continuous `[MEM]` tokens | Segment backbone | Memory tokens passed segment→segment | None | Fixed depth per segment | Closest token-level analog to continuous $C$; no depth loop, no discrete snapping. |
| **Huginn** (Geiping et al.) | NeurIPS 2025 (`arXiv:2502.05171`) | Full-width $H$ (3.5B, 800B tok) | Core block looped $r$× | Prelude re-inject adapter + KV | None | Randomized $r$; zero-shot adaptive | Continuous full-width core trained from scratch; no discrete registers, high FLOPs/loop. |
| **Ouro / LoopLM** | 2025 (`arXiv:2510.25741`) | Full-width $H$ | Looped stack | Standard KV | None | Entropy-regularized adaptive exit | Pretrained continuous loops; recent diagnostics flag "depth without composition" shortcuts. |
| **Saunshi et al.** | ICLR 2025 (`arXiv:2502.17416`) | Full-width $H$ | $k$-layer block looped $L$× | Standard KV | None | Fixed $L$ | Proves looped $k\times L$ mimics CoT latent thoughts & beats $k$L on reasoning; continuous only. |
| **LoopFormer** (Jeddi et al.) | ICLR 2026 (`arXiv:2602.11451`) | Full-width $H$ | Looped block | KV + time/step-size conditioning | None | Elastic budget + shortcut consistency | Best existing recipe for variable-length trajectory training; continuous only. |
| **LOTUS** (Fan, Svete, Lee) | 2026 (`arXiv:2606.31779`) | Parallel padded latent blocks | Looped Transformer ($R$ iters) | Latent tokens + gold-CoT LM-head loss | None | Fixed/padded $R$ | Bridges latent–explicit CoT gap at 3B (`2.5–6.9×` faster thought phase) via *parallel CoT-token supervision*; continuous only. |
| **Coconut + Superposition** | 2024/NeurIPS'25 (`2412.06769`, `2505.12514`) | Last hidden state fed back | Full LLM | KV cache | Implicit superposition (single vector) | Curriculum/fixed ticks | Sequential token-time feedback; proves continuous superposition beats discrete single-path CoT on reachability ($O(D)$ vs $O(n^2)$). |
| **Diverse Beam Search** | 2016/AAAI'18 (`arXiv:1610.02424`) | Token sequence beams | Autoregressive LM | Beam KV caches | Group-wise Hamming/n-gram penalty | Sequence length | Operates over *text vocabulary*, not continuous/discrete latent states inside a layer. |
| **Discrete NAR** | ICML 2025 (`arXiv:2402.11628`) | Discrete + continuous node/edge states | GNN processor | Graph topology | None | Algorithmic steps | Achieves provable OOD correctness on CLRS via **stream separation + hard attention + hint supervision**; not an LLM. |
| **FSQ / LFQ / STE Theory** | 2019–2024 (`1903.05662`, `2309.15505`, `2310.05737`) | N/A (quantizers) | N/A | Implicit grid / binary codes | N/A | N/A | Eliminates VQ codebook collapse; Yin et al. prove STE needs positive correlation with population gradient. |
| **Grok 5 Beta (SpaceXSI)** | Publicly disclosed 2026 (`spacexsi.com`, secondary press reports) | Hidden states looped per token `[UNVERIFIED details]` | **Looped transformer** reusing same layers across sequential passes; `1.8T` baseline (`3.6T` recurrent variant in training) | `[NOT PUBLICLY DISCLOSED]` | `[NOT PUBLICLY DISCLOSED]` | `[NOT PUBLICLY DISCLOSED]` | Public disclosures confirm industrial scale viability of looped layers (trained on 220k GB300s, 100T tokens in 11 days, custom C++ stack). **No disclosed discrete registers, BitWalk workspace, or pruning.** Exact $K$, layer count, and internal equations are **proprietary / `[UNVERIFIED]`**. |

### Narrowest Potentially Novel Research Contribution (Honest Audit)
**Do NOT claim novelty for:** weight-shared Transformer loops, adaptive halting, causal workspace memory, binary LFQ/STE, stream separation, or beam diversity. All exist individually.

**The *only* narrow defensible contribution — if empirically demonstrated — is:**
> A **causally verified, unified recurrent Transformer cell** pairing **exact-RoPE factorized `int64` registers ($2^{64 m_b}$ implicit states)** with a **strictly separated continuous superposition scratchpad**, exchanged inside a looped Transformer block (or Qwen middle micro-stack) via **zero-initialized gated cross-attention** and **scale-guarded quantization**, yielding **provably causal, auditable, deduplicable discrete internal states** that outperform **compute- and parameter-matched continuous-only recurrent cells** on compositional / depth extrapolation.

If Arm D does **not** beat Arm C, **no novel contribution survives**.

---

## 11. RTX 5070 12 GB Computational Budget

All parameters, bytes, and FLOPs below are **calculated from exact `Qwen2.5-Coder-0.5B-Instruct` `config.json`** (`d=896, L=24, I=4864, H_q=14, H_kv=2, dh=64, V=151936`, tied emb; `14.912M`/TF layer; BitWalk workspace adapter `4.877M` params at `d_w=256, m_b=4, m_c=4`).

### 11.1 Calculated Lower Bounds — Weights & Optimizer States
*(Assumes BF16 inference weights `2 B/param`, FP32 AdamW master + `m` + `v` + grad = `16 B/param` for trainable params.)*

| Design | Total Params | Trainable Params | BF16 Weights | FP32 Opt + Grad | **Sum Lower Bound** |
|---|---:|---:|---:|---:|---:|
| **A. 1 cell × 28 (full)** | `155.92M` | `155.92M` | `0.31 GB` | `2.49 GB` | **`2.81 GB`** |
| **B. 4L × 7 (full)** | `200.66M` | `200.66M` | `0.40 GB` | `3.21 GB` | **`3.61 GB`** |
| **C. 28 distinct (full ref)** | `553.68M` | `553.68M` | `1.11 GB` | `8.86 GB` | **`9.97 GB`** *(OOM risk!)* |
| **D. Qwen24 (`10+4×K+10`), LoRA all-linear + BW** | `498.91M` | `13.68M` | `1.00 GB` | `0.22 GB` | **`1.22 GB`** |
| **D. Qwen24 (`10+4×K+10`), LoRA mid-4 + BW** | `498.91M` | `6.34M` | `1.00 GB` | `0.10 GB` | **`1.10 GB`** |

### 11.2 Critical Hidden Memory Trap — `lm_head` Logits (`V = 151,936`) `[CALCULATED LOWER BOUND]`
At `B = 16`, materializing full **FP32** cross-entropy logits `(B, L, V)` consumes:
- `L = 128`: `1.24 GB` (`BF16: 0.62 GB`)
- `L = 256`: `2.49 GB` (`BF16: 1.24 GB`)
- `L = 512`: **`4.98 GB`** (`BF16: 2.49 GB`)
- `L = 1024`: **`9.96 GB`** (`BF16: 4.98 GB` — **instant OOM** on 12 GB unless chunked!)

**Mandatory mitigation `[ENGINEERING GUARANTEE]`:** Always use **chunked cross-entropy with activation checkpointing** (as `scripts/thoughts.py:219` and `bitwalk/bridge.py:41` already do) or `logits_to_keep`, capping logits RAM to `~0.25 GB`.

### 11.3 Forward & Backward FLOPs — Design B (`4L × K`, Causal, `B=1, W=1`) `[ESTIMATE]`
*(Backward FLOPs $\approx 2\times$ forward without checkpointing, $\approx 3\times$ forward with per-loop activation checkpointing. Exact Qwen-24 baseline: `L=128: 92.3 GF`, `L=256: 186.0 GF`, `L=512: 377.7 GF`, `L=1024: 778.0 GF`.)*

| $L$ | `K=1` (4L) | `K=2` (8L) | `K=4` (16L) | `K=7` (28L) | `K=14` (56L) | `K=28` (112L) |
|---:|---:|---:|---:|---:|---:|---:|
| **`128`** *(seq-ws)* | `15.9 GF` | `31.9 GF` | `63.7 GF` | `111.6 GF` | `223.1 GF` | `446.2 GF` |
| **`256`** *(seq-ws)* | `32.1 GF` | `64.2 GF` | `128.4 GF` | `224.6 GF` | `449.3 GF` | `898.5 GF` |
| **`512`** *(seq-ws)* | `65.1 GF` | `130.2 GF` | `260.4 GF` | `455.7 GF` | `911.4 GF` | `1,822.9 GF` |
| **`1024`** *(seq-ws)* | `134.0 GF` | `267.9 GF` | `535.8 GF` | `937.6 GF` | `1,875.3 GF` | `3,750.5 GF` |

*(Causal **per-token** workspace adds `~2.7 GF` @ `L=128`, `5.5 GF` @ `L=256`, `11.3 GF` @ `L=512`, `23.6 GF` @ `L=1024` per iteration — **`0.71–0.73×` of one TF layer**, so `Design D` at `L=512`: `K=1` = `389.0 GF [1.03× Q24]`, `K=2` = **`463.2 GF [1.23× Q24]`**, `K=4` = `611.7 GF [1.62× Q24]`, `K=7` = `834.3 GF [2.21× Q24]`.)*

### 11.4 Activations & KV Cache (`28` Effective Layers, `B=16` Training / `B=1` Inference) `[ESTIMATE]`
*(Assumes Flash/SDPA attention without storing $L\times L$ softmax matrices; ~`49.5 KB/tok/layer` BF16 activations.)*

| $L$ | `B=16` Act, No Ckpt | `B=16` Act, Per-Loop Ckpt | `B=16` Per-Tok WS State (`K=7, W=1`) | `B=1` KV (Shared 24L / Unshared 28L / 48L) |
|---:|---:|---:|---:|---:|
| **`128`** | `2.91 GB` | `0.52 GB` | `0.03 GB` *(0.70 GB no ckpt)* | `1.57 / 1.84 / 3.15 MB` |
| **`256`** | `5.81 GB` | `1.04 GB` | `0.06 GB` *(1.41 GB no ckpt)* | `3.15 / 3.67 / 6.29 MB` |
| **`512`** | `11.63 GB` *(OOM!)* | **`2.07 GB`** | `0.12 GB` *(2.82 GB no ckpt)* | `6.29 / 7.34 / 12.58 MB` |
| **`1024`** | `23.25 GB` *(OOM!)* | **`4.14 GB`** | `0.24 GB` *(5.64 GB no ckpt)* | `12.58 / 14.68 / 25.17 MB` |

### 11.5 Unknown Runtime Overhead & Quantities Requiring Real GPU Measurement `[UNVERIFIED]`
- **Do NOT treat sums above as exact peak VRAM.** Unmodeled runtime overheads include: PyTorch CUDA caching allocator fragmentation (`0.3–1.2 GB`), cuBLAS/SDPA workspace buffers (`0.1–0.5 GB`), CUDA Graph private pools (`0.1–0.7 GB` per shape bucket; `kernel_speedup.md` measured `638 MB` for 64-step training graph!), Python/desktop compositor baseline (`~1.0–1.4 GB` observed on this RTX 5070), and Triton autotune buffers.
- **Keep `torch.cuda.set_per_process_memory_fraction(0.8)` (`~9.6 GB` cap).**
- **Must measure on actual RTX 5070 before scaling:** (1) wall-clock ms/tok for causal per-token workspace (`L=512, K=2,4,7`) eager vs CUDA-graphed; (2) real backward VRAM with chunked CE + loop checkpointing; (3) whether `fused_ste_bitpack` + `fused_int64_rope_embed` Triton kernels beat eager on `n × m_b` batched tensors (vs `1 × 2` in `thinking_core`).

### 11.6 Future TPU Mapping Note
- **Strengths for TPU (XLA/Pallas):** Fixed static shapes (`K` bucketed, static `W`, padded causal masks, `Design B/D` dense matmuls) map cleanly to TPU MXUs. Exact RoPE embedding reduces to a static table gather + sum.
- **Hazards for TPU:** Dynamic token-level halting (`while` loops / ragged masks), `int64` bitwise shifts (some older TPU/XLA paths emulate `int64` in two `int32`s at 2× cost — verify target TPU generation!), and host-callback verifiers. Prefer **two `int32` halves or `bfloat16`/`uint8` bit arrays** if targeting TPU later.

---

## 12. Candidate Training Curriculum (Do Not Execute Yet)

BitWalk's history (`semantic_codec` 4k failures, `latent_reasoning_must_use`) establishes that **end-to-end joint training from step 0 fails** (either gate bypass or STE low-rank saddle). Use a **5-stage gated curriculum** (only advance when the stage's quantitative gate passes!):

| Stage | What Turns On | Losses & Hyperparams | Gate to Advance |
|---|---|---|---|
| **A. Continuous unified cell** (~15% steps) | Full cell with $Q = \mathrm{id}$ (no hard snap!), fixed $K=2$ (`Design D`) or $K=4$ (`Design B`), $g_{\text{out}}$ starting at 0 | Standard NTP + task CE; **deep supervision** (weight `0.2` on intermediate $k$ LM-head/aux readout) | Loss descends cleanly; swapping $C$ drops accuracy ≥ 15% (proves cell is not bypassed!) |
| **B. Discrete representation alignment** (~25% steps) | Enable hard STE quantization $Q$ (`tau_b = 1.0`, $\gamma_z = 3.0$), zero-initialized discrete-to-cont coupling ramping smoothly | Task CE + **margin guard** (`mean|z| ∈ [1.5, 4.0]`) + **full-width `tanh(z/2)` decorrelation** (`0.1`) + **scale-invariant InfoNCE alignment** across equivalent views (NO soft-sigmoid BCE!) + **aux transition/step head** (training-only, dropped at eval; cf. LOTUS/Rosetta) | `mean|z| ∈ [1.5, 4.0]`, **`erank > 0.4 × 64 m_b`**, `EN↔EQ` flip < 10%, swapping $B$ drops accuracy ≥ 10% |
| **C. Recurrent-depth training** (~30% steps) | Randomize $K_{\text{train}} \sim \{1, 2, 4, 7\}$ (or $\{1, 2, 3, 4\}$ in D); add anti-bypass masking (25% steps hide direct question/intermediate prompt spans from post-loop layers) + **Token-Assorted random mixing** for natural-language math | Task CE + Stage B guards + LoopFormer shortcut-consistency loss between $K_1 < K_2$ trajectories | Accuracy improves monotonically across $K = 1 \to 2 \to 4$ (and stays non-decreasing at $K=7/8$!) |
| **D. Adaptive halting** (~15% steps) | Enable `halt_head`, `K_min = 2` | PonderNet expected loss + $\beta_{\text{KL}} D_{\text{KL}}(p \| p_{\text{geom}})$ − $\beta_H H(p)$ (Ouro) | Matches fixed-$K_{\max}$ accuracy within 1 pt while cutting mean $\mathbb{E}[K]$ by ≥ 30% |
| **E. Exploration & pruning** (~15% steps) | Enable $W \in \{2,4\}$, $G=2$ branching + value head (optional exact verifier) | Value BCE on terminal correctness + branch-diversity auxiliary (behavior-grounded!) | Beats **compute-matched $W=1$** (same total cell calls!) with 95% CI > 0 |

### Retrofitting Qwen (`Design D`) vs. Training From Scratch (`Design B`)
- **Retrofitting Qwen:** Stronger linguistic priors, 10× cheaper compute, exact identity init (`K=1, g_out=0`), **but** suffers severe *bypass pressure* (layers 14–23 already know how to ignore the new branch!) and *distribution lock-in* (pretrained weights expect unquantized layer-13 manifolds).
- **Training from scratch:** Zero bypass pressure, cleaner scientific comparison of Arms A–D, **but** needs far more tokens/steps for basic language fluency—best run initially on **controlled algorithmic + structured math grammars** before scaling to natural text.

---

## 13. Experimental Design & Causal Interventions

### Controlled Comparison Matrix (Minimum **3 Seeds**, Paired Bootstrap 95% CI)
Match **parameter budget** (within ±2%), **effective FLOPs**, **training tokens**, **optimizer/schedule**, and **data order** across every pair being compared:

| Arm | Architecture | Primary Question Answered |
|---|---|---|
| **A** | Standard Transformer (`24L` or `28L` non-recurrent + LoRA) | Non-recurrent ceiling & parameter control |
| **B** | Looped Transformer (pure TF micro-stack looped $K$, no BitWalk WS; Huginn/Saunshi baseline) | Pure depth-sharing gain without workspace |
| **C** | **Continuous Unified Recurrent Cell** ($m_b+m_c = 8$ continuous slots, $Q = \mathrm{id}$, identical params & FLOPs) | **THE central baseline** — continuous superposition + workspace |
| **D** | **Hybrid Discrete–Continuous BitWalk Cell** ($m_b=4$ `int64` + $m_c=4$ continuous, separated streams) | **Central hypothesis:** Does discrete snapping beat Arm C? |
| **E** | Arm D + Latent Exploration ($W=4$, **no** adaptive pruning, compare against Arm D at $4\times$ steps or $K=4\times$!) | Does parallel branching beat serial compute? |
| **F** | Arm E + Pruning (exact dupes + learned value / diversity pruning) | Does pruning retain Arm E accuracy at lower cost? |

### Causal Interventions (All 13 Mandatory)

| Intervention | What It Establishes (if accuracy drops sharply vs. no drop) |
|---|---|
| 1. Remove discrete state ($V_B \leftarrow 0$) | Model depends on discrete channel *presence* |
| 2. Randomize discrete states ($B \sim \mathcal{U}(\mathcal{B})$) | Model reads *content* of $B$, not just a constant bias offset |
| 3. Swap discrete states ($B_i \leftarrow B_j$, same $C_i$) | **$B$ carries problem-specific symbolic state** (key test vs. $C$!) |
| 4. Remove continuous memory ($C \leftarrow 0$) | Model depends on continuous channel *presence* |
| 5. Swap continuous memory ($C_i \leftarrow C_j$, same $B_i$) | $C$ carries problem-specific superposition/magnitude state |
| 6. Disable $\text{W}\to\text{T}$ ($g_{\text{out}} \leftarrow 0$) | Proves workspace actually drives Transformer predictions (not bypassed!) |
| 7. Disable $\text{T}\to\text{W}$ ($M \leftarrow 0$) | Proves workspace dynamically reads prompt/text (not a static lookup table) |
| 8. Disable recurrence ($K \leftarrow 1$) | Proves iterative looping (not just 1-pass capacity) produces the gain |
| 9. Disable exploration ($W \leftarrow 1$) | Proves multi-hypothesis branching earns its compute |
| 10. Disable pruning (keep full $W\cdot G$ bank) | Quantifies exact accuracy loss from heuristic pruning |
| 11. Force maximum depth ($K \leftarrow K_{\max}$) | Measures adaptive-halting accuracy gap & detects early-exit errors |
| 12. Force minimum depth ($K \leftarrow K_{\min}$) | Measures upper bound on trivial-shortcut solve rate without deep steps |
| 13. Prefix-swap at loop $k$ (freeze $M$, swap $Z^{(k)}$) | Detects LoopLM's "depth without composition" prompt-prefix shortcut! |

---

## 14. Kill Criteria (Pre-Committed Before Any Training)

Abandon the corresponding component immediately if **any** criterion triggers after 3 tuned seeds:

1. **Kill Hybrid Discrete Cell (Arm D → pivot to Arm C):** On **both** unseen operation compositions **and** depth extrapolation ($K > K_{\text{train}}$), Arm D fails to beat Arm C by **> 3 percentage points** (95% paired CI includes 0) at matched params and FLOPs.
2. **Kill Discrete Stream (ornamental bits):** Intervention #3 (swap $B$ alone) causes **< 5% accuracy drop** while Intervention #5 (swap $C$ alone) causes **> 20% drop** after Stage B/C anti-bypass training.
3. **Kill End-to-End STE Approach:** > 1 of 3 seeds fails to clear Stage B (`erank < 25%` of bits or `mean|logit|` exits `[1.0, 5.0]`) even after Stage A continuous warmup + margin guard.
4. **Kill Adaptive Halting (revert to fixed $K$):** Stage D cuts mean compute by **< 20%** at ≤ 1-point accuracy loss vs fixed $K$, or collapses to $K_{\min}$ / $K_{\max}$ across 2+ seeds.
5. **Kill Latent Exploration (revert to $W=1$):** Arm E ($W=4$) fails to beat **FLOP-matched Arm D ($W=1$ with extra $K$ or best-of-4 serial sampling)** on unseen compositions.
6. **Kill Neural Hypothesis Pruning:** Arm F loses **> 3 points** vs Arm E when pruning > 50% of branches (absent an exact verifier).

---

## 15. Adversarial Failure Analysis (15 + 15)

### A. Assume It *Succeeds*: 15 Alternative Explanations & Detection Tests

| # | Alternative Explanation | How to Detect / Rule Out |
|---|---|---|
| 1 | **More FLOPs** | Match total forward FLOPs against Arm B / Arm C / pause tokens |
| 2 | **More effective depth** | Compare against Arm B (pure looped TF) at identical $L_{\text{eff}}$ |
| 3 | **Additional parameters** | Match param count ±2% (add 4.88M non-recurrent MLP to Arm A) |
| 4 | **Hidden extra computation** (e.g., extra encoder pass, aux heads kept at eval) | Profile real GPU FLOPs/latency; verify aux heads deleted before eval |
| 5 | **Stronger optimization / tuning bias** | Give Arm C identical LR sweep, warmup, weight decay, and clipping |
| 6 | **Better initialization** (`g_out=0`, scaled `V_B`, RMSNorm) | Copy exact init scheme & residual gating to Arm C |
| 7 | **Test leakage / template overlap** | Run `split_audit.py`-style n-gram/AST dedup across train/valid/test |
| 8 | **Memorized state transitions** (lookup table, not composition) | Test held-out operation *pairs* (`A∘D`) & depth $K > K_{\text{train}}$ |
| 9 | **Learned value head doing all the work** (reranking noise) | Test random-candidate + same value head vs learned transition |
| 10 | **Discrete state ignored** (only $C$ or $H$ used) | Causal Intervention #3 (`swap B` alone) vs #5 (`swap C` alone) |
| 11 | **Candidate duplication inflating beam hits** | Log unique behavioral outputs (`JS > δ`) and exact `(B, C)` dup rate |
| 12 | **Weak continuous baseline** (missing RoPE/RMSNorm/gated residual) | Give Arm C the exact same `Block`, `g_c`, deep supervision, and LoRA |
| 13 | **Incorrect pruning evaluation** (oracle/test-leak in beam selection) | Verify pruning sees zero ground-truth labels; audit code path |
| 14 | **More training tokens / duplicate epochs** | Lock exact dataloader seed, token count, and batch size across arms |
| 15 | **Selection bias / lucky seed** | Pre-register protocol; require ≥ 3 seeds with paired bootstrap CI |

### B. Assume It *Fails*: 15 Causes That Do *Not* Invalidate the Underlying Idea

| # | Category | Possible Cause | Diagnostic Signature |
|---|---|---|---|
| 1 | **Optimization** | Step-0 STE lock-in (`erank` collapse) | `erank < 15%` before loss drops |
| 2 | **Optimization** | Logit drift to `0` (`tau` + soft target) or `> 5` (saturation) | `mean\|z\| < 0.5` or `> 5.0` |
| 3 | **Optimization** | Shared-weight LR too high or cosine decay too short (seen in 4k `base`!) | Stuck plateau; works at 10k or warmup |
| 4 | **Optimization** | Residual gate bypass ($\tanh(g_{\text{out}}) \to 0$) | `|g_out| < 0.02`; Intervention #6 = 0 drop |
| 5 | **Optimization** | Gradient vanishing across $K=7\text{--}28$ without deep supervision | Layer-0/step-0 grad norm `1e-4×` step-$K$ |
| 6 | **Data** | Surface-word shortcut (`152`-token vocab) instead of semantic diversity | High `new`, collapses on `unseen wordings` |
| 7 | **Data** | Zero step/intermediate supervision on hard algorithmic tasks | Atomic 1-hop works; multi-hop stalls |
| 8 | **Data** | Dataset lacks problems genuinely requiring depth $> 24$ / exact reset | Arm A saturates at 99–100% |
| 9 | **Implementation** | Missing `FP32` cast inside `RMSNorm`/`Enc`/`Q` (BF16 rounding error) | NaNs or silent precision match failure |
| 10 | **Implementation** | Accidental future-token leak via `RunningNorm` or global workspace | Perfect train, collapses at causal eval |
| 11 | **Implementation** | Averaging discrete codes in ACT / wrong `position_ids` in cached decode | Garbled codes; eager ≠ cached outputs |
| 12 | **Systems** | OOM / allocator thrash from unchunked FP32 `lm_head` (`9.96 GB`!) | Crash at `L=1024`, misattributed to model |
| 13 | **Systems** | Eager Python loop overhead masking latency wins (no CUDA Graph) | Slow wall-clock despite low FLOPs |
| 14 | **Experimental design** | Testing open-domain GSM8K *without* Token-Assorted text+latent mixing | Loses fluency even if symbolic core works |
| 15 | **Theoretical (borderline)** | `d_w` or `m_b` genuinely too small for task entropy ($H(s_k|M) > 64 m_b$) | Monotonic gain `m_b=1→2→4→8` yet capped |

---

## 16. Recommended Prototype 1 Specification

**Smallest meaningful, falsifiable experiment** (zero exploration, zero pruning, zero adaptive halting, zero Version 2 overlap):

- **Architecture:** **Design D — `Qwen2.5-Coder-0.5B-Instruct` (`10` prelude + `K × [layers 10..13 + 1 BitWalk Workspace Cell]` + `10` coda)** — hitting **`28` effective layers at `K=2`** with exact pretrained identity at `K=1, g_out=0`.
  - Workspace: causal prefix Topology 2, `d_w = 256`, `m_b = 4` `int64` (`exact` RoPE, `d_code=256`, hard STE `tau_b=1.0`), `m_c = 4` continuous (`d_w=256`), separated two-stream transition (`2.10M`), zero-init gated cross-attention (`g_out = 0`), **no** raw-word `Contrast` shortcut.
  - Backbone: frozen BF16 base + **all-linear LoRA `r=16`** (`8.80M`) + BitWalk cell (`4.88M`) = **`13.68M` trainable params** (`1.22 GB` weights+AdamW lower bound; chunked FP32 CE + per-loop activation checkpointing).
- **Arms:** **Arm A** (Qwen24 + `4.88M` non-recurrent MLP @ layer 13), **Arm C** (`m_c=8` continuous unified cell), **Arm D** (`m_b=4` discrete + `m_c=4` continuous unified cell).
- **Tasks (3 seeds each):**
  1. Controlled **unseen operation-pair composition + depth extrapolation** (train depths `1–4`, `K ∈ {1,2}`; test depths `5–8`, `K ∈ {2,3,4,7}`) with **diverse phrasing templates** not seen in training.
  2. **Mixed latent+text arithmetic/GSM8K** sanity check (verify no fluency collapse vs Arm A).
- **Mandatory telemetry & controls:** `mean|logit|`, `erank`, `g_out`, bit-flip rates (same-meaning vs EN↔EQ), and Causal Interventions #1–#8 & #13.

### Exact Implementation Sequence (Once Authorized — *Not* Started Here)
1. Implement **causal per-position cross-attention workspace** (`bitwalk/unified_cell.py`) with **pure continuous mode** (`snap=False`) and unit tests for: shapes, **exact prefix-causality invariance** (altering $x_{>i}$ gives `0.0` diff at $\le i$!), exact identity at `g_out=0`, and BF16/FP32 gradient sanity.
2. Add **discrete stream** (`LearnedBitWalkFSQ` + `RoPEBitWalkCodec` exact + margin-guard loss + full-width `tanh(z/2)` decorrelation + `Π_B` invariant test + STE grad check).
3. Wrap **Qwen2.5-Coder-0.5B Design D** (`layers[0:10]`, looped `layers[10:14] + cell`, `layers[14:24]`) with **chunked FP32 CE** and **per-loop activation checkpointing**, plus CPU-verified KV-cache equivalence (`eager` vs `cached`).
4. Run **1-batch VRAM/latency micro-check** on RTX 5070 (`L ∈ {128, 256, 512, 1024}`, `K ∈ {1,2,4,7}`).
5. Execute **Stage A → Stage B → Stage C** on Arms A, C, D (3 seeds); apply **Kill Criteria #1–#3** before writing a single line of Stage D (halting) or Stage E (exploration/pruning).

---

## 17. Open Mathematical Questions

1. **Optimal surrogate geometry for recurrent discrete dynamics:** Can categorical Gumbel-ST, multi-level FSQ, or learned linear-phase error-correcting codes beat sign-STE under $K \ge 7$ compositions without vanishing/bias explosion?
2. **Exact separation threshold between discrete orbits and continuous superposition:** For which algebraic task classes (e.g., $\text{TC}^0$ vs $\text{NC}^1$ vs polynomial-time sequential algorithms) do discrete registers provably reduce required width/precision relative to finite-precision BF16 continuous recurrence?
3. **Bit-level invariance under non-symbolic paraphrases:** Without exact symbolic equivalence labels, what unsupervised **PSR / bisimulation** objective aligns $B(x)$ across diverse natural-language paraphrases without collapsing `erank` or logits?
4. **Jacobian norm control across mixed discrete–continuous loops:** What explicit spectral/margin regularization guarantees simultaneously $\|\delta_C^{(k)}\| \le \text{const}$ AND $\min_j |z_j^{(k)}| > \mu_{\min}$ for arbitrarily large $K$?
5. **Prefix-causal workspace compression:** Can Topology 2's $O(n^2 R d_w)$ cross-attention be replaced by a **chunk-sparse / `KVNodeGraph`-indexed** causal workspace achieving $O(n \log n)$ or $O(n k)$ without losing exact multi-hop composition?

---

## 18. Final Decisions (Answers to All 12 Closing Questions)

| # | Question | Direct Answer |
|---|---|---|
| 1 | **Is the unified recurrent architecture mathematically well-defined?** | **Yes** `[PROOF]`, strictly under FP32 codec/quantizer boundaries, `RMSNorm`, and **causal-prefix (Topology 2) or token-sequential (Topology 4)** workspace scoping. **No** under sequence-global pooling during parallel NTP training. |
| 2 | **Which properties can actually be proven?** *(details: foundations document)* | Type/dimension closure (Thm 1), syntactic discrete-state validity via $\Pi_{\mathcal{B}}$ (Thm 2), prefix causality (Thm 3), conditional continuous perturbation / discrete zero-error snapping bounds (Sec 4.D), exact composition *if* homomorphism (H2) holds (Thm 4), hard termination $\le K_{\max}$ (Thm 5), and safe pruning under exact verification, full-state dominance, or admissible upper bounds (Thm 6). |
| 3 | **Which properties require experiments?** | Semantic correctness of $B^{(k)}$, `erank` preservation under STE, avoiding bypass ($\alpha \to 0$), true unseen-composition homomorphism, beating continuous Arm C, adaptive halting savings without accuracy loss, and value of exploration/pruning. |
| 4 | **Is 28 effective layer applications a sensible initial target?** | **Yes**, as a **target effective depth** (`L_eff = 28` via `Design D` $K=2$ or `Design B` $K=7$). Not as 28 discrete quantization steps per token. |
| 5 | **One unified cell × 28, or small micro-stack repeated?** | **Small 4-layer micro-stack repeated** (`Design D`: `10 + 4×2 + 10 = 28` for Qwen retrofit; `Design B`: `4×7 = 28` from scratch). Repeating 1 cell × 28 compounds BitWalk/STE overhead and bias 28×. |
| 6 | **Should the model support skipping iterations?** | **Not in Prototype 1.** Support it in **Stage D** via PonderNet geometric prior + Ouro entropy regularization and **per-sequence** bucketing (not ragged per-token halting). |
| 7 | **Should it maintain multiple latent hypotheses?** | **Not in Prototype 1.** BitWalk's own prior tree search gave `82.4%` vs `82.4%`. Revisit in **Stage E** *only* after Arm D beats Arm C at `W=1`, testing against FLOP-matched serial `W=1`. |
| 8 | **Can pruning be made mathematically safe?** | **Only** for exact hard-constraint verifier pruning, exact full-Markov-state dominance (`B_i=B_j ∧ C_i=C_j`), or analytic admissible bounds. Neural top-$k$, value, confidence, and diversity pruning are **strictly heuristic**. |
| 9 | **What is the smallest meaningful Prototype 1?** | **Design D (`10 + 4×K + 10`) on `Qwen2.5-Coder-0.5B-Instruct`**, `W=1`, fixed `K` (`1,2` train; `1,2,3,4,7` eval), `d_w=256`, `m_b=4` `int64` + `m_c=4` cont, `g_out=0` init, `LoRA` all-linear `r=16`, chunked CE, 3 seeds, Arms A vs C vs D + Interventions #1–#8 & #13. |
| 10 | **What distinguishes BitWalk from existing recurrent Transformers?** | Only the combination of (i) **exact-RoPE factorized `int64` registers separated from a continuous superposition stream**, (ii) **compact causally scoped workspace** (not full-width looping), and (iii) **empirically verified causal discrete use beating matched Arm C** — enabling auditable, deduplicable, searchable discrete internal states. |
| 11 | **What should be abandoned?** | (a) Whole-sentence `SemanticCodec` as an internal state; (b) global sequence-pooling workspaces during parallel NTP training; (c) per-token full-backbone quantization; (d) ACT weighted averaging over discrete codes; (e) soft-sigmoid BCE targets toward unconfident moving teachers; (f) combining dimension pruning + hypothesis pruning in P1; (g) Design A (`1×28`). |
| 12 | **What is the recommended next step?** | Freeze this specification, wait for the independent Version 2 run to remain untouched/complete, then implement **Step 1–3 of Section 16** (causal per-position workspace + unit tests + Qwen Design D wrapper) and run the **Stage A–C Arm A/C/D 3-seed gate** on RTX 5070 12 GB. |

### Final Verdict: **`CONDITIONAL GO`**
Ready for Prototype 1 **only** under the stated causal topology, Stage A→B→C warmup curriculum, chunked-CE memory guard, and strict pre-committed Kill Criteria #1–#3. **NO-GO** on naive single-cell `1×28` repetition, global non-causal workspaces, unguarded step-0 STE, or shipping exploration/pruning before `W=1` beats continuous recurrence.

---

## Primary Sources

- **Universal Transformer:** Dehghani et al. (2018 / ICLR 2019), `arXiv:1807.03819`.
- **Adaptive Computation Time:** Graves (2016), `arXiv:1603.08983`.
- **PonderNet:** Banino, Balaguer & Blundell (2021), `arXiv:2107.05407`.
- **Transformer-XL:** Dai et al. (2019), `arXiv:1901.02860`.
- **Recurrent Memory Transformer (RMT):** Bulatov et al. (2022), `arXiv:2207.06881`.
- **Huginn / Recurrent-Depth Transformers:** Geiping et al. (NeurIPS 2025), `arXiv:2502.05171`.
- **Looped Transformers — Power & Latent Thoughts:** Saunshi et al. (ICLR 2025), `arXiv:2502.17416`.
- **Looped Transformers — Programmable Computers / Length Gen:** Giannou et al. (ICML 2023), `arXiv:2301.13196`; Fan et al. (ICLR 2025), `arXiv:2409.15647`.
- **Ouro / LoopLM:** Zhu et al. (2025), `arXiv:2510.25741`.
- **LoopFormer:** Jeddi, Ciccone & Taati (ICLR 2026), `arXiv:2602.11451`.
- **LOTUS:** Fan, Svete & Lee (2026), `arXiv:2606.31779`.
- **Coconut & Reasoning by Superposition:** Hao et al. (2024), `arXiv:2412.06769`; Zhu et al. (NeurIPS 2025), `arXiv:2505.12514`.
- **Diverse Beam Search:** Vijayakumar et al. (2016 / AAAI 2018), `arXiv:1610.02424`.
- **Discrete Neural Algorithmic Reasoning:** Rodionov & Prokhorenkova (ICML 2025), `arXiv:2402.11628`.
- **Token Assorted:** Su et al. (ICML 2025), `arXiv:2502.03275`.
- **Global Workspace:** Goyal et al. (ICLR 2022), `arXiv:2103.01197`.
- **FSQ / LFQ / STE Theory:** Mentzer et al. (ICLR 2024), `arXiv:2309.15505`; Yu et al. (ICLR 2024), `arXiv:2310.05737`; Yin et al. (ICLR 2019), `arXiv:1903.05662`.
- **State Abstraction / Bisimulation / PSRs:** Gelada et al. (ICML 2019, *DeepMDP*); Zhang et al. (ICLR 2021, *DBC*); Littman, Sutton & Singh (NeurIPS 2001/2002, *PSRs*).
- **Grok 5 Beta (SpaceXSI):** Public release disclosures (`spacexsi.com` & secondary coverage, 2026); proprietary internal layer/loop/memory details explicitly marked `[UNVERIFIED / NOT PUBLICLY DISCLOSED]`.
- **Repository Baseline Files (read-only):** `bitwalk/codec.py`, `bitwalk/fsq_language.py`, `bitwalk/thinking_core.py`, `bitwalk/latent_tree.py`, `bitwalk/semantic_codec.py`, `results/theorem1_snr.md`, `results/semantic_codec*.md`, `results/thinking_core_head2head_*.md`, `results/coconut_showdown_1_5b.md`, `results/kv_graph.md`, `results/kernel_speedup.md`, `README.md`, and cached `Qwen2.5-Coder-0.5B-Instruct/config.json`.

---

## 19. Appendix A — Closed-Form Dirichlet-Kernel Proof for `RoPEBitWalkCodec` `[PROOF]`

Let $D = 2K$ be even, $T_s \in \{1,\dots,32\}$, $\omega_k = \frac{\pi(k + 1/2)}{K}$ for $k = 0,\dots,K-1$, and let atom $(t, c) \in \{1,\dots,T_s\} \times \{0,1,2,3\}$ be defined by $a_{t,c} = R_t u_c$ with shifted phase $\phi_{t,c} = t + c T_s$:
$$a_{t,c} = \frac{1}{\sqrt{K}}\Bigl(\cos(\phi_{t,c}\omega_0),\,\dots,\,\cos(\phi_{t,c}\omega_{K-1}),\;\sin(\phi_{t,c}\omega_0),\,\dots,\,\sin(\phi_{t,c}\omega_{K-1})\Bigr).$$

**Theorem A.1 (Exact Inner Product & Recovery Radius).**
1. For any $(t, c), (t', c')$, letting $m = (t - t') + (c - c') T_s \in \mathbb{Z}$:
   $$\langle a_{t,c}, a_{t',c'}\rangle = \begin{cases} (-1)^q & \text{if } m = 2Kq \;\;(q \in \mathbb{Z}), \\ 0 & \text{otherwise.} \end{cases}$$
2. If $4T_s \le D = 2K$, all $4T_s$ atoms are **strictly orthonormal** ($\langle a_{t,c}, a_{t',c'}\rangle = \delta_{t,t'}\delta_{c,c'}$).
3. If $T_s \mid D$ and $4T_s \le 2D = 4K$, the **only** non-zero off-diagonal inner products occur at $t=t', |c-c'|=D/T_s$ (2 for $D=2T_s$, e.g. `64, 32`; **3 for $D=3T_s$**, e.g. `96, 32`; none for $D \ge 4T_s$) with value **$-1$** (exact antipodes), so cross-step interference remains $0$ and matched-filter `argmax` remains exact.
4. For $v = \frac{1}{\sqrt{T_s}}\sum_{t=1}^{T_s} a_{t, c_t} + \eta$, in case 2 and in case 3, `argmax` decoding recovers **every** symbol $c_1,\dots,c_{T_s}$ identically whenever $\|\eta\|_2 < \frac{1}{\sqrt{2T_s}}$ (`0.125` at $T_s = 32$).

*Proof:*
By $\cos\alpha\cos\beta + \sin\alpha\sin\beta = \cos(\alpha - \beta)$,
$$\langle a_{t,c}, a_{t',c'}\rangle = \frac{1}{K}\sum_{k=0}^{K-1} \cos\!\left(\frac{\pi (k + \tfrac{1}{2}) m}{K}\right).$$
- If $m = 2Kq$: every term equals $\cos(2\pi kq + \pi q) = (-1)^q$, so the average is $(-1)^q$.
- If $m \not\equiv 0 \pmod{2K}$: multiply both sides by $2\sin(\frac{\pi m}{2K}) \neq 0$ and apply $2\sin\beta\cos\alpha = \sin(\alpha+\beta) - \sin(\alpha-\beta)$:
  $$2\sin\!\left(\frac{\pi m}{2K}\right)\sum_{k=0}^{K-1}\cos\!\left(\frac{\pi(k+\tfrac{1}{2})m}{K}\right) = \sum_{k=0}^{K-1}\!\left[\sin\!\left(\frac{\pi(k+1)m}{K}\right) - \sin\!\left(\frac{\pi k m}{K}\right)\right] = \sin(\pi m) - \sin(0) = 0.$$
  Dividing by $2K\sin(\frac{\pi m}{2K})$ yields $0$.
- For part (2): $|m| \le (T_s - 1) + 3T_s = 4T_s - 1 < 2K$, so $m = 2Kq \iff m = 0 \iff (t=t', c=c')$ (since $|t - t'| < T_s$).
- For part (3): $|m| \le 4T_s - 1 < 2D$, so only $m = \pm D$ is possible. $T_s \mid D$ and $|t-t'| < T_s$ force $t=t'$, hence $|c-c'| = D/T_s$.
- For part (4): for any $c' \neq c_t$, $\langle v, a_{t,c_t} - a_{t,c'}\rangle = \frac{1}{\sqrt{T_s}} + \langle \eta, a_{t,c_t} - a_{t,c'}\rangle \ge \frac{1}{\sqrt{T_s}} - \|\eta\|_2\|a_{t,c_t} - a_{t,c'}\|_2 = \frac{1}{\sqrt{T_s}} - \sqrt{2}\|\eta\|_2 > 0$ if $\|\eta\|_2 < \frac{1}{\sqrt{2T_s}}$. An opposite atom starts $\frac{2}{\sqrt{T_s}}$ behind and moves by at most $2\|\eta\|_2$, so it allows more. $\square$

**CPU Numerical Verification (`float64`, zero GPU):**
| Config ($D, T_s$) | $4T_s$ | Max $\|\text{off-diag} \neq -1\|$ | Antipodal ($-1$) Entries | Matches `results/theorem1_snr.md`? |
|---|---:|---:|---:|---|
| `(256, 32)` | `128` | `3.61e-15` | `0` | Yes (`100%`, `135.6 dB` in FP32) |
| `(128, 32)` | `128` | `5.41e-15` | `0` | Yes (`100%`, `137.8 dB` in FP32) |
| `(64, 32)` | `128` | `7.40e-15` | `128` *(64 unordered pairs)* | Yes (`100%`, **`6.0 dB`** — finite antipodal margin!) |

---

## 20. Appendix B — Exact Gradient Derivations (RMSNorm, `bit_usage_loss`, and STE Highway)

### B.1 `RMSNorm` Jacobian Derivation `[PROOF]`
For $y(x) = \gamma \odot \frac{x}{r(x)}$ where $r(x) = \sqrt{\frac{1}{d}\|x\|_2^2 + \varepsilon}$ and $\hat{x} = \frac{x}{r(x)}$:
$$\frac{\partial r}{\partial x} = \frac{x^\top}{d\,r(x)} = \frac{\hat{x}^\top}{d} \implies J_{\text{RMSNorm}}(x) = \operatorname{diag}\!\left(\frac{\gamma}{r(x)}\right)\!\left(I - \frac{1}{d}\hat{x}\hat{x}^\top\right).$$
Since $I - \frac{1}{d}\hat{x}\hat{x}^\top$ has eigenvalue $1$ on the $d-1$ directions orthogonal to $x$ and $\varepsilon/r(x)^2 \in (0,1]$ along $x$, for every $\varepsilon > 0$, $\|J_{\text{RMSNorm}}(x)\|_2 \le \frac{\|\gamma\|_\infty}{r(x)} \le \frac{\|\gamma\|_\infty}{\sqrt{\varepsilon}}$. The last bound is reached at $x=0$.

**CPU Verification (exact analytic vs. central finite difference, `d=16`, `eps=1e-6`):**
- `‖x‖/√d ≈ 1.00`: `r = 0.9185`, `‖J_ana − J_fd‖∞ = 2.92e-09`, **`σ_max(J) = 2.16`**.
- `‖x‖/√d ≈ 0.10`: `r = 0.1007`, `‖J_ana − J_fd‖∞ = 3.40e-09`, **`σ_max(J) = 17.94`**.
- `‖x‖/√d ≈ 0.01`: `r = 0.0117`, `‖J_ana − J_fd‖∞ = 2.93e-09`, **`σ_max(J) = 167.74`**.

*Design consequence:* `RMSNorm` bounds **forward magnitude**, not **backward Lipschitz constant**. Residual streams entering `RMSNorm` must never collapse near zero norm (use residual skip `x + Δx`, never overwrite `x ← Δx`).

### B.2 Algebraic Proof of `bit_usage_loss` Decorrelation Vanishing (`bitwalk/fsq_language.py:31-41`)
**Correction:** `bit_usage_loss` treats every register as another row, so $D = 64$ always. It never compares bits of *different* registers: four identical registers look as good to it as four different ones. The `D=256` lines below describe a formula the code does not use.

With $x_{ij} = 2\hat{b}_{ij} - 1 \in \{-1, +1\}$ ($n$ rows, $D$ bits), $\bar{x}_j = \frac{1}{n}\sum_i x_{ij}$, and $C_{jk} = \frac{1}{n}\sum_i x_{ij}x_{ik} - \bar{x}_j\bar{x}_k$ ($j \neq k$):
$$\mathcal{L}_{\text{usage}} = \frac{1}{D}\sum_{j=1}^D \bar{x}_j^2 + \frac{1}{D(D-1)}\sum_{j\neq k} C_{jk}^2.$$
Differentiating wrt logit $z_{ij}$ via $\frac{\partial x_{ij}}{\partial z_{ij}} = 2\sigma'(z_{ij})$ (exact, with the centred factor $x_{ik} - \bar{x}_k$; the earlier version dropped $\bar{x}_k$, which is small only for balanced bits, not $O(1/n)$):
$$\frac{\partial \mathcal{L}_{\text{cov}}}{\partial z_{ij}} = \frac{8\,\sigma'(z_{ij})}{n\,D(D-1)} \sum_{k \neq j} (x_{ik} - \bar{x}_k) C_{jk}, \qquad \frac{\partial \mathcal{L}_{\text{mean}}}{\partial z_{ij}} = \frac{4\,\sigma'(z_{ij})}{n\,D}\,\bar{x}_j.$$
**CPU Gradient Norms (`balance = 0.02`, `|z| ~ 2.6`):**
- `n=32, D=64`: `‖0.02 · ∇L_cov‖_F = 1.94e-05`, `‖0.02 · ∇L_mean‖_F = 4.85e-05`.
- `n=32, D=256`: `‖0.02 · ∇L_cov‖_F = 8.94e-06`, `‖0.02 · ∇L_mean‖_F = 2.25e-05`.
- `n=128, D=256`: `‖0.02 · ∇L_cov‖_F = 1.29e-06`, `‖0.02 · ∇L_mean‖_F = 5.12e-06`.

*Conclusion:* Dividing by $D(D-1)$ and multiplying by `balance=0.02` crushes decorrelation gradients to **`10^{-6}`–`10^{-5}`**—completely invisible next to `10^{-1}`–`10^{-2}` cross-entropy gradients! This, together with the blindness to other registers, is a possible explanation `[HYPOTHESIS]` of why `4 int64` reached high marginal entropy (`241/256`) yet stalled at `erank = 49.5/256` (and `12.0–13.0/256` at 4k).

### B.3 Pure-Discrete STE Attenuation vs. Continuous Residual Highway (`K = 4, 7, 28`)
Illustration only. Assume unit upstream weights and no logit scale (the code uses 3, so its factor is $3\sigma'(z)$ times the layer gains), so a pure discrete path attenuates each step by $\sigma'(z) = \sigma(z)(1-\sigma(z))$; compare against a residual continuous highway carrying `(1 - 0.02 + σ'(z))` per step:

| Pre-quant `\|z\|` | $\sigma'(\|z\|)$ | Pure Disc $(\sigma')^4$ | Pure Disc $(\sigma')^7$ | Pure Disc $(\sigma')^{28}$ | Cont. Highway $(0.98 + \sigma')^{28}$ |
|---:|---:|---:|---:|---:|---:|
| **`0.00`** *(noise)* | `0.2500` | `3.91e-03` | `6.10e-05` | `1.39e-17` | `329.11` *(explodes w/o clip!)* |
| **`1.50`** *(target low)* | `0.1491` | `4.95e-04` | `1.64e-06` | `7.26e-24` | `29.99` |
| **`2.60`** *(10k trained)* | `0.0644` | `1.72e-05` | `4.57e-09` | **`4.37e-34`** | **`3.37`** *(34 orders stronger!)* |
| **`4.57`** *(4k saturated)* | `0.0101` | `1.06e-08` | `1.11e-14` | **`1.50e-56`** | `0.76` |

*Design note (not a theorem):* under those assumptions, gradients through $K \ge 7$ stacked STE layers become very small, never exactly zero. Two remedies: **either** (a) a parallel continuous residual highway $(H, C)$ carries $\Theta(1)$ gradient (as in our Unified Cell), **or** (b) every iteration $k$ receives **direct step-level supervision** (Fan et al., 2025; LOTUS, 2026; BitWalk `guided()`).

---

## 21. Appendix C — Topology 6 (Chunked Prefix-Causal Workspace) & `Design D` KV-Cache Lifecycle

### C.1 Topology 6 Exact FLOPs Crossover (`d_w=256, m_b=4, m_c=4, B=1, W=1`)
Partition sequence length $L$ into $L / C_{\text{blk}}$ chunks of $C_{\text{blk}}$ tokens. Chunk $c$'s workspace $(C_c^{(k)}, B_c^{(k)})$ cross-attends strictly to tokens in **prior chunks $< c$** (zero intra-chunk future leak, strictly causal at every position!). Intra-chunk interactions remain handled by standard causal Transformer self-attention at every layer.

| Seq Len $L$ | 1 TF Layer | `C=1` (per-tok) | `C=16` (chunked) | `C=32` (chunked) | `C=64` (chunked) |
|---:|---:|---:|---:|---:|---:|
| **`128`** | `3.85 GF` | `2.72 GF (0.71×)` | `0.67 GF (0.17×)` | `0.60 GF (0.16×)` | `0.57 GF (0.15×)` |
| **`256`** | `7.75 GF` | `5.50 GF (0.71×)` | `1.34 GF (0.17×)` | `1.20 GF (0.16×)` | `1.13 GF (0.15×)` |
| **`512`** | `15.74 GF` | `11.27 GF (0.72×)` | **`2.70 GF (0.17×)`** | **`2.41 GF (0.15×)`** | **`2.27 GF (0.14×)`** |
| **`1024`** | `32.42 GF` | `23.61 GF (0.73×)` | `5.47 GF (0.17×)` | `4.86 GF (0.15×)` | `4.56 GF (0.14×)` |
| **`4096`** | `152.21 GF` | `120.21 GF (0.79×)` | `23.48 GF (0.15×)` | `20.25 GF (0.13×)` | `18.64 GF (0.12×)` |

- **Win:** `C=16` cuts workspace FLOPs **`4.2×`**, candidate-bank memory **`16×`** (`0.48 GB → 0.03 GB` at `W=4, B=16, L=512, K=7`), and stays **100% parallelizable** on GPU/TPU!
- **Trade-off:** Within chunk $c$, workspace sees tokens only up to chunk $c-1$ (lag $\le 15$ tokens for `C=16`). Best option when scaling past `L=1024` or enabling $W \ge 4$ exploration; test `C=1` vs `C=16` in Prototype 1.5!

### C.2 `Design D` (`10 + 4×K + 10`) KV-Cache Lifecycle (Shared vs. Unshared Middle KV)

```text
Token t arrives:
  Prelude layers[0:10]  ──► standard KV cache slots [0..9] (1x per token, unchanged)
         │
         ▼ H^(0)_t
  Middle Loop (k = 0 .. K-1):
    layers[10:14]       ──► Option 1 (Unshared KV): K distinct KV slots per layer (20 + 4K total)
                        ──► Option 2 (Shared KV, Huginn-style): overwrite/reuse 4 final KV slots (24 total!)
    BitWalk WS Cell     ──► read-only M_cache[0..t] (512 B/tok BF16 -> 2.1 MB @ 4K!)
                            carry persistent (B_t, C_t) (~2 KB/seq)
         │
         ▼ H^(K)_t
  Coda layers[14:24]    ──► standard KV cache slots [end-10..end] (1x per token, unchanged)
```

- **Shared middle KV** keeps cache size **constant (`24L`) regardless of $K$** (`12.58 MB` @ `L=1024`), **but** shifts past-token keys/values slightly if token $t$ uses a different $K$ than token $t-1$.
- **Unshared middle KV** is **exact** for fixed $K$ (`14.68 MB` @ `L=1024, K=2`; `25.17 MB` @ `K=7`) — **recommended for Prototype 1** (fixed $K$, trivial overhead).

---

## 22. Appendix D — Explicit Mathematical Counterexamples

1. **Counterexample 1 — Sequence-Global Workspace Leaks the Future:**
   Let $n=2$, $X = (a, b)$, $X' = (a, b')$ with $b \neq b'$. Under Topology 1, $S^{(1)} = \frac{1}{2}(h_1^{(0)} + h_2^{(0)})$. Then $H_1^{(1)}(X) - H_1^{(1)}(X') = \frac{\alpha}{2} W_O(h_2^{(0)}(b) - h_2^{(0)}(b')) \neq 0$ whenever $h_2^{(0)}(b) - h_2^{(0)}(b') \notin \ker(W_O)$. A causal LM predicting $x_2$ from $H_1^{(1)}$ directly reads $x_2$! *(Loss collapses to ~0 in training, `100%` broken at autoregressive eval.)*

2. **Counterexample 2 — Diversity-Aware Pruning Drops Unique Optimum $y^\star$:**
   Let candidates be $\{y_1, y_2, y_3\}$ with true terminal rewards $f^* = (0.91, 0.90, 0.10)$, learned scores $V = (0.90, 0.91, 0.50)$, distances $D(y_1, y_2) = 0.05$, $D(y_2, y_3) = 0.90$, beam width $W=2$, diversity weight $\lambda = 0.5$.
   - Step 1 keeps highest-$V$: $S = \{y_2\}$ (suboptimal!).
   - Step 2 scores: $y_1 \mapsto 0.90 - 0.5(1 - 0.05) = \mathbf{0.425}$; $y_3 \mapsto 0.50 - 0.5(1 - 0.90) = \mathbf{0.450} > 0.425$.
   - Keeps $\{y_2, y_3\}$, **permanently pruning the unique global optimum $y_1$ ($f^*=0.91$)!** QED: diversity pruning is heuristic.

3. **Counterexample 3 — $B$-Only Dominance Breaks Bellman Optimality when $C_1 \neq C_2$:**
   Let $y_1 = (B, C_1)$ with $g(y_1) = 1.0$, $y_2 = (B, C_2)$ with $g(y_2) = 0.9$ (identical discrete $B$, distinct continuous $C$). Suppose next-step transition uses $C$ to resolve an ambiguous carry: $f^*(B, C_1) = 0$, $f^*(B, C_2) = 1$. Dropping $y_2$ solely because $B_1 = B_2$ and $g(y_1) > g(y_2)$ loses the optimal solution (`1 → 0`)!

4. **Counterexample 4 — ACT Weighted Averaging Breaks Discrete Register Validity:**
   Suppose at step 1, $B^{(1)} = \text{pack}(0\text{x}0000\dots)$ (`code A`), and at step 2, $B^{(2)} = \text{pack}(0\text{x}FFFF\dots)$ (`code B`). ACT outputs $0.5\,\operatorname{Enc}(B^{(1)}) + 0.5\,\operatorname{Enc}(B^{(2)})$. Every matched-filter score ties at $\frac{0.5}{\sqrt{T_s}}$ between two opposite symbols — decoding collapses to tie-breaking arbitrariness (scores are computed in FP32, and which of the tied symbols wins depends on rounding)!

---

## 23. Appendix E — Verified Primary-Paper Hyperparameter & Mechanism Audit

| Paper | Verified Specific Details (Primary Source) | Direct Architectural Lesson for BitWalk |
|---|---|---|
| **Huginn** (`arXiv:2502.05171`) | `2`-layer prelude + `4`-layer recurrent core + `2`-layer coda; depth sampled from **log-normal Poisson** ($\bar{r}=32$); **truncated BPTT** over **last 8 iterations** only (earlier run `no_grad`) | Truncated BPTT (last 4–8 steps) saves VRAM when $K > 8$; 4-layer core mirrors our Design B/D choice |
| **Ouro / LoopLM** (`arXiv:2510.25741`) | **`1.4B` & `2.6B`**, pre-trained on **`7.7T` tokens**; matches dense models up to **`12B`**; entropy-regularized adaptive depth gate | Shows massive pretraining investment behind pure-loop gains; never compare a LoRA retrofit directly against 7.7T-token LoopLM |
| **LOTUS** (`arXiv:2606.31779`) | Processes **$K$ latent blocks in parallel for $R$ iterations**; **cross-entropy directly on gold CoT-step tokens** at each latent position; bridges explicit CoT at `3B` (**`2.5×–6.9×`** thought-phase speedup) | Validates **parallel intermediate-step supervision** (generalizing BitWalk's `Rosetta`/`guided()` loss!) |
| **LoopFormer** (`arXiv:2602.11451`) | Each loop conditioned on **$(t_{i-1}, \Delta_i)$ sinusoidal embeddings**; loss $\mathcal{L} = \mathcal{L}_L + \lambda_1\mathcal{L}_S + \lambda_2\mathcal{L}_{\text{cons}}$ with **stop-grad** on full reference logits | Adopt shortcut-consistency loss in Stage C so early exits stay valid across variable $K$ |
| **Reasoning by Superposition** (`arXiv:2505.12514`) | **2-layer Transformer**, **$O(n)$ embedding dim**, **$O(D)$ continuous CoT steps** solves $n$-vertex directed graph reachability (diameter $D$) vs **$O(n^2)$** discrete single-path CoT | Formal reason continuous scratchpad $C$ must sit beside discrete $B$ |
| **Discrete NAR** (`arXiv:2402.11628`) | Continuous scalars (edge weights) used **ONLY as priorities inside hard attention** (min/max selection), **strictly isolated** from discrete message passing; `100%` OOD on CLRS subsets | Stronger stream-separation rule: restrict $C \to B$ coupling to **routing/attention logits** in a future ablation! |

---

## 24. Appendix F — Stage B/D/E Pseudocode & Chunked-CE Memory Walkthrough

```python
# Stage B: Anti-collapse discrete loss (NO soft sigmoid BCE, NO tau annealing!)
def stage_b_losses(z_en, z_eq_sg, task_ce, aux_step_ce, tau_min=1.5, tau_max=4.0):
    z = z_en.float().flatten(1)                                       # (B, m_b * 64)
    # 1. Margin guard: keeps |z| in [1.5, 4.0] (stops both 0.14 collapse & 4.57 saturation)
    l_margin = (F.relu(tau_min - z.abs()).square() + F.relu(z.abs() - tau_max).square()).mean()
    # 2. Full-width soft decorrelation on tanh(z/2), weight ~0.1 (no shrink to 0!)
    x = torch.tanh(0.5 * z)
    xc = x - x.mean(0)
    cov = (xc.T @ xc) / len(xc)
    std = cov.diagonal().clamp(min=1e-6).sqrt()
    corr = cov / (std[:, None] * std[None, :])
    l_decorr = x.mean(0).square().mean() + (corr.square().sum() - corr.diagonal().square().sum()) / (z.shape[1] * (z.shape[1] - 1))
    # 3. Scale-invariant cross-view alignment (EN -> EQ.detach())
    ua, ub = F.normalize(z, dim=-1), F.normalize(z_eq_sg.float().detach().flatten(1), dim=-1)
    l_align = (1 - (ua * ub).sum(-1)).mean() + 0.25 * F.cross_entropy((ua @ ub.T) / 0.2, torch.arange(len(ua), device=ua.device))
    return task_ce + 0.5 * aux_step_ce + 0.1 * l_margin + 0.1 * l_decorr + 0.25 * l_align

# Stage D: PonderNet + Ouro halting (NO ACT state averaging on discrete B!)
def stage_d_halt_loss(losses_by_k, halt_probs, lam_geom=0.25, beta_kl=0.05, beta_ent=0.02, K_min=2):
    # halt_probs: (B, K_max), forced to 0 for k < K_min, 1 at K_max - 1
    K = halt_probs.shape[1]
    h = halt_probs.clone()
    h[:, :K_min] = 0.0
    h[:, -1] = 1.0
    surv = torch.cumprod(1 - h + 1e-8, dim=1)
    surv_prev = torch.cat([torch.ones_like(surv[:, :1]), surv[:, :-1]], dim=1)
    p = (surv_prev * h).clamp(min=1e-8)                               # (B, K_max), sums to 1
    p = p / p.sum(dim=1, keepdim=True)
    # Truncated geometric prior starting at K_min
    idx = torch.arange(K, device=p.device)
    prior = torch.where(idx >= K_min, (1 - lam_geom) ** (idx - K_min) * lam_geom, 0.0)
    prior = (prior / prior.sum()).clamp(min=1e-8)
    l_task = (p * losses_by_k).sum(dim=1).mean()
    l_kl = (p * (p.log() - prior.log())).sum(dim=1).mean()
    l_ent = -(p * p.log()).sum(dim=1).mean()
    return l_task + beta_kl * l_kl - beta_ent * l_ent

# Chunked FP32 cross-entropy (caps B=16, L=1024, V=151,936 logits from 9.96 GB -> ~0.31 GB!)
def chunked_ce(hidden, lm_head_weight, labels, chunk_toks=512):
    h_flat, y_flat = hidden.reshape(-1, hidden.shape[-1]), labels.reshape(-1)
    valid = y_flat != -100
    h_v, y_v = h_flat[valid], y_flat[valid]
    losses = []
    for hc, yc in zip(h_v.split(chunk_toks), y_v.split(chunk_toks)):
        losses.append(checkpoint(lambda a, b: F.cross_entropy(F.linear(a, lm_head_weight).float(), b, reduction="sum"),
                                 hc, yc, use_reentrant=False))
    return sum(losses) / y_v.numel().clamp(min=1)
```

*(Peak buffer of `chunked_ce`: `512 × 151,936 × 4 B = 311 MB`, vs `9,957 MB` unchunked — a **32× reduction** with zero mathematical approximation!)*

---

## 25. Appendix G — Statistical Power Analysis for Prototype 1 (McNemar Paired Test)

Kill Criterion #1 requires detecting a **`Δ = +3.0 pp`** paired difference between **Arm D** and **Arm C** (two-sided $\alpha = 0.05$, $80\%$ power). Exact normal approximation for paired McNemar sample size with discordant fraction $p_d = P(\text{D right, C wrong}) + P(\text{D wrong, C right})$:
$$N \ge \left\lceil \frac{(z_{0.975} + z_{0.80})^2\,(p_d - \Delta^2)}{\Delta^2} \right\rceil, \qquad z_{0.975} = 1.960,\; z_{0.80} = 0.842.$$

| Target Effect $\Delta$ | $p_d = 0.06$ | $p_d = 0.10$ | $p_d = 0.15$ | $p_d = 0.20$ | $p_d = 0.30$ |
|---:|---:|---:|---:|---:|---:|
| **`+2.0 pp`** | `1,170` | `1,955` | `2,936` | `3,917` | `5,879` |
| **`+3.0 pp`** *(Kill Crit #1)* | `516` | `865` | **`1,301`** | `1,737` | `2,609` |
| **`+5.0 pp`** | `181` | `307` | `464` | `621` | `935` |

*Practical implication:* Prior BitWalk evaluations with `N = 256` (`thinking_core_head2head_*.md`) or `N = 128` (`coconut_showdown_1_5b.md`) are **severely underpowered** for differences under `5–8 pp`! Prototype 1 **must evaluate on `N ≥ 1,000–1,500` unique paired held-out test problems per split** (across ≥ 3 seeds, computing paired bootstrap CI across *both* problems and seeds) before triggering or clearing Kill Criterion #1.

