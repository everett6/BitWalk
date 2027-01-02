# BitWalk LLM Architecture Research

**Independent Architecture Investigation — Long-Term Integration of Discrete BitWalk Blocks into Modern Transformers**

> **Scope & Constraints:** Independent research and design specification only. No repository files were modified, no models were trained, and no GPU experiments were launched for this assignment. Every BitWalk baseline metric is sourced directly from existing repository outputs (`results/*.md`, `README.md`, and `Qwen2.5-Coder-0.5B-Instruct` `config.json`). Literature claims distinguish verified paper details from open conjectures.

---

## 1. Executive Recommendation

**Verdict: Conditional YES — interleave BitWalk *only* as a compact, hybrid continuous-discrete *global-workspace recurrent block* inside a Transformer, *not* as a per-token quantization bottleneck and *not* as a whole-sentence semantic codec.**

The strongest architectural form emerging from both theory and BitWalk's own empirical track record is **Architecture E (Hybrid Continuous/Discrete Recurrent Workspace Transformer)**, concretely:

- Insert **one** (first prototype) or **two weight-shared** (follow-up) **BitWalk Workspace Blocks** at the middle of the Transformer stack (for `Qwen2.5-Coder-0.5B-Instruct`, after layer 12 of 24; two-block variant after layers 8 and 16).
- **Do not** apply `H_out = H_in + alpha * D(Q(E(H_in)))` uniformly to every token at every step. Instead, maintain a small **persistent workspace state** $s_t = (b_t, c_t)$ composed of:
  1. **Discrete registers $b_t \in \{0,1\}^{R \times 64}$** (packed as $R$ `int64` words; e.g., $R=4$), responsible for **symbolic/structural state, exact error-resetting snapping, identity tracking, and discrete transitions**.
  2. **Continuous scratchpad $c_t \in \mathbb{R}^{R_c \times d_w}$** (e.g., $R_c=4, d_w=256$), responsible for **superposition over uncertain/branching hypotheses, fine-grained numerical magnitude, and smooth gradient highways** that prevent STE/quantization deadlock.
- Execute **$T \in \{1,2,4,8\}$ weight-tied recurrent transitions *inside* the workspace block**, cross-attending to a projected view of the Transformer's KV/hidden states, and inject the refined result back into the residual stream via a **zero-initialized gated cross-attention write** (`alpha = tanh(g)` starting at 0).
- **Do not** reuse the whole-sentence `SemanticCodec` as the internal state representation. Compressing an entire utterance into 4 static `int64` codes already failed on unseen wordings (`16.8%` vs `57.8%` text) and depth-6 equations (`9.0%` vs `37.1%` free vectors). Internal BitWalk registers must represent **incremental algorithmic/working-memory state transitions** (variable bindings, subgoal pointer, carry/parity/operator stack, verified frontier), not a lossless sentence autoencoder.

### Why NOT a pure discrete block?
Two complementary theorems in the 2025 literature pin down the exact trade-off:
- **Discrete NAR** (Rodionov & Prokhorenkova, ICML 2025) proves that separating discrete and continuous data flows with discrete state bottlenecks yields **zero-drift OOD generalization** on classical algorithms.
- **Reasoning by Superposition** (Zhu et al., NeurIPS 2025) proves that **continuous** latent thoughts solve directed graph reachability in $O(D)$ steps (diameter $D$) via superposition over parallel frontiers, whereas constant-depth discrete single-path CoT requires $O(n^2)$ steps.

BitWalk's *own* empirical record mirrors both theorems directly:
- **Where BitWalk wins:** Error-resetting discrete registers beat raw Coconut on 1.5B deduction length extrapolation (`77.0%` vs `50.0%` at 5–6 hops), and exact orthogonal RoPE superposition achieves `100%` lossless recovery at `135.6 dB` SNR (`D=256, T=32`).
- **Where pure discrete BitWalk loses:** On real school math (GSM8K, 1.5B), learned `int64` thoughts (`11.7%`) and Coconut (`14.1%`) both severely lag direct answering (`30.5%`) and text CoT (`63.3%`). In the standalone `BitWalkThinkingCore`, continuous free vectors slightly edge out `int64` registers on 64-step sums (`99.6%` vs `98.0%`) and chains (`99.6%` vs `99.2%`). On `semantic_codec`, `4 int64` dropped from `91.4%` (`new`) to `16.8%` (`unseen wordings`) and `9.0%` (`6 ops`).

Therefore, **betting on a pure discrete replacement for Transformer layers is unjustified**. Betting on a **hybrid discrete-state + continuous-superposition recurrent workspace**—with strict causal controls and explicit kill criteria—is scientifically defensible and uniquely plays to BitWalk's proven strengths (`int64` snapping, exact RoPE embedding, Triton/CUDA-Graph `0.40 ms/step` core, and KV-node memory).

---

## 2. Empirical Baseline: What Existing BitWalk Results Tell Us

Any long-term architecture must explain BitWalk's *failures*, not just its successes.

| Benchmark | Result | Crucial Takeaway for Architecture Design |
|---|---|---|
| **Exact RoPE Codec** (`theorem1_snr.md`) | `100.0%` recovery, `135.6 dB` SNR (`D=256, T=32`) vs `0.0%` standard RoPE | Exact even-frequency RoPE removes superposition cross-talk completely. The codec math is **not** the bottleneck. |
| **Thinking Core: 64-step chain & sums** (`thinking_core_head2head_*.md`) | `int64`: `99.2%` chain / `98.0%` sums; Continuous loop: `99.6%` / `99.6%`; Swapped control: `2.3%` / `13.7%` | A **weight-tied, step-index-free** recurrent block reading a frozen LLM's prompt states **once** extrapolates 8× beyond training depth (8 → 64). However, continuous free vectors match or slightly beat `int64` here. |
| **Thinking Core Speed** (`kernel_speedup.md`, README) | `0.40 ms/step` CUDA-graphed + Triton vs `2.22 ms` eager (`5.5×` faster) | Small latent loops are **launch-bound, not FLOP-bound**. Viable in LLMs only with CUDA Graphs / static shapes / fused kernels. |
| **1.5B Deduction & GSM8K** (`coconut_showdown_1_5b.md`) | Deduction 5–6 hops: `int64` **`77.0%`**, Coconut `50.0%`, text CoT `100%`. GSM8K: `int64` `11.7%`, Coconut `14.1%`, direct `30.5%`, text CoT `63.3%`. | Discrete snapping helps **symbolic multi-hop extrapolation** when trained with forced-use staging, but **destroys pretrained numeric/verbal fluency** when it replaces normal token generation on GSM8K. |
| **KV Node Graph** (`kv_graph.md`) | 16K stream, 8 spread rules: Full KV `97.7%` (`192 MB`); KV graph (no edges) `99.2%` (`3.38 MB`); Sliders (32 floats) `26.6%` | **Factorized addressable memory** (3.38 MB) radically beats fixed-size recurrent state vectors (32 floats) on long-horizon associative recall. A fixed `int64` register count cannot substitute for external/indexed memory. |
| **Variable HALT** (`variable_halt.md`) | Zero-masked HALT achieves `100%` (4 moves) / `91.0%` (16 moves) recovery under noise vs `82.6%` / `45.8%` unmasked | Variable-length / active-prefix masking reduces noise accumulation dramatically in exact RoPE codes. |
| **Semantic Codec** (`semantic_codec.md` + diagnostics) | `4 int64`: `91.4%` new (`d=1..3: 99–100%, d=4: 90.6%, d=5: 73.0%`), `16.8%` unseen wordings, `9.0%` 6-ops; `4 free vectors`: `99.4% / 11.6% / 37.1%`; Text: `100% / 57.8% / 72.9%` | (1) Reading `last_hidden_state` forced a 152-token raw-word shortcut (`35.1%` OOV on unseen wordings); learned `layer_mix` in follow-up diagnostics automatically downweighted the last 4 layers (`0.061–0.071`) vs mid-late layers 12–19 (`0.090–0.100`). (2) `bit_usage_loss` yielded high marginal entropy (`241/256`) but low **effective rank (`49.5/256` for 4 `int64`, `12.7/64` for 1 `int64`)**. (3) `EN↔EQ` bit flip rate was `10.2%` (`new`) and `19.6%` (`wording`). (4) Soft-BCE alignment + `tau` annealing collapsed `mean|logit|` to `0.14`, causing train/eval mismatch. |

**Direct design implication:** BitWalk's **previous failures** came from three preventable mistakes:
1. Using the LLM's **last layer** (optimized for next-token prediction, not semantics) or forcing discrete codes to **replace** pretrained residual computation on open-domain math.
2. Asking a **fixed-width global register bag** to both hold unbounded compositional trees *and* act as long-term associative memory.
3. Relying on **unaligned STE** without guarding logit scale, effective rank, or cross-view invariance.

---

## 3. Research Literature Review

Below is a structured analysis of the 10 requested research threads plus 6 directly relevant foundations/diagnostics.

### 3.1 Jamba / Jamba-1.5 — Hybrid Transformer-Mamba (Lieber et al., 2024; `arXiv:2403.19887`, `2408.12570`)
- **What it implements:** Interleaves Mamba SSM layers and standard attention layers (1:7 attention-to-Mamba ratio in Jamba-1.0) with sparse MoE FFNs inside a single causal backbone. Jamba-1.5 adds `ExpertsInt8` quantization and scales to 256K context.
- **What it demonstrates:** A small minority of global attention layers suffices to restore strong in-context learning and associative recall while cutting KV-cache size ~8× and achieving high long-context throughput.
- **What it does NOT demonstrate:** It does not add recurrent computational depth, discrete algorithmic state, or compositional/depth extrapolation; its state is continuous and linear-decaying between attention layers.
- **How BitWalk differs:** Jamba replaces *sequence-mixing* layers for KV efficiency. BitWalk adds *state-transition / computational-depth* blocks for iterative reasoning.
- **What to adapt:** **Interleaving ratio and sparse placement.** You do *not* need a BitWalk block in every layer—placing 1–2 blocks strategically (analogous to Jamba's sparse attention layers) preserves the pretrained Transformer manifold while adding a qualitatively different inductive bias.

### 3.2 Mamba & Mamba-2 (Gu & Dao, 2023, `arXiv:2312.00752`; Dao & Gu, 2024, `arXiv:2405.21060`)
- **What it implements:** Input-selective linear state-space recurrences over sequence length $L$. Mamba-1 uses diagonal transition matrices ($N=16$) with custom parallel selective scans; Mamba-2 introduces **Structured State Space Duality (SSD)**, restricting $A$ to scalar-times-identity per head so state size scales to $N=64\text{--}128$ via Tensor-Core matmuls (2–8× faster).
- **What it demonstrates:** $O(1)$ per-token inference memory over arbitrarily long sequences, strong modeling of smooth/continuous sequence statistics, and much improved associative recall as state size grows from 16 to 128.
- **What it does NOT demonstrate:** Exact unbounded associative recall (strictly weaker than KV attention / indexed memory for arbitrary multi-key retrieval), discrete branching, or algorithmic depth scaling per token.
- **How BitWalk differs:** Mamba recurs over *sequence time* $t = 1\dots L$ with a linear matrix recurrence. BitWalk recurs over *thinking depth* $k = 1\dots T$ with a nonlinear, cross-attending, discrete-snapped transition function.
- **What to adapt:** **Mamba-2's hardware Lesson**—structure the state transition so it maps cleanly onto dense GPU Tensor Cores or a single CUDA Graph launch, and recognize that $N=16$–32 scalar states collapse fast on multi-rule recall (exactly matching BitWalk's own `kv_graph.md` result where 32-float sliders got `26.6%` vs `99.2%` KV graph).

### 3.3 Universal Transformer (Dehghani et al., 2018 / ICLR 2019; `arXiv:1807.03819`)
- **What it implements:** Applies a *single* weight-tied Transformer block recurrently across depth $k = 1\dots T$, with per-token Adaptive Computation Time (ACT) halting probabilities $p_i^k = \sigma(W_h h_i^k + b_h)$ accumulating to $1 - \epsilon$ and a weighted average of intermediate states.
- **What it demonstrates:** Improved accuracy on algorithmic tasks (copy, bAbI, algorithmic reasoning) and NMT via depth-wise parameter sharing and adaptive ponder time.
- **What it does NOT demonstrate:** Stable retrofitting onto pretrained non-recurrent LLMs, reliable multi-step discrete state invariants, or non-collapsing ACT gates without careful ponder-cost tuning.
- **How BitWalk differs:** Universal Transformer shares weights across the *entire* model in continuous space. BitWalk leaves the pretrained Transformer untouched (plus LoRA) and isolates weight-tied recurrence inside a *small, discrete/hybrid workspace block*.
- **What to adapt:** **Weight tying across depth steps with step-independent transitions** (already used successfully in `BitWalkThinkingCore`) and the cautionary lesson that ACT's weighted-average readout mixes states across steps—which blurs *discrete* states! Discrete registers should **read out the halted state**, not average two discrete integers.

### 3.4 Looped Transformers (Giannou et al., ICML 2023, `arXiv:2301.13196`; Fan et al., ICLR 2025, `arXiv:2409.15647`)
- **What they implement:**
  - *Giannou et al.:* Hand-constructed weights turning a shallow looped Transformer into a programmable computer operating on a punch-card sequence (instructions, registers, scratchpad).
  - *Fan et al.:* Trained looped Transformers with adaptive step counts and intermediate supervision on iterative RASP-L operations (parity, copy, addition).
- **What they demonstrate:** Expressive universality (in principle) and **genuine length generalization** when trained with step-level/intermediate supervision and adaptive iteration counts.
- **What they do NOT demonstrate:** Generalization on free-form natural language without step supervision, nor robustness when operating inside a pretrained 0.5B–70B LLM without collapsing into shortcuts.
- **How BitWalk differs:** Explicit separation of **program state** (discrete registers) from **input memory** (frozen Transformer hidden states) rather than overwriting a shared token scratchpad in place.
- **What to adapt:** **Explicit intermediate-state/step supervision** during Stage 1/2 (analogous to BitWalk's `steps` / Rosetta supervision) and **input re-injection** (read-only memory cross-attention so loop iterations never overwrite the original problem).

### 3.5 Recurrent-Depth Transformers / Huginn (Geiping et al., NeurIPS 2025; `arXiv:2502.05171`)
- **What it implements:** A **prelude–core–coda** sandwich architecture (`huginn-0125`, 3.5B params, 800B tokens): a fixed *prelude* maps input tokens to latent space, a weight-tied *core* block iterates $r$ times with a learned **input-re-injecting adapter** combining `(prelude_state, current_state)` at every loop, and a fixed *coda* maps back to logits. Trained from scratch with randomized loop counts $r$ (no specialized CoT data required).
- **What it demonstrates:** Test-time scaling via continuous latent depth without generating extra text tokens; matching much larger parameter footprints on math/coding benchmarks at higher $r$, with zero-shot per-token adaptive compute and KV sharing options.
- **What it does NOT demonstrate:** Exact discrete state fidelity over very long horizons (64+ steps), clean retroactive grafting onto a *standard* pretrained LLM without massive pretraining (800B tokens), or immunity to "depth without composition" shortcuts.
- **How BitWalk differs:** Huginn loops a **large continuous Transformer core** trained from scratch across all tokens. BitWalk investigates grafting a **tiny discrete/hybrid workspace block** onto an **existing pretrained LLM** (0.5B) to run on a single 12 GB GPU.
- **What to adapt:** **The Prelude–Core–Coda sandwich + input-re-injecting adapter** (exactly mirroring why BitWalk's `EncodeBridge` facts memory prevents drift!) and **randomized training loop depth** $r \sim P(r)$ so inference depth can scale at test time.

### 3.6 Ouro / LoopLM & 2025–2026 Latent Loop Diagnostics (`arXiv:2510.25741`)
- **What it implements:** Pretrained Looped Language Model treating loop depth $T$ as a third scaling axis alongside parameters and tokens, using **entropy-regularized adaptive depth allocation** to prevent halting gates from collapsing to loop 1.
- **What it demonstrates:** Strong parameter efficiency and improved reasoning benchmarks when loop depth is trained natively with regularized exit gates.
- **What it does NOT demonstrate (and critical failure mode!):** Recent diagnostic studies of LoopLMs (including Ouro and Huginn) uncover **"depth without composition"**: extra loops boost atomic/single-hop accuracy, while **conditioned multi-hop composition can still collapse** because the model exploits shortcuts anchored to the prompt prefix rather than composing intermediate loop outputs.
- **How BitWalk differs:** BitWalk's **forced-use masking** and **swapped-thought causal control** explicitly detect and block prompt-prefix shortcuts—a diagnostic discipline most LoopLM papers only added retroactively.
- **What to adapt:** **Entropy-regularized halting priors** (to prevent exit-at-step-1 collapse) and **causal intermediate-state intervention tests** (swapping loop-$k$ state independently of the prompt prefix) as mandatory evaluation gates.

### 3.7 Coconut & *Reasoning by Superposition* (Hao et al., 2024, `arXiv:2412.06769`; Zhu et al., NeurIPS 2025, `arXiv:2505.12514`)
- **What they implement:** Feed the LLM's final hidden state directly back as the next input embedding ("continuous thought") via a staged curriculum replacing CoT steps with latent steps. Zhu et al. analyze this formally via directed graph reachability.
- **What they demonstrate:** Empirically better breadth-first planning than greedy CoT on synthetic logic (ProsQA) with fewer tokens; theoretically, continuous thoughts hold a **superposition of multiple frontier nodes** ($O(D)$ steps vs $O(n^2)$ for constant-depth discrete single-path CoT).
- **What they do NOT demonstrate:** Length generalization beyond training depth on deduction (BitWalk's 1.5B test showed Coconut dropping from `100%` to `50.0%` at 5–6 hops vs BitWalk's `77.0%`), nor competitive real-world GSM8K performance without massive synthetic data (Coconut used 385k synthetic examples; on 7.3k GSM8K it scored `14.1%` vs `63.3%` CoT).
- **How BitWalk differs:** Coconut loops *sequentially in token time* through the entire 1.5B LLM (bloating sequence length and KV cache). BitWalk loops *vertically inside a compact workspace* (0.40 ms/step) and introduces discrete error-resetting snapping.
- **What to adapt:** **Keep a continuous superposition channel $c_t$ alongside discrete registers $b_t$**! A pure discrete bottleneck literally gives up the $O(D)$ parallel-frontier advantage proved by Zhu et al.

### 3.8 Discrete Neural Algorithmic Reasoning (Rodionov & Prokhorenkova, ICML 2025; `arXiv:2402.11628`)
- **What it implements:** Modifies the Encode–Process–Decode GNN algorithmic reasoner with **feature discretization (discrete bottlenecks)**, **hard attention**, and an **explicit separation between discrete and continuous data flows**, trained with algorithmic hint/state-transition supervision.
- **What it demonstrates:** **Zero OOD error** and **formal correctness proofs** on arbitrary test inputs across multiple CLRS single-task and multitask algorithmic benchmarks.
- **What it does NOT demonstrate:** Unsupervised discovery of discrete algorithms from raw natural-language next-token prediction alone, or integration with a pretrained LLM lacking step-level ground-truth hints.
- **How BitWalk differs:** BitWalk operates on learned `int64` bit patterns inside/alongside an LLM on natural-language tasks, using RoPE superposition instead of predefined tabular node/edge enums.
- **What to adapt:** **Explicit architectural separation of discrete and continuous streams** (never smash discrete symbols and continuous floats together into an unnormalized MLP before quantization) and **hard/sparse routing** when reading discrete memory keys.

### 3.9 Token Assorted (Su et al., ICML 2025; `arXiv:2502.03275`)
- **What it implements:** Stage 1 trains a VQ-VAE (2-layer Transformer encoder/decoder, codebook size 64 for ProntoQA/ProsQA, 512 for mazes, 1024 for math) with Conv1D compression ($r=16$ in some variants) to discretize reasoning trace chunks. Stage 2 freezes the VQ-VAE and fine-tunes Llama-3/3.2 with a **randomized mixing strategy** blending discrete latent tokens and regular text tokens.
- **What it demonstrates:** Consistent accuracy gains and shorter reasoning traces on MATH, GSM8K, and Fresh-Gaokao-Math relative to pure text CoT and pure latent baselines.
- **What it does NOT demonstrate:** End-to-end differentiable recurrent computation *inside* Transformer layers, or generalization to unseen algorithmic depth without text anchors.
- **How BitWalk differs:** Token Assorted keeps discrete latents **in the token stream** (replacing chunks of text with VQ codes in a frozen Stage-1 tokenizer). BitWalk uses **factorized lookup-free `int64` codes** ($2^{64}$ implicit codes per register vs $64\text{--}1024$ explicit VQ entries) inside a recurrent transition loop.
- **What to adapt:** **Randomized mixing of discrete latent states and text** (critical insight for BitWalk's GSM8K failure! Mixing beats all-or-nothing replacement), and **decoupling Stage 1 discrete representation learning from Stage 2 LLM integration**.

### 3.10 Supporting Foundations (Concise Matrix)

| Paper | Implements & Demonstrates | Limit / Failure Mode | Adaptation for BitWalk |
|---|---|---|---|
| **Pause Tokens** (Goyal et al., ICLR 2024; `arXiv:2310.02226`) | Learned `<pause>` tokens appended to prefix give extra latent FLOPs; improves QA/GSM8K when *both* pre- and fine-tuned. | Gains vanish when fine-tuned only; no persistent state or halting. | Confirms **control requirement**: any BitWalk block gain must beat compute-matched pause/register tokens! |
| **Mixture-of-Depths & MoR** (Raposo et al., 2024; `arXiv:2404.02258`) | Static top-$k$ router skips layers for easy tokens; MoR routes tokens across recursion depths with 50% speedups. | Dynamic ragged routing breaks CUDA Graphs; hard to load-balance. | Prefer **workspace invocation** (fixed shape) or top-$k$ static masking over dynamic per-token Python branching. |
| **Shared Global Workspace** (Goyal et al., ICLR 2022; `arXiv:2103.01197`) | Small capacity-limited workspace; specialists compete via attention to write, then broadcast back ($O(N)$ vs $O(N^2)$). | Low workspace capacity creates severe bottlenecks for high-entropy tasks. | **Strongest cognitive blueprint** for Answer #1: route Transformer tokens into a compact workspace instead of quantizing every token. |
| **FSQ & LFQ** (Mentzer et al., ICLR 2024, `2309.15505`; Yu et al., ICLR 2024, `2310.05737`) | Implicit grid / binary codebooks with zero learned lookup tables; eliminates VQ codebook collapse up to $2^{18}$+ codes. | Still vulnerable to **bit correlation / low effective rank** (seen in BitWalk's `erank=49.5/256`). | BitWalk's `LearnedBitWalkFSQ` is essentially 64-bit LFQ + RoPE embedding; add explicit full-bit decorrelation without shrinking logits. |
| **STE Theory** (Bengio et al., 2013; Yin et al., ICLR 2019, `1903.05662`) | Coarse gradient converges on population loss **iff** positively correlated with clean population gradient; bad surrogate causes instability near minima. | Biased gradient fails when pre-activations drift outside surrogate support or collapse near 0. | Explains BitWalk's `mean|logit|=0.14` collapse and sensitivity to cosine schedule. Guard `|z|` scale & surrogate shape. |
| **DEQ & JFB** (Bai et al., 2019; Fung et al., 2022) | Infinite-depth fixed-point $z^\star = f(z^\star, x)$ with $O(1)$ memory via IFT; JFB drops Jacobian inverse when $f$ is contractive. | Discrete snapping breaks exact differentiability; reasoning trajectories are *orbits*, not fixed points! | Use finite-depth truncated BPTT ($T \le 8$) + activation checkpointing, not DEQ, for multi-step *algorithmic* updates. |
| **DeepMDP, DBC & PSRs** (Gelada 2019; Zhang 2021; Littman/Singh 2001–02) | Bisimulation metrics equate behaviorally identical states; PSRs encode state as sufficient predictions of future tests. | Exact bisimulation requires transition + reward/prediction losses, not pixel/sentence reconstruction. | Replace sentence-autoencoder losses with **predictive/transition-consistency losses** (align states by future behavior/answer, not wording). |
| **MuZero** (Schrittwieser et al., 2020; `arXiv:1911.08265`) | Decouples representation $h$, latent dynamics $g(s,a)$, and prediction $f(s)$; learns value-equivalent world model with no observation reconstruction. | Vulnerable to compounding model error over long unrolls without ground-truth anchoring. | Map directly onto BitWalk: $E$ = representation, $T$-step loop = dynamics, $D$ + LM head = prediction, plus **periodic prompt re-anchoring**. |

---

## 4. Architecture Comparison (A–E)

All comparisons assume an LLM backbone of comparable scale (`Qwen2.5-Coder-0.5B`, $L=24, d=896$) and evaluate **retrofitting / post-training feasibility** as well as from-scratch scaling.

| Dimension | **A. Standard Transformer** | **B. Recurrent-Depth Transformer** (Huginn / Ouro) | **C. Transformer + Mamba-2 Hybrid** (Jamba-style) | **D. Transformer + Pure Discrete BitWalk Block** | **E. Hybrid Continuous/Discrete Recurrent BitWalk Transformer** *(Recommended)* |
|---|---|---|---|---|---|
| **Architecture** | $L$ distinct attention+MLP layers | Prelude + $T\times$ shared core (+ adapter) + Coda | Interleaved attention (1:7) + Mamba-2 SSD layers | Backbone + 1–2 inserted `E → Q → T×f_disc → D` blocks | Backbone + 1–2 workspace blocks maintaining `(b_t ∈ {0,1}^{R×64}, c_t ∈ ℝ^{R_c×d_w})` with `T×f_hyb` |
| **Parameter sharing** | None across layers | Full sharing across core loops | None across layers (unless looped) | Transition weights shared across $T$ inner steps (and optionally blocks) | Transition weights shared across $T$ inner steps (and optionally blocks) |
| **Recurrent axis** | None (autoregressive text only) | Depth ($T$) at every token | Sequence ($L$) linear recurrence | Depth ($T$) inside workspace (+ optional persistent $b_t$ across tokens) | Depth ($T$) inside workspace + gated persistent $(b_t, c_t)$ across tokens |
| **Memory (inference)** | $O(L \cdot S)$ KV cache (`50 MB` @ 4K for 0.5B) | $O(L_{\text{eff}} \cdot S)$ KV unless KV shared across loops | $O(L_{\text{attn}} \cdot S + L_{\text{ssm}} \cdot N)$ (~4–8× smaller KV) | Backbone KV + $O(R \cdot 8\text{ B})$ registers (`32 B` for $R=4$!) | Backbone KV + $O(R \cdot 8\text{ B} + R_c d_w \cdot 2\text{ B})$ (`~2 KB` for $R=R_c=4$) |
| **Training requirements** | Standard NTP + SFT/RL | Best from scratch (800B tokens in Huginn); fragile to retrofit | From scratch or heavy continual pretraining | Hardest: STE bias + logit collapse + forced-use staging + decorrelation | Moderate: continuous warmup → discrete alignment → gated (`α=0`) interleaving |
| **Inference cost / tok** | $1.0\times$ (`0.72 GFLOPs` dense) | $\approx 1 + (T-1) \frac{L_{\text{core}}}{L}$ (large: e.g. 2–4×) | $\le 1.0\times$ at long context (faster prefill & decode) | $1.05\text{--}1.26\times$ (`T=1..8`, `R=4`, CUDA-graphed) | $1.06\text{--}1.28\times$ (`T=1..8`, `R=4, R_c=4`, CUDA-graphed) |
| **Compositional / depth gen.** | Poor beyond trained depth without CoT | Good on smooth/implicit depth; risks "depth without composition" | Weak (fixed state decay, linear mixing) | Strongest **when** states are exact & supervised (Discrete NAR); brittle otherwise | **Best balance:** discrete $b_t$ snaps exact state, continuous $c_t$ preserves frontier superposition |
| **Long-horizon stability** | Stable with full KV; quadratic cost | Drift/collapse over large $T$ unless input re-injected | Smooth decay; forgets exact facts without attention layers | Error-resetting via snapping—zero continuous drift, **catastrophic** bit-flip jump if wrong | Discrete anchor prevents continuous drift; continuous residual buffers single-bit flip |
| **Known failure modes** | Context bloat, sequential greedy CoT | Shortcut exit, high FLOPs/token, prompt-prefix anchoring | Weak exact multi-key recall | STE deadlock, logit collapse (`|z|→0`), low `erank`, GSM8K fluency loss | Gate `α→0` ignoring block, modality conflict between $b_t$ and $c_t$ (needs forced-use + causal swaps) |

### Key Strategic Takeaway from the Matrix
Compare **B (Huginn)** vs **E (Hybrid BitWalk)**:
- **B** requires running a *full-width* Transformer block ($d=896$ or $2048+$) for every loop iteration on every token, costing 2–4× backbone FLOPs.
- **E** runs a **narrow workspace** ($d_w=256$, 4.8M params, 9.5 MB) for $T$ inner iterations, costing only **5.5–26% extra FLOPs** (or <3% if invoked sparsely), while adding a **qualitatively distinct inductive bias** (discrete snapping + separated continuous superposition) that pure continuous recurrence lacks.

---

## 5. Designing the BitWalk Block

### 5.1 Critique of Single-Pass `H_out = H_in + alpha * D(Q(E(H_in)))`
Consider the stateless single-pass residual block:
$$H_{\text{out}} = H_{\text{in}} + \alpha \cdot D\bigl(Q(E(H_{\text{in}}))\bigr)$$

As a long-term reasoning primitive, this form has **three fundamental weaknesses**:
1. **No iterative depth:** It adds at most 1 step of discrete bottlenecking—strictly less expressive than a 2-layer MLP without recurrence. Worse, because $Q$ is lossy, `H_in` already contains the unquantized information, so gradient descent trivially drives $\alpha \to 0$ (bypass collapse) unless forced to use the quantized branch.
2. **Bottleneck-vs-fidelity paradox:** On open-domain text (GSM8K, code), quantizing a dense token vector $h_i \in \mathbb{R}^{896}$ into 64 bits destroys pretrained numerical and lexical precision; the residual bypass must carry everything important anyway.
3. **No state transition:** There is no `s_{k+1} = F(s_k, M)` dynamics—only a discrete autoencoder wrapped in a skip connection.

### 5.2 Recommended Architecture: Inner-Recurrent Hybrid Workspace Block

Instead of single-pass `D(Q(E(H)))`, execute **$T$ weight-tied recurrent transitions *inside* the workspace**, with **read-only cross-attention** into the Transformer's hidden states $M$ (preventing drift, per Huginn's adapter and BitWalk's `EncodeBridge` facts memory) and **separated discrete/continuous state streams** (per Discrete NAR and *Reasoning by Superposition*).

```mermaid
flowchart TD
    Hin["Transformer Residual Stream H_in (B, L, d_llm)"] --> RMS["RMSNorm + Linear Memory Proj"]
    RMS --> Mem["Read-Only Memory M (B, L, d_w)"]
    Hin --> Seed["Cross-Attn Read / Init E(H_in)"]
    Prev["Optional Persistent State (b_prev, c_prev)"] -. "carry across tokens/clauses" .-> Init
    Seed --> Init["Initial State: b_0 (R x 64 bits), c_0 (R_c x d_w)"]

    subgraph Loop["Weight-Tied Inner Loop (k = 0 .. T-1, shared params, CUDA-graphed)"]
        direction TB
        RO["Exact RoPE Embed: v_k = RoPE_exact(b_k)"] --> Sep["Two-Stream Transition Block f_theta"]
        Ck["Continuous State c_k"] --> Sep
        Mem -. "causal cross-attn" .-> Sep
        Sep --> Zb["Bit Logits z_{k+1} (R x 64)"]
        Sep --> Dc["Continuous Update c_{k+1} (gated residual)"]
        Zb --> Q["Q: Sign+STE (+ norm/decorr guard)"]
        Q --> Bn["Next Discrete Codes b_{k+1} (int64)"]
        Sep --> Halt["Optional Halt Gate p_k = sigma(w^T [v_k; c_k])"]
    end

    Init --> Loop
    Bn --> Dec["Cross-Register Decoder D (M_out=4 soft tokens)"]
    Dc --> Dec
    Dec --> Gate["Zero-Init Residual Gate: alpha = tanh(g)"]
    Gate --> Add(("+"))
    Hin --> Add
    Add --> Hout["H_out (B, L, d_llm)"]
```

### 5.3 Detailed Design of Each Subcomponent

1. **Input Interface (`H_in → M`):**
   - Take Transformer hidden states $H_{\text{in}} \in \mathbb{R}^{B \times L \times d_{\text{llm}}}$ at **mid-depth** (e.g., layer 12 of 24 in Qwen2.5-Coder-0.5B—*not* layer 24's next-token-dominated output, confirmed by our `layer_mix` measurement showing layers 12–19 weighted `0.090–0.100` vs layers 21–24 at `0.061–0.071`).
   - Apply `RunningNorm` / `RMSNorm` + linear projection to workspace width $d_w = 256$. **Do not** add a raw-token `Contrast` + `Conv1d(4)` shortcut, which caused `35.1%` OOV fragility on unseen wordings in `semantic_codec`.
2. **Learned Semantic Projection ($E$):**
   - Initialize $R$ discrete register queries and $R_c$ continuous workspace queries that causally cross-attend to $M$ (respecting autoregressive prefix mask so token $t$ only ever reads positions $\le t$!).
   - **Never** treat `b_0` as a lossless sentence summary. Its role is to bind the *initial working state* (current goal, operator context, active variable handle) before iteration.
3. **Discrete BitWalk Registers ($b_k \in \{0,1\}^{R \times 64}$):**
   - Each register packs 32 two-bit symbols into one `int64`, mapped to $v_k \in \mathbb{R}^{256}$ via `RoPEBitWalkCodec(mode="exact")` (`135.6 dB` SNR, zero cross-talk, single fused Triton kernel).
   - Quantization $Q$: `LearnedBitWalkFSQ` with **hard STE from training step 0** (avoid `tau` annealing mismatch with soft BCE targets) and a **scale guard** (normalized input `3 * W * LN(h)` so `mean|logit|` stays in $[1.5, 4.0]$).
   - **Crucial fix for `erank`:** Regularize bit balance and **full-width `R×64` off-diagonal correlation** on `tanh(z/2)` (never forcing `z→0`).
4. **Recurrent State-Transition Network ($f_\theta$):**
   - **2 Transformer layers** at width $d_w = 256$ (8 heads, `2.10M` params total):
     - Stream 1 (`b_k`): reads `v_k` (from `int64` via exact RoPE) and attends to `c_k` and `M`.
     - Stream 2 (`c_k`): attends to `v_k`, `c_k`, and `M`, updating via **gated residual** (`c_{k+1} = c_k + g_c * Δc_k`, encouraging contractive/stable dynamics).
   - **Step-index free:** Like `BitWalkThinkingCore`, $f_\theta$ never receives $k$, enabling zero-shot depth extrapolation (e.g., trained at $T \in [1,4]$, tested at $T=8, 16, 32$).
   - **No exact weight copying from token embeddings:** Discrete registers evolve strictly inside the workspace; they are re-projected cleanly only at exit.
5. **Optional Persistent Memory:**
   - Two distinct tiers (do *not* conflate them!):
     - **Working registers** $(b, c)$: fast, small (`~2 KB`), updated every invocation; holds the *current computation*.
     - **Indexed episodic memory** (BitWalk's `KVNodeGraph`, `~3.4 MB` for 16K tokens): key-value store accessed by sparse/hard read-write queries when a rule/fact falls outside local context or exact recall over 4K–32K tokens is required.
6. **Continuous Projection Back ($D$ + $\alpha$):**
   - **Cross-register decoder `CrossDecodeBridge`:** jointly reads *all* $R$ discrete vectors $v_T$ and $R_c$ continuous vectors $c_T$, projecting to $M_{\text{out}}$ (e.g., 4) workspace outputs (or directly to the query token position(s) via cross-attention: $H_{\text{out}} = H_{\text{in}} + \alpha \odot \text{CrossAttn}(H_{\text{in}}, [v_T; c_T])$).
   - **Crucial detail:** Initializing $\alpha = \tanh(g)$ with $g = 0$ (Flamingo-style gated residual) ensures at initialization the Transformer is **bit-for-bit identical** to pretrained `Qwen2.5-Coder-0.5B-Instruct`—preserving pretrained fluency!
   - **Readout rule:** Emit the **final (or halted) discrete state** $b_T$, *not* a weighted ACT average across steps (averaging integer codes produces invalid hybrid states).

---

## 6. Mathematical Investigation

### 6.1 Information Preservation & Data Processing Inequality
For any Markov chain $X \to H_{\text{in}} \xrightarrow{E} Z \xrightarrow{Q} b \xrightarrow{D} \hat{Y}$:
$$I(X; \hat{Y}) \le I(b; \hat{Y}) \le H(b) \le 64 R \text{ bits}$$
- **Implication for single-pass codecs:** A depth-5 equation in `meanings.py` has $\approx 43$ bits of entropy; depth-6 has $\approx 50$ bits. In principle $R=1$ (64 bits) suffices, *only* if bit correlation is zero. Empirically, BitWalk's `1 int64` achieved `erank = 12.7/64`, `2 int64` achieved `32.5/128`, and `4 int64` achieved `49.5/256`. By the subadditivity bound, correlated bits drastically lower usable channel capacity below $64R$.
- **Implication for internal blocks:** If the workspace tries to encode an *entire* prompt ($H \gg 256$ bits), DPI guarantees catastrophic loss. It succeeds **only** because $M$ (read-only memory) remains accessible at every step $k$, so $b_k$ only needs to hold the **working state** (entropy $H(s_k \mid M) \ll 64R$), not the full input!

### 6.2 State Sufficiency & Predictive State Representations (PSRs)
A discrete/hybrid state $s_k = (b_k, c_k)$ is **sufficient** for a task target $Y$ given history $x$ iff:
$$P(Y \mid x, s_k) = P(Y \mid s_k, M_{\text{ext}})$$
In PSR terms (Littman, Sutton & Singh, 2001–02), $s_k$ need not reconstruct the *surface input* $x$ (which is why sentence-autoencoding in `semantic_codec` wasted bits on phrasing!). It only needs to predict **future tests** (next transition outcome, solution value, branch feasibility).
- **Necessary condition:** Aligning $E(x)$ and $E(x')$ for semantically equivalent inputs $x \sim x'$ should use **future-prediction / transition equivalence**, *not* token reconstruction.

### 6.3 Bisimulation & State Abstraction Error Bounds
Define the **bisimulation metric** (DeepMDP / DBC; Gelada 2019; Zhang 2021) between two latent states $s, s'$ under transition $T_\theta$ and downstream prediction/value head $f$:
$$d_\sim(s, s') = |f(s) - f(s')| + \gamma \, W_1\bigl(T_\theta(\cdot \mid s), T_\theta(\cdot \mid s')\bigr)$$
If quantization $Q$ maps $s \mapsto \hat{s}$ with bounded distortion $d_\sim(s, \hat{s}) \le \epsilon$, then over a $K$-step rollout with discount $\gamma < 1$, the value/prediction error is bounded by:
$$\sup_s |V(s) - V(\hat{s})| \le \frac{\epsilon}{1 - \gamma}$$
- **Failure condition (non-contractive exact logic!):** In exact arithmetic or symbolic deduction, $\gamma = 1$ (no discounting—a single wrong carry at step 3 ruins step 64). Error grows as **$O(K \epsilon)$** unless **snapping corrects small drift back to exact lattice points**:
  $$\text{If } \|\delta_k\|_\infty < \frac{\Delta}{2} \implies Q(s_k^\star + \delta_k) = s_k^\star \implies \text{exact error } \epsilon_{\text{eff}} = 0!$$
  This is the **single cleanest mathematical justification for discrete BitWalk registers**: continuous errors below the quantization half-margin $\Delta/2$ (i.e., logit margin $|z_{k,j}| > \text{noise}$) are **completely erased at every step**, turning exponential error growth $O(L^K \delta)$ into zero error—*provided* the margin holds!

### 6.4 Discrete Quantization Error & Exact RoPE Embedding
Let $b \in \{0,1\}^{64}$ be mapped to $v(b) \in \mathbb{R}^D$ by `RoPEBitWalkCodec(mode="exact")`. For $T_{\text{sym}} = 32$ 2-bit symbols and $4 T_{\text{sym}} \le 2D$ ($D \ge 64$), the rotated basis atoms are pairwise orthogonal (modulo exact antipodal sign pairs when $4 T_{\text{sym}} > D$). Thus:
- **Forward embedding error is $0$** (verified empirically at `135.6 dB` SNR for $D=256$).
- **Hamming distance → Euclidean distance:** If two codes differ in $h$ of the $32$ 2-bit symbols, then since each symbol has unit energy scaled by $1/\sqrt{32}$:
  $$\|v(b) - v(b')\|_2^2 = \frac{2h}{32} = \frac{h}{16} \quad (\text{exact orthogonal case})$$
  **Consequence (fragile geometry!):** A **1-bit flip** changes $\|v\|_2$ by `0.25`, which is **independent of bit position** (there is no MSB vs LSB hierarchy!). That makes *learned binary codes* bad at representing smooth magnitudes (e.g., `57` vs `56` in `semantic_codec`'s depth-6 failure) unless the network learns a distributed/Gray-like code—which takes capacity and training signal. Continuous stream $c_k$ handles magnitudes naturally!

### 6.5 Straight-Through Estimators (STE): Exact Convergence Conditions
Following Yin et al. (ICLR 2019), let $q(z) = \mathbf{1}[z > 0]$ and backward surrogate $\sigma(z) = \text{sigmoid}'(z)$. The coarse gradient $\tilde{\nabla}\mathcal{L}$ satisfies population descent **only if**:
$$\bigl\langle \mathbb{E}[\tilde{\nabla}\mathcal{L}(\theta)], \; \nabla \mathcal{L}_{\text{pop}}(\theta) \bigr\rangle > 0$$
Three concrete failure modes directly violate this condition:
1. **Saturation / dead bits:** If $|z_j| \gg 5$, $\sigma'(z_j) \approx 0$ → gradient vanishes, locking wrong bits permanently.
2. **Collapse near zero:** If $|z_j| \ll 0.5$ (as happened in our diagnostic run at `mean|logit|=0.14` under soft-BCE alignment + `tau` annealing), $\text{sign}(z_j)$ flips randomly on minibatch noise, making the forward pass uncorrelated with the backward surrogate!
3. **Recurrent bias amplification:** Composing $T$ STE gates multiplies the surrogate Jacobian mismatch across steps: $\prod_{k=1}^T \tilde{J}_k$. Even mild angular error $\phi$ between $\tilde{J}_k$ and the true descent direction compounds to $T \phi$, pushing the update outside the positive-correlation half-space ($\langle \tilde{\nabla}, \nabla \rangle \le 0$) for large $T$!

**Concrete guardrails:**
- Keep pre-quantization logits normalized and scaled (`3 * W * LN(h)`), targeting `mean|logit| ∈ [1.5, 4.0]`.
- Keep inner recurrent depth small during initial training ($T \le 4$), and detach/truncate gradients beyond 4–8 steps if needed.
- Never apply soft `sigmoid` targets toward a moving unconfident teacher (`zb.sigmoid()`).

### 6.6 Recurrent Stability: Fixed Points vs. Algorithmic Orbits
- In **DEQ / contraction theory** (Banach fixed-point theorem), a Lipschitz constant $L_f < 1$ is *sufficient* for convergence to a unique fixed point. A spectral radius $\rho(\partial f_\theta / \partial s) < 1$ at the fixed point is a different, weaker condition: it gives convergence only from nearby starts.
- **Crucial nuance for reasoning:** Classical algorithms do **not** want a single contractive fixed point! Counting $0 \to 1 \to 2 \to \dots \to 64$ or traversing a 6-hop graph is a **trajectory of distinct states** (an orbit), only reaching a fixed point upon `HALT`!
- **Condition for stable orbits in a hybrid block:**
  - The **continuous stream** $c_k$ should be mildly contractive / gated-residual ($\|c_{k+1} - c_k\| \le \beta \|c_k\|$ or LayerNorm-bounded) so norms never explode for $T \gg T_{\text{train}}$. (Only the norm bound does that: $\|c_{k+1} - c_k\| \le \beta \|c_k\|$ alone still allows growth like $(1+\beta)^T$.)
  - The **discrete stream** $b_k$ lives on the finite hypercube $\{0,1\}^{64R}$ — **its norm is identically bounded for all $T \to \infty$**! Stability reduces to **margin preservation**: at every $k$, the smallest $|z_{k,j}|$ must stay larger than the largest disturbance of any logit. A positive ratio is not enough.

### 6.7 Gradient Propagation (BPTT vs. JFB vs. Step Supervision)
- **Full BPTT through $T$ discrete steps** has memory $O(T \cdot d_w)$ (tiny: ~10–50 MB for $R=4, d_w=256, T=8$!) and exact coarse gradients, **making full BPTT completely affordable** on an RTX 5070 12GB (unlike full-width Transformer loops!).
- **JFB (Jacobian-Free Backprop)** only holds near contractive fixed points—**inappropriate** for discrete algorithmic orbits.
- **Best strategy for $T > 8$:** Randomized truncation / **step-level auxiliary supervision** (loss applied at intermediate steps $k$ when available, as in Fan et al. 2025 and BitWalk's `steps` loss), which breaks the $O(T)$ vanishing/bias-compounding horizon down to $O(1)$ per transition step!

### 6.8 Compositional Transition Functions
For a single learned transition $f_\theta$ to generalize across unseen operation compositions $g \circ h$ (never paired in training):
- **Necessary algebraic condition:** $f_\theta$ must act **locally/equivariantly on the current state and active instruction**, not memorize global `(prompt, final_answer)` hashes. Concretely: $f_\theta(s_k, M)$ must be **time-homogeneous** (no step-index embedding) and satisfy approximate **semigroup compositionality**: applying $f_\theta$ twice from $s$ matches composing the underlying operators $\phi_{\text{op}_2} \circ \phi_{\text{op}_1}$.
- **Failure condition:** If $M$ allows $f_\theta$ to read out the whole problem and jump straight to the answer in step 1 (prefix shortcut), $f_\theta$ learns a depth-dependent lookup table instead of an operator—explaining LoopLM's "depth without composition" failure.

### 6.9 Hierarchical Memory & Variable-Depth Computation
- A flat fixed register bank of $R$ `int64` words has strictly finite state capacity $2^{64R}$ and **zero $O(1)$ random-access addressing** over growing context $L$.
- Combining **registers** ($O(1)$ working memory, e.g. $R=4$) + **read-only prompt memory $M$** (or **KV-node graph** for $>16\text{K}$ streams) gives the minimum hierarchy required for Turing-like execution: finite control + addressable external tape.
- **Variable-depth halting:** With halting probability $p_k = \sigma(w^\top [v_k; c_k])$ and **entropy-regularized prior** (Ouro) or explicit step-penalty + HALT masking (`variable_halt.md`), the discrete register emits at the *first* halted step $k^\star$ (hard stop at inference; expected loss $\sum_k P(\text{halt}=k)\,\mathcal{L}(s_k)$ during training).

### 6.10 Summary: Concrete Conditions for Success vs. Failure

| Will **WORK** when all hold: | Will **FAIL** when any hold: |
|---|---|
| 1. Working state entropy $H(s_k \mid M) \ll 64R$ with `erank` > 50% of bits | 1. Block must compress entire prompt / unbounded tree into fixed $R$ registers |
| 2. Margin stays well-separated (`mean\|logit\| ∈ [1.5, 4.0]`) | 2. Logits collapse (`\|z\| < 0.5`) or saturate (`\|z\| > 8`) killing STE correlation |
| 3. Task benefits from **exact iterative state transitions** (multi-hop, symbolic, counting) | 3. Task is smooth/lexical/open-domain arithmetic better served by continuous flow or text CoT |
| 4. Anti-shortcut training forces step-$k$ state to carry information (causal swap drops score to chance) | 4. Residual gate $\alpha \to 0$ or prefix shortcut bypasses the loop |
| 5. Read-only memory $M$ re-anchors every step; indexed memory handles $>4\text{K}$ recall | 5. Fixed register bank is asked to memorize unbounded associative facts |

---

## 7. Direct Answers to All 10 Research Questions

1. **Every token or compact global workspace?**
   **Compact global workspace** (with causal cross-attention to prefix tokens). Quantizing every token destroys pretrained fluency, bloats compute, and breaks open-domain math (GSM8K `11.7%`). A compact workspace matches Global Workspace Theory, cuts FLOPs to `5–26%`, and allows CUDA-graphed inner loops. *(Caveat: if a token-level variant is ever tested, only route top-$k$ "hard" tokens via static MoD-style masking.)*
2. **Should each BitWalk block maintain separate registers?**
   **Yes, for register *state*; optionally share for *transition weights*.** If two blocks are placed at layers 8 and 16, block 2 should start from block 1's emitted state $(b^{(1)}, c^{(1)})$ as a **residual refinement** (via cross-attention or projection), *not* overwrite layer 8's registers silently before layer 16—because layers 9–15 may mutate the representation significantly.
3. **Should transition weights be shared across blocks?**
   **Test both, default to *shared* transition weights (`f_theta`) with *block-specific* thin input/output adapters (`E_i, D_i`).** This mirrors Huginn's prelude–core–coda logic and encourages a **single domain-general transition operator** across depth, while cutting trainable parameters in half (`4.8M` vs `9.5M`). Switch to independent transitions only if shared weights hit gradient interference between early (parsing/binding) and late (reasoning/verification) layers.
4. **Should the Transformer decide when to invoke BitWalk?**
   **Not in Prototype 1.** Learned routing gates collapse to "never invoke" (lazy bypass) early in training unless heavily regularized (MoD/Ouro findings). In Prototype 1, invoke BitWalk deterministically at the block boundary (with learnable $\alpha$ initialized at 0 and forced-use dropout/masking during training). Add a learned invocation gate **only after** the block beats compute-matched baselines unconditionally.
5. **Variable number of recurrent steps?**
   **Yes for inference, fixed/randomized $T \sim \{1,2,4,8\}$ during training.** Fixed-$T$ wastes compute on trivial tokens (`"the"`, `"."`) and under-computes hard ones. Train with randomized $T$ + auxiliary halting loss (or entropy-regularized prior from Ouro), and evaluate `T = 1, 2, 4, 8` curves first before enabling learned early exit.
6. **How should discrete state information return to the Transformer?**
   **Through a cross-register decoder `CrossDecodeBridge` + zero-initialized gated cross-attention (`alpha = tanh(g)`), *never* by directly overwriting `H_in` and *never* by adding a single unmixed soft token per register.** Cross-attention lets the Transformer selectively read whichever aspect of `[v_T; c_T]` it needs per head, while `alpha=0` guarantees zero degradation at step 0.
7. **How should long-term memory be represented?**
   **Outside the fixed register bank, as a sparse/indexed key-value graph** (BitWalk's `KVNodeGraph`: `3.38 MB`, `99.2%` at 16K tokens vs `26.6%` for 32-float sliders). The discrete registers store **pointers/handles and current execution state**; the KV/node graph stores **facts and rules**.
8. **Would a hybrid discrete/continuous state be more effective?**
   **Yes—decisively.** Continuous $c_k$ gives the $O(D)$ parallel-frontier superposition proved by Zhu et al. (2025) and handles smooth magnitudes (`57` vs `56`). Discrete $b_k$ provides error-resetting snapping, exact symbolic identity, and auditable state hashes. Separately structured streams (Discrete NAR) get the best of both worlds.
9. **Can a single learned transition function generalize across multiple domains?**
   **Plausibly for shared algorithmic primitives** (variable binding, graph traversal, iterative refinement, comparison/carry), **unlikely** across radically different semantics without multi-task training and task-neutral bit allocation. Multi-task Discrete NAR succeeded because all tasks shared a common graph/state substrate with explicit supervision; free-form multi-domain transfer remains unproven.
10. **What would make this genuinely different from existing recurrent Transformers?**
    Only **three combined properties** distinguish it meaningfully (see Section 11): (a) **error-resetting exact-RoPE `int64` registers explicitly separated from a continuous superposition stream**, (b) **compact cross-attending workspace decoupled from full-width token layers** (achieving $0.40\text{ ms/step}$ inner loops via CUDA Graphs), and (c) **causal verifiability**—discrete codes can be logged, deduplicated, hashed, searched/branched, and causally swapped independently of the prompt prefix. Without (a) and (c) showing measurable empirical advantages over continuous recurrent depth, it collapses into a small Huginn/MoD variant.

---

## 8. Model-Specific Design: `Qwen2.5-Coder-0.5B-Instruct` on RTX 5070 12GB

All backbone figures below are computed directly from the cached model's `config.json`:

- **Architecture:** `d_llm = 896`, `L = 24`, `intermediate = 4864` (SwiGLU), `H_q = 14`, `H_kv = 2` (GQA 7:1), `d_head = 64`, `V = 151,936` (tied embeddings), `rope_theta = 1e6`, `max_pos = 32,768`.
- **Exact weights:** `494.03M` total (`136.13M` tied embedding + `24 × 14.91M` layer weights) = **`988.1 MB` in BF16**.
- **Exact KV cache (BF16, all 24 layers):** `12,288 bytes/token` → **`50.3 MB` @ 4K**, **`201.3 MB` @ 16K**, **`402.7 MB` @ 32K**.
- **Dense forward FLOPs/token (non-attn):** **`0.716 GFLOPs/tok`** (`29.8 MFLOPs/tok/layer`).
- **LoRA `r=16` params:** `1.08M` (`q_proj, v_proj` only) vs **`8.80M`** (`q,k,v,o,gate,up,down` — recommended to avoid underfitting the reader/writer!).

### 8.1 Placement Options: 1 Block vs. 2 Blocks

| Configuration | Insertion Layer(s) | Workspace Transition Weights | Total BitWalk Params (BF16) | Recommended Role |
|---|---|---|---|---|
| **1 Block (Prototype 1)** | After layer `12` | 1× `2`-layer block (`2.10M`) | **`4.77M`** (`9.5 MB`) | First clean experiment; minimal surface area |
| **2 Blocks, Shared** | After layers `8` and `16` | Shared `2.10M` + 2× thin `E_i, D_i` | **`~7.4M`** (`14.8 MB`) | Tests multi-stage parse → refine → verify with shared operator |
| **2 Blocks, Independent** | After layers `8` and `16` | 2× `2.10M` | **`~9.5M`** (`19.0 MB`) | Ablation to check if early/late interference hurts sharing |

### 8.2 Compute Overhead Across Recurrent Depths ($d_w=256$, 2-layer transition, $S=512$ cached tokens)

| Depth $T$ | `R=4` Decode FLOPs/tok | % of 0.5B Backbone | `R=8` Decode FLOPs/tok | % of 0.5B Backbone | Est. CUDA-Graph Latency/tok (extra)* |
|---:|---:|---:|---:|---:|---:|
| **$T=1$** | `39.3 MFLOPs` | **5.5%** | `60.2 MFLOPs` | **8.4%** | `~0.5–0.8 ms` |
| **$T=2$** | `60.2 MFLOPs` | **8.4%** | `102.2 MFLOPs` | **14.3%** | `~0.9–1.2 ms` |
| **$T=4$** | `102.2 MFLOPs` | **14.3%** | `186.1 MFLOPs` | **26.0%** | `~1.7–2.2 ms` |
| **$T=8$** | `186.1 MFLOPs` | **26.0%** | `353.8 MFLOPs` | **49.4%** | `~3.3–4.0 ms` |

*\*Scaled from BitWalk's measured RTX 5070 `0.40 ms/step` CUDA-graphed core (`kernel_speedup.md`). Note: when invoked only on **clause/newline/reasoning boundaries** instead of every token, amortized latency drops ~5–15×.*

- Prefill projection of `S=512` tokens into workspace memory `M`: `234.9 MFLOPs` total (**0.06%** of the `366.6 GFLOPs` 0.5B prefill!).

### 8.3 VRAM Budget on RTX 5070 12GB

| Component | Inference (`B=1, L=4K`) | Training (`B=16, L=512`, ckpt) | Training (`B=16, L=1024`, ckpt) |
|---|---:|---:|---:|
| Frozen `Qwen2.5-Coder-0.5B` (BF16) | `0.99 GB` | `0.99 GB` | `0.99 GB` |
| BitWalk block (`4.8M`, FP32 master + BF16) | `0.02 GB` | `0.08 GB` | `0.08 GB` |
| LoRA all-linear `r=16` (`8.8M`, AdamW FP32) | `0.02 GB` | `0.14 GB` | `0.14 GB` |
| KV Cache (`4K`) | `0.05 GB` | — | — |
| Activations (with grad ckpt on LLM) | `~0.25 GB` | `~2.2 GB` | `~4.4 GB` |
| CUDA Graph pools (fixed shapes, optional) | `~0.10 GB` | `~0.64 GB` | `~0.64 GB` |
| **Estimated Peak VRAM** | **`~1.4 GB`** | **`~4.1 GB`** | **`~6.3 GB`** |

*Note: PyTorch caches allocator headroom; keep `set_per_process_memory_fraction(0.8)` (`~9.6 GB` cap) so the desktop stays responsive. **Quantization (INT4/INT8) of the base model is NOT needed** at 0.5B scale and adds dequantization noise that confounds discrete-code research; keep the base in BF16 and BitWalk weights in FP32 master (BF16 autocast forward, FP32 inside `RoPEBitWalkCodec` and `fsq.logits`).*

### 8.4 KV-Cache Compatibility & Autoregressive Generation
- **Layer 1–12 KV cache:** Completely unchanged (identical to vanilla `Qwen2.5-Coder-0.5B`).
- **Workspace memory `M` cache:** Store projected `M_t = Proj(H^{(12)}_t) ∈ ℝ^{d_w}` (`512 B/tok` in BF16 — **only `2.1 MB` at 4K**, 24× smaller than the LLM KV cache!). Append 1 row per generated token.
- **Layer 13–24 KV cache:** Standard causal attention over modified residuals $H_{\text{out}}$. **Important:** if `T` varies across decoding steps, layer 13–24 keys/values for past tokens stay cached and fixed (do *not* retroactively re-run past tokens when token $t$ thinks deeper!).
- **Persistent state:** Carry `(b_t, c_t)` as a tiny fixed tensor (`~2 KB/batch item`) updated at each invocation step. **Compatible with static-shape CUDA Graphs** at decode time as long as `T` is bucketed (`{1, 2, 4, 8}`).

---

## 9. Fair Experimental Comparison (A–D) & Evaluation Methodology

To attribute any gain to **discrete BitWalk computation** rather than extra FLOPs, extra parameters, or extra supervision, all four arms **must** be matched on:
- **Exact same backbone:** `Qwen2.5-Coder-0.5B-Instruct` + identical LoRA target modules (`all-linear`, `r=16`, `8.80M` params).
- **Exact same parameter budget** in the inserted block (`~4.8M` params) and **exact same training tokens, data ordering, and wall-clock step budget**.
- **Exact same FLOPs / recurrence budget** $T \in \{1, 2, 4, 8\}$ (and for A, add a **compute-matched pause-token control** or **extra non-recurrent layer control**!).
- **Minimum 3 random seeds** (paired bootstrap 95% confidence intervals)—BitWalk's own README explicitly flags single-seed results as a key limitation.

| Arm | Description | Controls For |
|---|---|---|
| **A. Original Transformer** (+ **A': Pause-token / MLP control**) | Unmodified `Qwen2.5-Coder-0.5B` + LoRA (`all-linear`, `r=16`); A' adds `4.8M`-param non-recurrent MLP/adapter at layer 12 | Baseline fluency & pure extra-parameter effect |
| **B. Continuous Recurrent Workspace** | Identical layer-12 workspace block with $R+R_c = 8$ **continuous** registers (no `Q`, no `int64` snapping), looped $T$ times | Pure recurrent-depth / Huginn-like continuous compute |
| **C. Discrete BitWalk Recurrent Workspace** | Identical block with $R=8$ **discrete `int64`** registers ($Q$ + exact RoPE), looped $T$ times | Pure discrete snapping & error-resetting |
| **D. Hybrid BitWalk/Continuous Workspace** | Identical block with $R=4$ **discrete `int64`** + $R_c=4$ **continuous** registers, separated two-stream transition, looped $T$ times | Combined discrete anchor + continuous superposition |
| **Mandatory Control (for B, C, D)** | **Swapped-state control:** replace $(b_T, c_T)$ with another example's state at inference; **also swap $(b_T)$ alone and $(c_T)$ alone in D!** | Proves the Transformer *actually reads* both streams rather than bypassing via the residual! |

### Required Benchmark Suite

1. **Mathematical & Algorithmic Reasoning (with CoT-free vs CoT-allowed tracks):**
   - Multi-hop arithmetic/equation solving (`meanings.py` with **unseen wording templates** and **fixed `layer_mix` / no shortcut**).
   - Real-world GSM8K (exact match; report **both** latent-only and **Token-Assorted-style mixed latent+text** so we don't repeat the all-or-nothing `11.7%` failure!).
2. **Unseen Operation Compositions (Zero-Shot):**
   - Train on pairwise compositions (`A∘B`, `B∘C`, `C∘D`); test on held-out pairs (`A∘D`, `D∘B`, `A∘C`).
   - Direct test against LoopLM's "depth without composition" failure!
3. **Depth Generalization:**
   - Train at depth $1\text{--}4$ (loop budget $T \le 4$); test at depth $5, 6, 8, 12$ (inference $T \in \{4, 8, 16\}$).
   - Plot **accuracy vs. inference $T$** — true algorithmic computation shows monotonic gains past $T_{\text{train}}$.
4. **Long-Horizon Execution (4K–16K):**
   - Stateful rule-following / variable-tracking streams (extending `kv_graph.md` with **multi-step arithmetic mutations** across 16K tokens, testing registers + `KVNodeGraph` together).
5. **Systems Metrics (measured, not projected):**
   - Decode ms/token (eager vs CUDA-graphed), prefill ms, peak VRAM (MB), wall-clock training minutes, and **per-arm diagnostics**: `mean|logit|`, `erank`, `EN↔EQ` / same-meaning bit flip rate, and **$\alpha$ gate magnitude** over training.

---

## 10. Training Stages

BitWalk's empirical history (`latent_reasoning_must_use`, `semantic_codec`, `coconut_showdown_1_5b`) proves **end-to-end naive joint training fails** (either gate bypass or logit collapse). Use a **4-stage curriculum**:

1. **Stage 0 — Continuous Workspace Warmup (~10–15% of steps):**
   - Train the block **without quantization** ($Q = \text{id}$), $\alpha$ ramping smoothly from `0` (zero-init) under standard NTP + task loss.
   - Goal: stabilize `E`, `M`, `f_theta`, and `CrossDecodeBridge` in the Transformer's representation manifold before introducing non-differentiable STE jumps.
2. **Stage 1 — Quantization & Representation Grounding (~25% of steps):**
   - Turn on hard STE quantization ($Q$, `tau=None`, exact RoPE).
   - Add **three anti-collapse losses**:
     - Scale-invariant **InfoNCE + cosine alignment** on normalized logits across equivalent views (never soft `sigmoid` BCE toward a moving unconfident target!).
     - Full-width `R×64` **soft decorrelation loss** on `tanh(z/2)` (weight `~0.1`) to maximize `erank`.
     - **Lightweight step/prediction auxiliary head** (training-only, discarded at eval—like Rosetta/MuZero prediction head) grounding discrete state transitions in future outcomes/intermediate steps rather than surface reconstruction.
   - Monitor gate check: **`mean|logit| ∈ [1.5, 4.0]`** and **`erank > 0.4 × 64R`**.
3. **Stage 2 — Anti-Bypass & Mixed-Modality Interleaving (~40% of steps):**
   - Apply **randomized residual/shortcut dropout** (e.g., 25–30% of steps mask direct prompt/question tokens from layers 13–24, forcing the Transformer to route through the workspace—directly adapting BitWalk's successful `--must_use` staging!).
   - Use **Token-Assorted-style random mixing** on natural-language math (randomly keep 0–100% of text CoT tokens) so the model learns *cooperative* latent+text reasoning instead of destroying text fluency.
4. **Stage 3 — Variable Depth & Extrapolation (~20% of steps):**
   - Sample inner depth $T \sim \{1, 2, 4, 8\}$ uniformly per batch; add entropy-regularized halting loss (Ouro) only once fixed-$T$ curves show monotonic gain with $T$.
   - Evaluate with **frozen halting** first, then adaptive halting.

---

## 11. Research Novelty Assessment (Honest Audit)

**What is *NOT* novel (do not claim novelty for these):**
- Interleaving heterogeneous blocks inside a Transformer → **Jamba (2024)**.
- Recurrent depth with weight sharing & input re-injection → **Universal Transformer (2018), Huginn (2025), Ouro (2025)**.
- Compact workspace bottleneck with cross-attention → **Global Workspace (Goyal 2022)**.
- Binary lookup-free quantization with STE → **LFQ / MAGVIT-v2 (2024), FSQ (2024)**.
- Separating discrete and continuous streams for algorithmic generalization → **Discrete NAR (ICML 2025)**.
- Mixing discrete latent tokens with text CoT → **Token Assorted (ICML 2025)**.

**What *IS* genuinely distinct and potentially publishable *if and only if it beats Arm B (continuous)*:**
1. **Exact-RoPE factorized `int64` registers ($2^{64R}$ implicit states) as an inner-loop, error-resetting state substrate inside a retrofitted pretrained LLM**, keeping overhead to `5–26%` FLOPs via CUDA-graphed compact workspace execution (`0.40 ms/step`) instead of full-width looping.
2. **Causal dual-stream decomposability:** Independent causal swap interventions (`swap b_T only` vs `swap c_T only`) empirically demonstrating division of labor—discrete registers carrying *exact algorithmic/identity state* while continuous workspace carries *superposition/magnitude*—yielding better **depth extrapolation + unseen-composition accuracy** than pure continuous recurrence (Arm B) **without** sacrificing natural-language reasoning (via mixed latent+text training).
3. **Auditable, deduplicable, searchable discrete internal state** at minimal overhead—enabling branching/tree search, state caching, or formal state-transition checks directly over internal Transformer states.

**What skeptical reviewers will immediately attack:**
- *"Why didn't it beat continuous free vectors on `sums` (`98.0%` vs `99.6%`) and `chain` (`99.2%` vs `99.6%`)?"* → Only a task where **exact error-resetting or compositional snapping beats continuous Arm B with 3+ seeds** answers this!
- *"Is it just a fancy pause token / LoRA capacity boost?"* → Answered **only** by FLOP- and parameter-matched Arm A'/B controls + swapped-state drops.
- *"Does it generalize beyond synthetic puzzles to real math/code?"* → Must be shown on GSM8K / code tasks using **mixed latent+text** (not just ProsQA/equations).

---

## 12. Main Failure Risks & Quantitative Kill Criteria

Being intellectually honest means pre-committing to **exact evidence that justifies abandoning interleaved discrete BitWalk blocks**:

### Primary Failure Risks
1. **STE / Optimization Fragility:** As already seen in our 4k `base` run (`loss=1.376, 0.4%`) vs 10k run (`loss=0.446, 91.4%`), coupled STE + cosine decay + LoRA init can trap training in a low-rank saddle (`erank ≈ 10–13`).
2. **Modality Bypass ($\alpha \to 0$):** On pretrained LLMs, layers 13–24 already predict tokens well from layer 12 directly; without forced-use masking, the block can become dead weight.
3. **Bit-Flip Cliffs on Real Numbers:** Equal Hamming-to-Euclidean sensitivity makes arbitrary learned binary codes fragile on numeric magnitudes (`57`→`56` corrupts whole expressions).
4. **Depth Without Composition:** Following LoopLM diagnostics, extra loops $T=4\to 8$ may memorize deeper heuristics anchored to prompt prefixes without genuinely composing unseen operators.
5. **Text Fluency Tax:** Replacing textual scratchpads with latent states hurts real-world math (`11.7%` vs `63.3%` on GSM8K).

### Explicit Kill Criteria (When to Abandon Interleaved Discrete Blocks)
Abandon **discrete** interleaved BitWalk blocks (and pivot to continuous recurrent depth **or** BitWalk purely as an *external* indexed memory / search engine / verifier) if **any** of the following hold after **3 seeds** of fair, tuned comparison:

1. **No win over Continuous (Arm B):** On **both** unseen operation compositions **and** depth extrapolation ($T > T_{\text{train}}$), **Arm D (Hybrid)** and **Arm C (Discrete)** fail to beat **Arm B (Continuous)** by **> 3 percentage points** (95% paired CI includes 0) at matched FLOPs/params.
2. **Causal bypass persists:** Even after Stage 2 anti-bypass training, swapping $b_T$ alone in **Arm D** degrades accuracy by **< 5%** relative to swapping $c_T$ alone (proving the discrete stream is ornamental noise and the continuous stream does all the work).
3. **Unrecoverable optimization brittleness:** > 1 in 3 random seeds fails to break out of the low-rank saddle (`erank < 25%` of bits or `maths < 20%` on seen-template depth $\le 4$) despite scale-invariant alignment + Stage 0 continuous warmup.
4. **Real-task Pareto loss:** On mixed latent+text GSM8K (or code reasoning), **Arm D** fails to beat **both** **Arm A (standard Transformer)** and **Arm B (continuous)** at matched inference latency (wall-clock ms/problem, not just token count).

*(Important fallback value: even if interleaved discrete blocks are killed by criteria 1–4, BitWalk's **proven wins** remain intact—specifically the **exact RoPE codec**, the **3.38 MB `KVNodeGraph`** long-context memory, and **CUDA-graphed external symbolic/search cores**.)*

---

## 13. Recommended First Prototype

Do **not** start with two blocks, adaptive halting, `KVNodeGraph` integration, or 1.5B scaling. Build the **smallest falsifiable experiment** that directly tests the core hypothesis against **Arm B (Continuous)**:

### Prototype 1 Spec: `BitWalkWorkspaceLayer` (Single Block @ Layer 12 of `Qwen2.5-Coder-0.5B-Instruct`)
- **Insertion:** Single block between layer 11 and layer 12 (mid-stack, reading `H^{(12)}`, *no* raw-token shortcut).
- **State:**
  - Arm B (control): `R_c = 8` continuous slots (`d_w = 256`).
  - Arm D (hybrid test): `R = 4` discrete `int64` registers (`LearnedBitWalkFSQ`, exact RoPE `d_code=256`, hard STE `tau=None`) + `R_c = 4` continuous slots (`d_w = 256`), separated two-stream 2-layer transition (`2.10M` params, shared across $T$).
- **Recurrence:** Fixed **`T = 4`** during training (no learned halting yet!), evaluated at **`T ∈ {1, 2, 4, 8}`** zero-shot.
- **Readout:** `CrossDecodeBridge` + zero-initialized gated cross-attention (`alpha = tanh(g)`, `g_init = 0`).
- **Backbone:** Frozen `Qwen2.5-Coder-0.5B-Instruct` in BF16 + **`all-linear` LoRA `r=16`** (`8.80M` params).
- **Memory & Speed:** `~4.1 GB` peak VRAM (`B=16, L=512`), `~14.3%` FLOPs overhead at `T=4` (easily runs on RTX 5070 12GB).
- **Training:** Stage 0 continuous warmup (500 steps) → Stage 1 hard STE + scale-invariant alignment + soft `tanh` decorrelation (`0.1`) + auxiliary step head (1,500 steps) → Stage 2 randomized anti-bypass masking (2,000–4,000 steps), **3 seeds**.
- **First Go/No-Go Gate (before scaling to 2 blocks, adaptive halting, or 1.5B):**
  1. `mean|logit| ∈ [1.5, 4.0]` and `erank > 100 / 256`.
  2. Swapping `b_T` alone drops accuracy by **≥ 15%** (proving causal discrete use).
  3. **Arm D beats Arm B** on unseen operation compositions **and** depth extrapolation ($T=8$) with 95% CI > 0.
  4. Only **after** gates 1–3 pass: add (a) 2nd shared-weight block at layers 8 & 16, (b) Ouro-style entropy-regularized adaptive halting, (c) `KVNodeGraph` external memory for 16K streams, and (d) scale to `1.5B` + mixed GSM8K/code evaluation.

---

## Primary References

- Lieber et al. (2024). *Jamba: A Hybrid Transformer-Mamba Language Model*. `arXiv:2403.19887`; *Jamba-1.5*, `arXiv:2408.12570`.
- Gu & Dao (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. `arXiv:2312.00752`.
- Dao & Gu (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)*. `arXiv:2405.21060`.
- Dehghani et al. (2018 / ICLR 2019). *Universal Transformers*. `arXiv:1807.03819`.
- Giannou et al. (ICML 2023). *Looped Transformers as Programmable Computers*. `arXiv:2301.13196`.
- Fan et al. (ICLR 2025). *Looped Transformers for Length Generalization*. `arXiv:2409.15647`.
- Geiping et al. (NeurIPS 2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn)*. `arXiv:2502.05171`.
- Zhu et al. (2025). *Scaling Latent Reasoning via Looped Language Models (Ouro)*. `arXiv:2510.25741`.
- Hao et al. (2024). *Training Large Language Models to Reason in a Continuous Latent Space (Coconut)*. `arXiv:2412.06769`.
- Zhu et al. (NeurIPS 2025). *Reasoning by Superposition: A Theoretical Perspective on Chain of Continuous Thought*. `arXiv:2505.12514`.
- Rodionov & Prokhorenkova (ICML 2025). *Discrete Neural Algorithmic Reasoning*. `arXiv:2402.11628`.
- Su et al. (ICML 2025). *Token Assorted: Mixing Latent and Text Tokens for Improved Language Model Reasoning*. `arXiv:2502.03275`.
- Goyal et al. (ICLR 2024). *Think before you speak: Training Language Models With Pause Tokens*. `arXiv:2310.02226`.
- Raposo et al. (2024). *Mixture-of-Depths: Dynamically allocating compute in transformer-based language models*. `arXiv:2404.02258`.
- Goyal et al. (ICLR 2022). *Coordination Among Neural Modules Through a Shared Global Workspace*. `arXiv:2103.01197`.
- Mentzer et al. (ICLR 2024). *Finite Scalar Quantization: VQ-VAE Made Simple*. `arXiv:2309.15505`.
- Yu et al. (ICLR 2024). *Language Model Beats Diffusion — Tokenizer is Key to Visual Generation (LFQ / MAGVIT-v2)*. `arXiv:2310.05737`.
- Yin et al. (ICLR 2019). *Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets*. `arXiv:1903.05662`.
- Bai et al. (NeurIPS 2019). *Deep Equilibrium Models*; Fung et al. (AAAI 2022). *JFB: Jacobian-Free Backpropagation for Implicit Networks*.
- Gelada et al. (ICML 2019). *DeepMDP*; Zhang et al. (ICLR 2021). *Deep Bisimulation for Control (DBC)*.
- Littman, Sutton & Singh (NeurIPS 2001/2002). *Predictive Representations of State (PSRs)*.
- Schrittwieser et al. (Nature 2020). *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero)*. `arXiv:1911.08265`.
