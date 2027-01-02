# BitWalk

## TL;DR

**A small network can think for 64 steps in 64-bit integers, without calling the language model and without writing a word.**

![1.5B deduction and school maths, 64-step thinking core and speed, each next to its strongest rival](results/figures/hero.png)

- **Longer than trained.** The thinking core trains on sums of 2 to 8 steps and still gets 98.0% right at 64. With another problem's
  thoughts it gets 13.7%, so the thoughts do the work.
- **Further than Coconut.** In a 1.5B model, learned `int64` thoughts solve 77.0% of deductions longer than any in training; Coconut's free vectors 50.0%.
- **Fast.** One thinking step takes 0.40 ms on an RTX 5070, 5.5 times faster than plain PyTorch.
- **Not on real maths.** On GSM8K school maths the same 1.5B model gets 11.7% with learned `int64` thoughts, 14.1% with Coconut, 30.5%
  answering directly and 63.3% with written steps. Hidden thoughts of either kind made it worse.
- **What it does not show.** Written steps still get 100% on that deduction, and free vectors in the same core get 99.6% on the
  sums. These are made-up tasks with one seed each.

**Reproduce the 64-step sums in about 12 minutes** on one NVIDIA GPU with 12 GB, plus the download of a 0.5B model
(about 1 GB). Our own run of this command gave 97.7% at 64 steps:

```bash
git clone https://github.com/everett6/BitWalk && cd BitWalk && pip install -r requirements.txt && python scripts/bench_thinking_core.py --tasks sums --arms bitwalk_core_1path --allow_download --out results/quickstart
```

## What this is

BitWalk is a research project about one question: **can a language model think or plan in single 64-bit integers instead of written
text?** A plan of up to 32 steps is packed into one `int64`, turned into one vector without any loss, and given to the model as one
*soft token* (a vector that takes the place of a word). The repository holds the PyTorch code, 28 benchmark scripts with controls,
formal Lean 4 proofs, analytical scaling-law derivations, and every result — including the ones that failed. Everything measured so far ran on one desktop GPU, an RTX 5070 with 12 GB.

### Three generations in one repository

| Generation | Core idea | Key modules | Status |
|---|---|---|---|
| **1. External packed plans** | Search or a planner fills an `int64`; an exact orthogonal RoPE codec turns it into one soft token for the LLM | `codec.py`, `bridge.py`, `rl.py` | Verified exact (`100%` recovery); search helps puzzles, soft token matches text |
| **2. Separate discrete thinking** | The model snaps hidden states to `int64` registers and steps alone (up to 64 ticks at `0.40 ms/step`) | `fsq_language.py`, `thinking_core.py`, `semantic_codec.py` | Works on synthetic chains/sums/deduction; whole-sentence English codec failed (`16.8%` unseen wording, gate closed) |
| **3. Unified Recurrent Transformer (Design D)** | Loop Qwen's middle 4 layers (`10..13`) $K$ times alongside a **prefix-causal** hybrid workspace (`4 × int64` + `4 × 256` continuous) with 8 fused Triton kernels | `unified_cell.py`, `unified_kernels.py`, `scripts/bench_unified_cell.py` | Implemented, unit-tested (`145/145`), formally analyzed + Lean 4 core; 5-arm training runs ready for GPU / Cloud TPU |

![A planner or the model itself fills an int64; codec and bridge turn it into one soft token](results/figures/architecture.png)

**Contents:** [Main results](#main-results) · [How it works](#how-it-works) · [Mathematical foundations](#mathematical-foundations--lean-4-proofs) · [Scaling & Google TRC](#scaling-laws--google-tpu-research-cloud-trc) · [Setup](#setup) · [Examples](#examples) · [Project layout](#project-layout) · [All results](#all-results) · [Reproduce](#reproduce) · [Limits](#limits) · [License](#license)

## Main results

"Control" is the simplest thing that could explain the result without BitWalk.

| Question | BitWalk | Compared with | Verdict |
|---|---|---|---|
| Does a 32-step plan survive as one vector? | 100% of plans recovered | 0% with the original frequencies | **Yes**, with a proof |
| Can a model follow a plan it only gets as one soft token? | 100% | 0% without the plan; 100% as text | **Yes**, but text is as good |
| Does search plus a soft token solve grid puzzles? | 97.3% | 35.5% written reasoning; 97.1% search without the LLM | **Yes**, thanks to the search |
| Can hidden `int64` thoughts follow a chain? (0.5B model) | 100% at 1-16 steps | 6% with another question's thoughts | **Yes**, after staged training |
| Do they go further than training? (1.5B model, deduction) | 77.0% at 5-6 steps, trained on 2-4 | Coconut 50.0%; written steps 100% | **Better than Coconut**, one seed |
| Do hidden thoughts solve school maths? (1.5B model, GSM8K) | 11.7% | 63.3% written steps; 30.5% direct answer; 14.1% Coconut | **No** |
| Can small extra layers think alone for 64 steps? | chain 99.2%, sums 98.0% | 2.3% and 13.7% with another problem's thoughts; 99.6% with free vectors | **Yes**, but free vectors are as good |
| Can two agents talk in `int64` packets? | 100% | 1.2% with another pair's packets | **Yes**, after being taught |
| Can a coding agent keep a small memory? | 96.9% with 2.3 MB | 100% with 66 MB | **Yes**, on small made-up repositories |
| Does a lookup table recall new facts? | 89.1% | 3.9% LoRA | **Yes**, facts only |
| Does recording the core on the GPU make it faster? | 0.40 ms per step | 2.22 ms in plain PyTorch | **Yes**, 5.5 times |
| Does tree search over hidden thoughts help? | 82.4% | 82.4% with one path | **No** |
| Does a plan help maths? | 6.8% | 8.6% normal model | **No** |
| Does a plan help writing or GPU kernels? | level with plain fine-tuning | | **Not shown** |
| Do hidden thoughts solve long mazes? | 0.0% | 50.8% written reasoning | **No** |
| Can 4 `int64` codes carry a whole English maths sentence? | 91.4% new equations; 16.8% unseen wordings | 99.4% / 11.6% free vectors; 100% / 57.8% text | **No** on unseen wording (gate closed) |
| Do fused Triton kernels speed up the Unified Recurrent cell? | 1.73x to 13.15x per op (-26 to -209 MB) | PyTorch eager BF16/FP32 on RTX 5070 | **Yes**; 5-arm model training ready to run |

**In short:** the packing is exact, models can read it, and hidden `int64` thoughts do work on simple made-up tasks when training
forces the model to use them. Written steps are still as good as hidden thoughts or better in every test, and nothing here shows better
reasoning in general.

## How it works

### 1. Pack: 32 choices in one integer

Each step is one of four symbols, so it needs two bits, and 32 steps fill one `int64`. What the symbols mean depends on the task:
up, down, left, right in a maze, or kinds of code blocks in a program.

```text
step      0   1   2   3  ...  31
symbol    2   0   3   1  ...   1
bits     10  00  11  01  ...  01   ->  one int64
```

### 2. Encode: one vector without loss

Every symbol has a basis vector. Step `t` rotates it by its own angles, and all 32 rotated vectors are added up:

```text
v = 1/sqrt(T) * sum over t of  Rotate_t( basis[symbol_t] )
```

This is the idea behind rotary position codes (RoPE). With the usual RoPE frequencies, neighbouring steps look nearly the same and the
sum cannot be taken apart again. The default `mode="exact"` spaces the frequencies evenly, so the steps do not disturb each other at
all. Decoding is then exact if `4T <= D`, or `4T <= 2D` when `T` divides `D`. For 32 steps, 128 numbers are enough.

### 3. Bridge: a vector the model can read

`BitWalkSoftTokenBridge` is a small network that turns the vector into something shaped like one of the model's word embeddings. It
goes in front of the prompt or the answer as one soft token. The model is trained with LoRA (small added weights) to act on it.

### 4. Where the integer comes from

| Source | How | Code |
|---|---|---|
| Search with a rule checker | Many packed plans at once are changed by bit operations on the GPU and scored by the rules | `rl.py`, `grid.py`, `boxoban.py`, `ppnl.py` |
| The model itself | Its hidden state is snapped to 64 bits, and the vector becomes its next input: a *hidden thought* | `latent_tree.py`, `fsq_language.py` |
| A thinking core | Small layers read the prompt once and then step from `int64` to `int64` without the model | `thinking_core.py` |

### 5. Thoughts in the model's own language

With `LearnedBitWalkFSQ` nobody decides what a bit means. The hidden state gives 64 numbers, and each becomes a bit by its sign. A
hard sign has no gradient, so training uses the gradient of a smooth curve instead (a *straight-through estimator*). A small head that
exists only in training must read the written step back out of the bits, which gives the bits a reason to mean something.

### 6. The thinking core

```text
prompt -> frozen LLM (once) -> registers -> step -> step -> ... -> registers -> soft tokens -> LLM writes the answer
                                               int64    int64
```

`BitWalkThinkingCore` has four small layers, about 8 million numbers. Two *registers* (two `int64`) hold the current thought, and
every step looks facts up in the prompt. All steps share the same weights, and the core never learns which step it is on. The snap to
`int64` after each step also removes small errors before the next one.

### 7. Unified Recurrent Transformer (Design D: `10 + 4K + 10`)

Earlier generations kept BitWalk *outside* the Transformer or fed it a whole-sentence code (which broke on unseen wordings). **Design D** (`bitwalk/unified_cell.py`) integrates BitWalk directly into a pretrained `Qwen2.5-Coder-0.5B-Instruct` backbone as a weight-tied recurrent middle cell:

```text
                INPUT TOKENS (x_1 ... x_L)
                           |
                           v
               QWEN PRELUDE (Layers 0..9)
                           |
                           v
          +----------------------------------+
     +--->|     QWEN MIDDLE (Layers 10..13)  |<--+
     |    |                ^                 |   |
     |    |                v                 |   |  Repeat K times
     |    |   UnifiedBitWalkCell (shared)    |   |  (K=1 -> 24L exact identity)
     |    |   - 4 x int64 discrete registers |   |  (K=2 -> 28 effective layers)
     |    |   - 4 x 256 continuous scratch   |   |  (K=7 -> 48 effective layers)
     |    |   - Prefix-causal memory M_<=i   |   |
     +----+----------------------------------+---+
                           |
                           v
                QWEN CODA (Layers 14..23)
                           |
                           v
                     LOGITS / OUTPUT
```

- **Zero-disruption retrofit.** Write-back gate `tanh(g_out)` starts at `0.0`, so at `K = 1` Design D matches the exact pretrained 24-layer Qwen forward pass. At `K = 2`, it runs `10 + 4(2) + 10 = 28` effective layer applications using the same unique weights.
- **Prefix-causal scoping (no future-token leakage).** A single global workspace broadcast to all tokens leaks future tokens during parallel training. `UnifiedBitWalkCell` scopes each position's (or chunk's) workspace `(C_i^(k), B_i^(k))` strictly to prefix `x_<=i`. Chunked Topology-6 pooling (`chunk_size=16`) cuts quadratic workspace attention **16x** (from `57.1%` down to `3.6%` of 4 Qwen layers), and `DesignDCache` matches uncached BF16 autoregressive decode to `0.0` at `L=1024`.
- **Two separated streams.** Discrete `int64` registers latch exact codes across loops (quantized in FP32 with sigmoid-STE or the SO(N) Householder rotation trick, `rotation_ste_bitpack`), while continuous slots carry smooth intermediate state and gradients.

### 8. Keeping the tests honest

- **Swapped thoughts:** the model gets another problem's thoughts. If the score stays the same, it was ignoring them. This caught two
  early versions that looked good and were not.
- **Same search without the LLM,** and **the same plan as text,** to see which part deserves the credit.
- **Five matched URT arms (`scripts/bench_unified_cell.py`):** `A` (base LoRA), `A'` (non-recurrent MLP matched within `-0.02%` params), `B` (looped middle layers, zero extra params, no cell), `C` (twin continuous workspace matched within `-0.31%` params), and `D` (hybrid discrete+continuous BitWalk cell), plus `--disable_disc` to verify the discrete stream is actually used.
- **Unseen problems,** often longer than any in training.
- Failed runs, redesigns and their reasons are written down next to the results.

## Mathematical foundations & Lean 4 proofs

We audit every theoretical claim strictly and separate **what is proven about real numbers, integers, and abstract machines** from **what requires empirical training**:

- Full proofs & definitions: [`docs/BITWALK_MATHEMATICAL_FOUNDATIONS.md`](docs/BITWALK_MATHEMATICAL_FOUNDATIONS.md)
- Audit log (including errors caught & fixed in earlier drafts): [`docs/BITWALK_PROOF_AUDIT.md`](docs/BITWALK_PROOF_AUDIT.md)
- Machine-checked core (zero `sorry`, standard Lean 4 axioms only): [`formal/BitWalkFoundations.lean`](formal/BitWalkFoundations.lean)
- Architecture & exact-composition writeups: [`docs/BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md`](docs/BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md) · [`docs/BITWALK_EXACT_COMPOSITION_THEOREM.md`](docs/BITWALK_EXACT_COMPOSITION_THEOREM.md)
- Analytical scaling laws & hardware complexity proofs: [`docs/BITWALK_SCALING_LAWS.md`](docs/BITWALK_SCALING_LAWS.md)

| Claim | Status | Key result |
|---|---|---|
| Packing bijection & bit-63 signed shift | **PROVEN** (Lean: `pack_eq_sum`, `unpack_eq_digit`, `signed_shift_then_mask`) | `4^32 <-> 2^64` is exact, including arithmetic right-shift + mask `3` on bit 63 |
| Exact RoPE codec & sharp noise radius | **PROVEN** (Lean: `gram_zero`, `score`, `decode_noise`, `encode_injective`); FP32 table **FINITE-CASE VERIFIED** | Unit-norm embeddings; exact recovery for `‖η‖₂ < r* = 1/√(2T) = 0.125` at `d=256, T=32` (`0.1249` across all `2^64` words in IEEE FP32) |
| Neural cell logit margin & exact composition | **PROVEN** (Lean: `sign_margin`, `exact_composition`, `bridge`) | Inside `UnifiedBitWalkCell`, registers travel as `int64` (`decode` is not called in the loop), so bit stability depends on logit margin `μ(z) = min_j |z_j|`; under context-uniform transitions `(B1)–(B3)`, finite-length composition has zero discrete drift |
| Expressive sufficiency on `Z_97` | **FINITE-CASE VERIFIED** (Prop. 3) | Unmodified `UnifiedBitWalkCell` (hand-written weights) executes all `97 × 4 = 388` `(state, op)` transitions with margin `> 11.9` — proves existence, *not* gradient learnability |
| Continuous vs discrete noise stability | **PROVEN** (Lean: `error_upper`, `no_growth`, `merge`, `must_expand`) | Any non-expanding recurrence (`‖f(x)−f(y)‖ ≤ ‖x−y‖`) with per-step noise `ε` can merge states `D` apart in `D/(2ε)` steps; holding reversible states forever requires Lipschitz expansion `L ≥ 1 + 2ε/D` (sharp, also reachable by saturating continuous maps) |
| Complexity & learnability limits | **CONDITIONAL / EMPIRICAL** (Props. 7–8) | Constant-depth Transformers (and BitWalk at fixed `K`) lie in `TC⁰` while `S₅` word composition is `NC¹`-complete (`K` must grow with input length if `TC⁰ ≠ NC¹`); at equal bits/precision any digital machine simulates any other; whether training finds margin-preserving transitions beating `Arm C` is **empirical** |

## Scaling laws & Google TPU Research Cloud (TRC)

Full derivations and exact code-verified tables live in [`docs/BITWALK_SCALING_LAWS.md`](docs/BITWALK_SCALING_LAWS.md).

**Central research question:** *Can weight-tied recurrent depth interleaved with discrete `int64` registers convert extra compute (`K` loops) into effective compositional capacity faster than parameter- and FLOP-matched continuous-only recurrence (`Arm C`) or loop-only recurrence (`Arm B`)?*

### Proven analytical scaling laws (Theorems S1–S6)

- **Parameter ratio shrinks with scale (Theorem S1):** For fixed `d_w=256`, `UnifiedBitWalkCell`'s parameter share relative to 4 middle Qwen layers drops as `Θ(d⁻¹)`: **9.1%** (`0.5B`) → **4.9%** (`1.5B`) → **4.3%** (`3B`) → **3.5%** (`7B`). At proportional `d_w ≈ 0.286d`, the share stays scale-invariant (`~9%`). Unique weights in HBM are `O(1)` in recurrent depth `K`, while `N_eff(K)` on `0.5B` scales from **363.3M** (`K=1`) to **428.4M** (`K=2`), **753.8M** (`K=7`), and **2.12B** (`K=28`).
- **Chunk amortization cuts quadratic overhead 16×–64× (Theorem S2):** At `chunk_size=16`, quadratic workspace attention falls from **4,096 FLOPs/tok²** (`57.1%` of 4 Qwen layers) to **256 FLOPs/tok²** (**3.6%**); at `chunk_size=64` to **0.9%**. Hoisting `kv_out` onto chunk vectors with chunk-grouped `W→T` SDPA saves another `6.88M FLOPs/tok` (`13.38M → 6.50M` at `L=128`), cutting peak `UnifiedBitWalkCell` fwd+bwd VRAM **83.9%** (`2,723.1 → 439.7 MB`) and running **2.80×–3.62×** faster at `L=1024` on RTX 5070.
- **Bounded memory & O(1) CE logits (Theorem S3):** BF16 inference cache adds `2,560 B/tok` per `K` (`+25.0%` vs 24L at `K=2`). Per-loop activation checkpointing keeps saved activations to `Θ(KL(d + m_c d_w/c))`, and chunked online-softmax CE caps FP32 logit HBM at **`77.8 MB`** (`chunk_n=128`, `V=151,936`) — saving **9.96 GB → 77.8 MB (128×)** at `B=16, L=1024`.
- **Discrete capacity elbow & exponential register scaling (Theorem S4):** `m_b` `int64` registers represent `2^(64 m_b)` states at linear cost `O(m_b d_code)`. Single-pass machines with `R' < R` bits face a loss floor `≥ (R − R') ln 2` nats on uniform `R`-bit targets.
- **Deep-`K` stability & rotation-trick gradients (Theorem S5):** RMSNorm's Jacobian is globally bounded by `‖γ‖∞ / √ε` (never diverging). Sigmoid-STE attenuates by up to `4⁻ᴷ` when logits saturate, so `rotation_ste_bitpack` preserves unit-norm gradient transport at deep `K`.

### Why Cloud TPUs fit BitWalk URT (Theorem S6)

1. **Static-shape `jax.lax.scan` loop:** Shared weights and identical tensor shapes across all `K` steps produce `O(1)` XLA HLO program size — zero recompilation when scaling `K` from `1` to `28`.
2. **MXU-friendly dense BF16 matmuls:** Exact RoPE backward (`g @ atoms.T`, `d_code=256`), workspace width (`d_w=256`), and Topology-6 block-causal attention (`chunk_size=16`) align cleanly to `128×128` TPU systolic arrays with zero host-device sync.
3. **High arithmetic intensity under SPMD/FSDP:** Weight shards transfer once per step (`N_unique = O(1)` in `K`) while compute scales linearly in `K`, turning recurrent depth from memory-bound to compute-bound.

### Generalized scaling-law hypothesis (empirical — pending GPU / TRC runs)

$$L(N_{\text{unique}}, K, D) \;\approx\; E \;+\; \frac{A}{(N_{\text{unique}} \cdot K^{\gamma})^{\alpha_N}} \;+\; \frac{B}{D^{\alpha_D}} \;+\; \Delta_{\text{disc}}(R, m_b, \mu) \;+\; \Delta_{\text{opt}}(K)$$

*(Neither `α_N`, `α_D`, nor the recurrence-exchange exponent `γ ∈ [0, 1]` has been fit yet.)*

### 4-Phase Google TRC Experiment Roadmap

A single 12 GB desktop RTX 5070 restricted all 27 prior benchmarks mostly to `0.5B` and single seeds. Access to Cloud TPUs enables four controlled phases:

1. **Phase 1 — Controlled 5-Arm Composition Matrix:** Run matched `A, A', B, C, D` (5 seeds, `N=1500` McNemar-paired evaluation) across `mod97` (solvable), `s5` (`NC¹`-complete non-solvable group), and `multireg` (`>64`-bit capacity elbow).
2. **Phase 2 — Recurrence-Exchange Exponent `γ` Across Scales:** Iso-FLOP and iso-parameter sweeps over `K ∈ {1, 2, 4, 7, 14, 28}` on Qwen `0.5B / 1.5B / 3B / 7B` backbones.
3. **Phase 3 — Real Code & Math Transfer:** Multi-seed evaluation on GSM8K, MATH-500, and code-execution tasks where single-vector hidden thoughts previously failed (`11.7%`).
4. **Phase 4 — Open Science Release:** Publish JAX/Pallas + PyTorch checkpoints, scaling curves, Lean 4 proofs, and every raw JSON log (positive and negative), acknowledging Google TPU Research Cloud.

**Pre-registered kill criteria:** Close the discrete-register hypothesis openly if (i) `Arm D` fails to beat matched continuous `Arm C` on paired McNemar tests, (ii) `--disable_disc` drops accuracy by `< 2%` (unused registers), (iii) fitted `γ_D ≤ γ_C`, or (iv) `erank` collapses after Stage-A warmup with SO(N) rotation.

## Setup

```bash
~/miniconda3/bin/python -m venv --system-site-packages .venv
.venv/bin/pip install matplotlib
.venv/bin/pip install --no-deps torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

The torchaudio line matters: base conda has 2.11 next to torch 2.10, which breaks `import transformers` models.
On a clean machine use `pip install -r requirements.txt` instead. Benchmarks that run generated code need Linux and
the `bwrap` program (package `bubblewrap`).

Developed and tested with Python 3.14 and PyTorch 2.10. You also need, for the benchmarks, an NVIDIA GPU with 12 GB. The library and its tests also run on
the CPU. Models are never downloaded by surprise: scripts stop and say so unless you pass `--allow_download`.

Check that it works, then try the two shortest benchmarks:

```bash
.venv/bin/python -m pytest -v
.venv/bin/python scripts/bench_theorem1_snr.py
.venv/bin/python scripts/bench_paper1_ablation.py   # ~8 min; add --allow_download if the model is not cached
```

## Examples

**Pack, encode and decode a plan.** Runs on the CPU in a second.

```python
import torch
from bitwalk import RoPEBitWalkCodec

codec = RoPEBitWalkCodec(d=256, steps=32)
symbols = torch.randint(0, 4, (1000, 32))    # 1,000 plans of 32 steps, each step 0-3
paths = codec.pack_int64(symbols)            # 1,000 int64 numbers
vectors = codec.encode(paths)                # (1000, 256)
assert codec.decode(vectors).equal(paths)    # nothing was lost
```

**Turn a plan into a soft token.** `embedding` is the word table of your model.

```python
from bitwalk import BitWalkSoftTokenBridge

embedding = torch.randn(1000, 896)           # model.get_input_embeddings().weight in real use
soft = BitWalkSoftTokenBridge(256, embedding)(vectors)    # one soft token per plan
```

**Let hidden states choose their own bits.**

```python
from bitwalk import LearnedBitWalkFSQ

language = LearnedBitWalkFSQ(d_hidden=896)
hidden = torch.randn(8, 896, requires_grad=True)
vector, codes, bits, logits = language(hidden)    # codes: one int64 each
vector.sum().backward()                           # gradients reach the hidden states
```

**Think 64 steps without the language model.** Untrained here, so the thoughts mean nothing yet.

```python
from bitwalk import BitWalkThinkingCore

core = BitWalkThinkingCore(embedding)
states, words, mask = torch.randn(2, 20, 896), torch.randn(2, 20, 896), torch.ones(2, 20, dtype=torch.long)
start, memory = core.begin(states, words, mask)               # the LLM's last states and word vectors of the prompt
thoughts = core.think(start, memory, mask, steps=64)          # add use_cuda_graph=True on a GPU
soft_tokens = core.decode(thoughts[-1].v[:, 0])               # what the LLM sees before it answers
```

**Run one prefix-causal Unified Recurrent Transformer cell (Design D).** Runs on the CPU; zero-initialized write-back preserves the input exactly.

```python
from bitwalk import UnifiedBitWalkCell

cell = UnifiedBitWalkCell(d_llm=896, d_w=256, heads=8, m_b=4, m_c=4, d_code=256, chunk_size=16).eval()
h = torch.randn(2, 32, 896)
step = cell(h, h)                                             # C: (2, 2, 4, 256), B_codes: (2, 2, 4) int64
assert torch.allclose(step.H, h)                              # exact identity at zero g_out initialization
```

### Use it from OpenCode

`bitwalk/server.py` serves the coding agent on `http://localhost:8000/v1` (this computer only). It needs the checkpoint that
`scripts/bench_harness_coding.py` saves. Put this in `opencode.json`:

```bash
.venv/bin/python -m bitwalk.server
```

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "bitwalk": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "BitWalk (local)",
      "options": { "baseURL": "http://localhost:8000/v1" },
      "models": { "bitwalk": { "name": "BitWalk harness" } }
    }
  },
  "model": "bitwalk/bitwalk"
}
```

The server replaces the client's system prompt with its own and uses only the `bash` tool. **OpenCode runs the model's commands directly on your
computer**, not in the sandbox of the benchmark, so keep its permission questions on. This 0.5B model is trained on small generated
repositories only.

The server writes its replies with a small C++ engine (`bitwalk/engine.cpp`), which needs `g++` and `ninja` and compiles itself at the
first start (about 12 s). `--python` uses transformers instead. On an RTX 5070 that was 91 to 98% busy with another job:

| Engine | Time per token | Time to the first token |
|---|---:|---:|
| Python | 16.1 ms | 252 ms |
| Python, LoRA merged into the weights | 14.0 ms | 210 ms |
| C++, LoRA merged into the weights | 7.4 ms | 203 ms |

Python and C++ wrote the same reply to 35 of 35 prompts of 105 to 6,358 tokens. `scripts/bench_engine.py` compares the first and the
last row; it has not been run on an idle GPU.

## Project layout

| File in `bitwalk/` | What it does |
|---|---|
| `codec.py` | Packs plans into `int64`, encodes and decodes them exactly, changes them with bit operations |
| `bridge.py` | Turns a plan vector into a soft token, and trains a model to read it |
| `fsq_language.py` | 64 learned bits per thought |
| `thinking_core.py` | Small layers that think from `int64` to `int64`, as one path or a tree |
| `triton_kernels.py` | Three fused GPU kernels: packing, encoding and the Sokoban rules, with a PyTorch fallback |
| `unified_cell.py` | Design D (`10 + 4K + 10`) Unified Recurrent Transformer cell, prefix-causal workspace, `DesignDCache`, and Stage B/D losses |
| `unified_kernels.py` | Eight CUDA-Graph-safe fused Triton kernels for `unified_cell.py` (RMSNorm, gated residual, STE/SO(N) rotation bitpack, margin loss, RoPE embed, online CE) |
| `semantic_codec.py` | Whole-sentence English/equation `int64` bottleneck experiment (closed gate; see results) |
| `latent_tree.py`, `stacked_25d.py` | Hidden thoughts inside the LLM: one path, a tree, or two planes |
| `rl.py`, `unified_engine.py` | Search over packed plans, and plans longer than one `int64` |
| `grid.py`, `ppnl.py`, `boxoban.py`, `programs.py` | Rules and search for grids, the PPNL benchmark, Sokoban and list programs |
| `hypernet.py` | A plan vector that turns weight sliders inside the model |
| `kv_graph.py` | Long texts as a few picked key-value pairs per chunk, chosen by a learned gate or by the attention they get (H2O) |
| `verifiers.py` | Exact rewards: programs in a sandbox (bubblewrap or Docker), maths with SymPy, Lean 4 proofs |
| `harness.py`, `server.py` | A small coding agent, and a local server for OpenCode |
| `engine.cpp`, `engine.py` | Writes the coding agent's replies in C++ |
| `swarm.py` | Agents that exchange `int64` packets, and scores that push away from known answers |
| `engram.py` | A lookup table in normal memory for stored facts |
| `rubric_planner.py`, `steps.py` | Plans for texts that no rule can check |

`scripts/` holds one file per benchmark, `tests/` the unit tests, `docs/` the architecture research, proof audit, mathematical foundations, and analytical scaling laws, `formal/` the Lean 4 proofs (`BitWalkFoundations.lean`), `paper/` the paper, and `results/` a table (`.md`) and the raw
numbers (`.json`) of every run.

## All results

All numbers were measured on the RTX 5070. Unless a table says otherwise, the model is Qwen2.5-Coder-0.5B, each arm has one seed, and
the problems were never seen in training. "Pass@1" is the share solved on the first try.

### The code itself

**Theorem 1** (`results/theorem1_snr.md`). The original design (θ=50, random basis) recovers 46.8% of symbols and 0% of
full paths at D=256, T=32. Low θ makes neighbouring steps nearly identical, so cross-talk adds up instead of averaging
out. The default `mode="exact"` spaces frequencies evenly and uses basis vectors that are rotations of each other. It
recovers 100% of paths in every tested setting, and is lossless if `4T <= D`, or `4T <= 2D` with T dividing D. Use `mode="theta"` for the original.

**Walks that may stop** (`RoPEBitWalkCodec(halt=True)`, `results/variable_halt.md`). Symbol `11` becomes HALT, and all steps after it are zeroed. The exact codec had no cross-talk
to remove; the gain is a stronger signal per move. After noise of 0.06 per number, all moves are read back in:

| Codec | 4 moves | 16 moves | 28 moves |
|---|---:|---:|---:|
| 32 mandatory moves | 82.6% | 45.8% | 25.4% |
| HALT, unused steps zeroed | 100.0% | 91.0% | 35.1% |

On 512 unseen grid puzzles with shortest solutions of 4 to 28 moves, each search checks 2,560 walks:

| Arm | Goal reached | Stops on the goal | Average moves | Leaves the goal or crashes after reaching it |
|---|---:|---:|---:|---:|
| Fixed 32 moves | 64.6% | 0.2% | 32.0 | 99.7% |
| HALT + 0.01 penalty per step | 43.2% | 43.2% | 9.4 | 0.0% |
| Control: HALT, no penalty | 53.9% | 52.5% | 13.8 | 2.5% |
| Control: HALT + penalty, unused steps not zeroed | 43.2% | 43.2% | 7.3 | 0.0% |
| Control: plain shortest-path search | 100.0% | 100.0% | 15.8 | 0.0% |

HALT removes the wandering after the goal, but **reaches it less often**, and the step penalty makes that worse: on puzzles of 21-28 moves
it solves 4.4%, against 21.3% with fixed walks. Zeroing changes nothing here because the LLM already copies every plan that the search
solves. The same searches without the LLM solve exactly as many puzzles.

### Plans as a soft token

**Phase 1 ablation** (`results/paper1_ablation.md`). Qwen2.5-Coder-0.5B, 12-move plans, 512 unseen plans, one seed.

| Arm | Pass@1 | Prompt tokens |
|---|---:|---:|
| Base, no token | 0% | 24 |
| Zeroed token | 0% | 25 |
| Random token | 0% | 25 |
| True token | 100% | 25 |
| Clue as text | 100% | 36 |

The LLM reads the plan from the soft token without loss. The first three arms never see the plan, so their 0% is by
design. Text is equally accurate, equally fast here, and trained in far fewer steps (about 150 against about 1,000).
The measured gain is 11 fewer prompt tokens, not better reasoning.

**Planning without a given route** (`results/reasoning_vs_baseline.md`). 8x8 obstacle grids, 16 moves, 512 unseen
puzzles, one seed. Run it with `scripts/bench_reasoning_vs_baseline.py` (~45 min).

| Arm | Pass@1 | Output tokens | ms/puzzle, batch 1 |
|---|---:|---:|---:|
| Base, direct answer | 3.5% | 17 | 237 |
| Base + text chain-of-thought | 35.5% | 142 | 1858 |
| BitWalk: search + soft token | 97.3% | 17 | 273 |
| BitWalk, oracle plan | 99.6% | 17 | 262 |
| Control: same search, no LLM | 97.1% | 0 | 5 |
| Control: same search, plan as text | 96.7% | 17 | 226 |
| Control: direct + rule checker, best of 64 | 44.3% | 1088 | 458 |
| Control: plain BFS | 100% | 0 | 0.1 |

An LLM with this search tool is far more accurate than the same LLM without it, and 6.8x faster than chain-of-thought.
The controls show that the gain comes from the search and its rule checker: the soft token matches a text plan and does
not beat it. This is not evidence that the LLM reasons better.

**Public planning benchmark: PPNL** (`results/ppnl.md`). Trained on 6x6 grids only; share of reachable puzzles solved.

| Arm | 6x6, new maps | 5x5 | 7x7 | 6-11 obstacles |
|---|---:|---:|---:|---:|
| Direct answer | 88.0% | 87.2% | 69.1% | 63.7% |
| Text chain of thought | 91.9% | 91.6% | 89.8% | 70.5% |
| BitWalk: search + soft token | 99.3% | 99.2% | 97.5% | 94.9% |
| Control: same search, no LLM | 99.6% | 99.4% | 100.0% | 96.1% |
| Control: same search, plan as text | 99.6% | 99.4% | 100.0% | 96.1% |

**Sokoban: Boxoban test set** (`results/boxoban.md`, `results/pipeline.md`). 1,000 levels, 0.5B model.

| Arm | Solved | Plans copied exactly |
|---|---:|---:|
| Direct answer | 0.1% | |
| Text chain of thought | 0.2% | |
| Control: search, no LLM | 39.6% | |
| Control: same search, plan as text | 38.9% | 100.0% |
| BitWalk: search + soft token | 22.7% | 51.2% |

`scripts/pipeline.py` joins search, codec and LLM in one solver and trains the parts together. Its search leaves out plans of
32 moves, so its scores differ slightly from the table above.

| Joined solver | Search alone | Whole solver | Plans copied exactly |
|---|---:|---:|---:|
| Before | 38.1% | 24.3% | 58.3% |
| After training the LLM to read random routes | 39.1% | 33.6% | 85.7% |
| After that and reinforcement learning | 37.8% | 34.2% | 0.8% |

Reader training added 9.3 points; all training together added 9.9 (95% interval 7.8 to 12.1). Reinforcement learning of the
search made it worse on validation (40.0% to 29.0%), so the solver keeps the search from before. Reinforcement learning of
the LLM added almost nothing, and the LLM now writes extra moves after the plan. Moves after a solved level do not count, so
the reward did not stop this. The whole solver still scores below its own search: the LLM loses solutions, it adds none.

**Plans beyond 32 moves** (`results/hybrid_sketch_extension.md`, `results/hybrid_sketch_extension_long.md`). 128 unseen
Python tasks: drive a named robot through a 20x20 maze in 36-48 moves. A rough route is refined into checked segments, and
each segment becomes one soft token.

| Arm | Pass@1, 1,200 training steps | Pass@1, 8,000 steps | Context + output tokens |
|---|---:|---:|---:|
| Direct answer | 0.0% | 0.0% | 606 |
| Text chain of thought | 0.0% | 0.0% | 629 |
| One int64, 31 moves (cannot cover the route) | 0.0% | 0.0% | 108 |
| BitWalk-Extend: soft tokens only | 0.0% | 52.3% | 126 |
| BitWalk-Hybrid: soft tokens + text anchors | 0.0% | 57.0% | 130 |
| Control: same search, plan as text | 91.4% | 91.4% | 164 |

Soft tokens can carry these long plans after much more training, but text stays 34 points ahead (95% interval 26 to 43) with a
third of the training steps. The text anchors are not shown to help: +4.7 points, interval -5.5 to +15.6. The two arms that
plan for themselves always trained for 600 steps. Plain breadth-first search finds every route.

**A second route after the first is banned** (`results/novelty_discovery.md`). 128 unseen maps with several shortest routes.

| Arm | Novel and correct |
|---|---:|
| Base model, asked for a different approach | 0.8% |
| Model trained with text reasoning, sampled again | 67.2% |
| BitWalk without a ban | 75.8% |
| BitWalk + `SubtractiveMatrixGrader` | 93.0% |
| Control: BitWalk + plain "not the same route" check | 100.0% |

The grader helps, but a one-line check does better. A novel answer here is another route on a small map, not a new idea.

### Memory and weight sliders

**Weight sliders from a hypernetwork** (`results/hypernet_and_context.md`). 32 sliders per weight matrix carry a 12-move plan almost as
well as the soft token: 96.9% against 100.0% on 128 plans, both with LoRA. Without LoRA they reach 18.0% and 14.1%. The
sliders need fewer trained numbers (0.89M against 1.18M), but more storage (25.5 MB against 4.5 MB), more training steps and
more time per answer (228 ms against 190 ms).

**Fixed-size memory for long texts** (`results/hypernet_and_context.md`). Rules at the start of the text are asked for at the
end. The recurrent arm keeps only 32 numbers between 512-token chunks. 128 texts per length; chance is 10%.

| Arm | 1 rule, 16,384 tokens | 4 rules, 16,384 tokens | Peak VRAM, 512 → 16,384 tokens |
|---|---:|---:|---:|
| Recurrent sliders, 32 numbers | 100.0% | 32.0% | 1,028 → 1,028 MB |
| Full KV cache | 100.0% | 100.0% | 1,034 → 1,774 MB |
| Control: no memory | 14.1% | 11.7% | 1,010 → 1,011 MB |

The memory stays constant, and one rule survives eight times the longest training text. With four rules the state holds about
one of them. The first version, trained on four rules from the start, stayed at chance
(`results/hypernet_and_context_no_schedule.md`); this one starts with one short rule and grows.

**Key-value node graph** (`bitwalk/kv_graph.py`, `results/kv_graph.md`). A learned gate keeps 8 key-value pairs of each 512-token
chunk, plus the first token. With edges, 2-bit relations between chunks are added to the stored keys and values. 16,384 tokens, 128 streams per number; chance
is 10%. "Start": all rules in the first chunk. "Spread": anywhere in the text.

| Memory | 1 rule, start / spread | 4 rules, start / spread | 8 rules, start / spread | Memory size | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Full KV cache, no training | 100.0% / 100.0% | 100.0% / 97.7% | 99.2% / 97.7% | 192 MB | 1,766 MB |
| Node graph, no edges | 100.0% / 100.0% | 99.2% / 100.0% | 85.9% / 99.2% | 3.4 MB | 1,049 MB |
| Node graph + BitWalk edges | 95.3% / 92.2% | 89.8% / 96.9% | 64.8% / 89.8% | 3.4 MB | 1,049 MB |
| Recurrent sliders, 32 numbers | 100.0% / 100.0% | 30.5% / 36.7% | 27.3% / 26.6% | under 0.01 MB | 1,034 MB |
| Control: same graph, random nodes | 16.4% / 9.4% | 17.2% / 10.9% | 10.2% / 8.6% | 3.4 MB | 1,055 MB |
| Control: no memory | 8.6% / 15.6% | 9.4% / 7.0% | 12.5% / 12.5% | 0 | 1,015 MB |

Picking nodes works: the graph keeps many rules where the sliders keep one, in 57 times less memory than the full cache. Its weak
spot is eight rules in one chunk, which must share eight nodes. **The BitWalk edges make it worse**, so use `edges=False`. The task asks for
single rules, so it gives edges little to do. The graph still grows with the text (0.1 MB per chunk), and peak VRAM includes the model
(992 MB). The graphs and sliders were trained on this kind of text; the full cache was not trained.

### Tasks without a rule checker

**Maths, writing and GPU kernels.** These have no rule checker to search with, so BitWalk guesses a plan of 31 step types
learned from training answers. "Fine-tuned" is the same model and data without BitWalk.

| Test | Normal | Fine-tuned | BitWalk | BitWalk, wrong plan |
|---|---:|---:|---:|---:|
| MATH-500, correct (`results/math.md`) | 8.6% | 8.6% | 6.8% | 8.8% |
| Writing, beats the normal model (`results/writing.md`) | | 78.3% | 72.0% | |
| Working GPU kernels, 200 unseen KernelBook modules (`results/kernels.md`) | 1.0% | 10.0% | 11.5% | 7.0% |
| Working GPU kernels, 100 KernelBench level 1 tasks | 0.0% | 0.0% | 0.0% | 0.0% |

On kernels BitWalk is level with fine-tuning (+1.5 points, 95% interval -3.0 to +6.0). It beats a wrong plan by 4.5 points
(0.5 to 8.5), but a plan taken from the answer key gives only 10.0%, so the plan itself is not shown to help. No arm solved a
KernelBench task. The KernelBook modules come from code projects that are not in training, but projects copy from each other: 37 of the 200
are at least 80% like a training module. Without them (`results/kernels_rescored.md`) the four scores are 1.2%, 11.0%, 11.7% and 8.0%, so the
copies did not raise them, but the lead over a wrong plan is no longer clear (+3.7 points, -0.6 to +8.0). New runs leave such modules out.
BitWalk did not improve maths. In writing it beats the untrained model, but so does plain fine-tuning, and
a plan made for another prompt does as well (about even in direct comparisons). The gain is from training, not from the plan.
The writing judge is a 4B model that picks the story matching the prompt 73.5% of the time.

**Story arcs chosen with a self-written rubric** (`bitwalk/rubric_planner.py`, `results/open_ended_rubric.md`). The builder writes three criteria for each prompt. A small critic,
trained on the builder's own grades, scores 64 arcs of up to 16 moves (anchor, escalate, shift, stop); arcs like known clichés lose
points; the best one becomes one soft token. 128 unseen prompts, judged blind in both orders by the 4B model:

| Comparison | First one wins | 95% interval | 96 stories | 32 dilemmas |
|---|---:|---:|---:|---:|
| BitWalk-Rubric vs normal model | 66.8% | 58.6 to 74.6 | 81.2% | 23.4% |
| BitWalk-Rubric vs plain fine-tuned | 48.8% | 40.2 to 57.4 | 52.1% | 39.1% |
| BitWalk-Rubric vs wrong plan | 53.1% | 44.5 to 61.7 | 51.0% | 59.4% |
| Plain fine-tuned vs normal model | 65.6% | 57.0 to 74.2 | 82.3% | 15.6% |

**The goal was to beat both plain fine-tuning and wrong plans, and it does not.** Both intervals include 50%. The model does follow its arc a little:
31.2% of beats match, against 26.6% for a wrong plan (+4.6 points, 0.6 to 8.6) and 24.4% for plain fine-tuning (+6.7, 3.1 to 10.3).
The rubric is the weak part: the critic agrees with the builder's own grades on only 55.5% of unseen pairs (chance is 50%). All
training texts are stories, and on the dilemmas every trained arm we compared with the normal model loses to it. The same 4B model labels the beats and judges.

### Long plans

**Long-horizon planning: Tower of Hanoi** (`results/long_horizon.md`). A small planner proposes 15 moves, one int64 carries
them to the LLM, the rules play them, and the loop plans again. The rules only tell legal from illegal, not whether a move
helps. Training uses 3 to 10 disks. Share of 16 starts solved per size:

| Arm | 8 disks (255 moves) | 9 (511) | 10 (1,023) | 11 (2,047) | 12 (4,095) | 14 (16,383) |
|---|---:|---:|---:|---:|---:|---:|
| LLM plans alone, one try | 75% | 50% | 19% | 0% | 0% | 0% |
| LLM plans alone, 8 tries and a vote | 88% | 81% | 19% | 12% | 6% | 0% |
| BitWalk: planner + soft token + LLM | 100% | 100% | 100% | 100% | 100% | 100% |
| Control: same planner, plan as text | 100% | 100% | 100% | 100% | 100% | 100% |
| Control: same planner, no LLM | 100% | 100% | 100% | 100% | 100% | 100% |

The loop runs over 16,000 moves without an error, always on the shortest route. The planner deserves the credit: it learned
from perfect solutions of this one puzzle, and it scores the same without the LLM. The LLM only copies the plan, so this is
not latent reasoning. A simple known rule also solves every size. In a first run the planner failed at 12 disks because it
had always seen empty slots in front of the disks (`results/long_horizon_no_spare_slots.md`); two spare slots fixed that.

### Hidden thoughts

**Tree search inside hidden thoughts** (`results/latent_tree_search.md`). Here nothing outside the LLM plans or checks. At each of
4 ticks the LLM draws 8 `int64` thoughts from its own hidden state, a learned value head scores them, thoughts like rejected
ones lose points, and the best 2 go on (`bitwalk/latent_tree.py`). Problems are made in the style of ProsQA (which of two classes?
guessing gives 50%) and of state tracking (sums that wrap at 10, guessing gives 10%). Training uses 2 to 4 steps.

| Arm | Deduction, 2-4 steps | Deduction, 5-6 | Tracking, 2-4 | Tracking, 5-6 | Tokens written | ms per problem |
|---|---:|---:|---:|---:|---:|---:|
| Direct answer | 54.7% | 49.2% | 10.4% | 10.2% | 1.0 | 23 |
| Text chain-of-thought | 100.0% | 100.0% | 93.8% | 9.8% | 7.7 | 86 |
| Vanilla Coconut | 99.7% | 89.8% | 9.4% | 8.6% | 1.0 | 64 |
| BitWalk-Coconut, one path | 99.7% | 84.8% | 9.9% | 9.0% | 1.0 | 65 |
| BitWalk-Tree, 8 thoughts, keep 2 | 100.0% | 87.9% | 10.4% | 9.4% | 1.0 | 67 |
| Control: constant pause tokens | 100.0% | 87.1% | 9.1% | 10.9% | 1.0 | 23 |

The tree does not help. Constant pause tokens, which carry no thought, score the same and are about three times faster. Giving the LLM the
thoughts of another question, or picking branches at random, does not lower the score either, so it ignores what the
thoughts say. The jump over the direct answer comes from the training schedule, which takes written steps away one by one.
Written thinking is best on both tasks, and no hidden-thought arm learned to track sums.

A second test (`results/latent_reasoning.md`) follows a chain through a shuffled map, with one thought per step. Mean over 1 to
12 steps: written 100.0%, free vectors 72.3%, the same schedule with no thinking at all 71.2%, pause tokens 70.3%, BitWalk
thoughts 70.1%, direct answer 48.1%. Again the hidden thoughts add nothing.

**Training that forces the model to use its thoughts** (`--must_use`). Two things change. Once thinking starts, the question
is hidden from every later token, so only the thoughts can carry it; the map stays visible. And a written step is only taken
away once the current stage is learned (loss below 0.1). Same chain test, 3,000 steps, a quarter of the learning rate:

| Arm (`results/latent_reasoning_must_use.md`, `..._seed1.md`) | Mean, 1-12 steps | 16 steps, never trained | With another question's thoughts |
|---|---:|---:|---:|
| Hidden thoughts, free vectors | 100.0% / 100.0% | 100% / 100% | 6.0% / 4.9% |
| Hidden thoughts, one BitWalk `int64` each | 100.0% / 100.0% | 100% / 100% | 6.0% / 4.9% |
| No thinking, written steps taken away | 41.2% / 40.8% | 0% / 0% | |

Two seeds, 256 unseen maps per length; guessing gives 5%. The model now uses its thoughts: with another question's thoughts
it falls to guessing. Both kinds of thought beat the best no-thinking score of any run (71.2%, above). An `int64` thought
does as well as a free vector of 256 numbers, not better. Limits: this is one simple made-up task, the script gives the model one
thought per step, and written thinking also scores 100%. Hiding the question is not what
makes the difference: with the question left visible (`--show_question`, one seed) the scores are the same, 100.0%, 100% and 6.0%
(`results/latent_reasoning_question_visible.md`). What is left is the staged schedule, the noise-free choices and the lower rate; these
were not separated.

Three failures came first. With a fixed schedule and noisy `int64` choices every hidden-thought arm stayed at guessing
(`results/latent_reasoning_must_use_first_try.md`). At the full learning rate the `int64` arm passed 11 of 12 stages, then
collapsed to 6.0% (`results/latent_reasoning_must_use_full_rate.md`). The lower rate was chosen by training loss alone. The
`int64` choices are now made without noise, unlike in the two older tests above.

The tree test with this training fails (`results/latent_tree_search_must_use.md`): BitWalk-Tree gets 4.7% on 2-4 step deduction, one
`int64` path 3.1%, free vectors 97.7% and pause tokens 98.7%. In 3,000 steps the `int64` arms took away only one written step
of deduction, and no arm learned even the written steps of tracking.

**The tree in two stages** (`results/tree_decoupled_must_use.md`). First a single `int64` path is trained for 12,000 steps, then it is
frozen and only the value head is trained. 256 unseen problems per task and length:

| Arm | Deduction, 2-4 steps | Deduction, 5-6, never trained | Tracking, 2-4 | Tracking, 5-6 |
|---|---:|---:|---:|---:|
| Stage 1: one path | 99.2% | 82.4% | 0.0% | 0.0% |
| Stage 2: tree, value head picks 2 of 8 | 99.3% | 82.4% | 0.0% | 0.0% |
| Control: tree, 2 of 8 at random | 99.0% | 82.0% | 0.0% | 0.0% |
| Control: one path, another question's thoughts | 4.9% | 4.9% | 0.0% | 0.0% |

Longer training fixes the single path: it solves deduction and depends on its own thoughts. The tree adds nothing (+0.1 and +0.0
points over both tasks), and random branches do as well as the value head. The two paths always differ, but on 5-6 steps a right one
exists for only 0.9 points more of the problems, so there is almost nothing to pick. Tracking never passed the first stage, so
0% there means that the training failed, not that search was tested.

**Hidden thoughts in a 1.5B reasoning model** (`results/coconut_showdown_1_5b.md`). DeepSeek-R1-Distill-Qwen-1.5B on the same kind of
deduction. Trained on 2-4 steps, 128 unseen problems per number of steps. No token after the first thought can see the question.

| Arm | 2-4 steps | 5-6 steps, never trained | With another problem's thoughts | ms per problem |
|---|---:|---:|---:|---:|
| Untrained model, its own long reasoning | 3.4% | 3.5% | | 359 |
| Direct answer | 48.2% | 50.4% | | 39 |
| Written steps | 100.0% | 100.0% | | 103 |
| Coconut: free vectors | 100.0% | 50.0% | 4.9% / 7.8% | 102 |
| BitWalk, first version | 25.8% | 10.2% | 8.3% / 8.2% | 109 |
| BitWalk, learned bits | 100.0% | **77.0%** | 6.0% / 7.0% | 124 |

Learned `int64` thoughts carry over to longer problems better than Coconut's free vectors: 96.9% against 57.0% at 5 steps, 57.0% against
43.0% at 6. **Read this with care.** It is one seed, and the learned arm was designed after the first BitWalk arm had failed on this same
task. It also got help that Coconut did not: a head that reads the written steps back during training, and 3,200 extra problems for that
head before each new thought. Arms with hidden thoughts trained for 12,000 steps, the others for 6,000. Written steps still win, and are
slightly faster here. The untrained model was cut off at 1,024 tokens, which most of its answers reached.

The same arms on GSM8K, real school maths, 128 random test problems. The question itself is hidden after the first thought; the story stays visible:

| Arm | Correct | With another problem's thoughts | Tokens written | ms per problem |
|---|---:|---:|---:|---:|
| Untrained model, its own long reasoning | 62.5% | | 858 | 937 (in batches) |
| Direct answer | 30.5% | | 2 | 55 |
| Written steps | **63.3%** | | 40 | 549 |
| Coconut: free vectors | 14.1% | 9.4% | 3 | 149 |
| BitWalk, first version | 14.8% | 10.9% | 3 | 150 |
| BitWalk, learned bits | 11.7% | 10.2% | 3 | 142 |

**Hidden thoughts failed here.** All three kinds do worse than answering directly, and only a little better than with another problem's
thoughts, so they carry almost nothing useful. With 128 problems the three cannot be told apart. The training set is small (7,335 problems;
Coconut's paper used 385,000). The untrained score was first
published as 61.7%, because the answer reader counted one right answer with a unit as wrong.

**A thinking core beside the LLM** (`results/thinking_core_head2head_sums.md`, `results/thinking_core_head2head_chain.md`). The 0.5B model
is frozen. It reads the prompt once, the core takes all steps alone, and the model writes the answer from two soft tokens. Trained on 2 to
8 steps, 256 unseen problems per length, one seed. "Free vectors" is the same core without the snap to `int64`:

| Task | 4 steps | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Chain, `int64` | 100.0% | 100.0% | 100.0% | 98.8% | 99.2% |
| Chain, free vectors | 100.0% | 100.0% | 100.0% | 100.0% | 99.6% |
| Chain, `int64` of another problem | 2.7% | 1.2% | 3.1% | 3.9% | 2.3% |
| Sums, `int64` | 99.2% | 99.6% | 99.2% | 98.8% | 98.0% |
| Sums, free vectors | 100.0% | 100.0% | 100.0% | 100.0% | 99.6% |
| Sums, `int64` of another problem | 14.1% | 10.9% | 10.5% | 12.1% | 13.7% |

Both cores hold up to eight times the longest training length. **Free vectors do not drift here**, so this does not show that `int64`
thoughts are more stable; they are about as good, at 64 bits per register instead of 256 half-precision numbers (4,096 bits).

An earlier version (`results/thinking_core_1path.md`) fell from 73.8% to 17.2% on sums. Four changes were then made together, so it is not
known which one mattered:

1. The LLM's states are normalized per channel with running statistics instead of within each word.
2. Training starts a step from the right thought in 80% of the cases at first and 20% at the end, and flips one or two random bits in 15%.
3. The core and the answer bridge have separate gradient limits.
4. Matching the right next thought counts most in the loss; reading it back as words counts a quarter.

Still needed from before: each word sees the four words before it, training starts with lists of 4 lines that grow to 20, digits are pulled
apart (to the model they are nearly the same word), and the layers that read the prompt learn four times faster.

Written steps and the tree have not been run in full on these tasks.

**Two planes of thoughts** (`Stacked25DReasoner`, `results/stacked_25d.md`). One `int64` plans the rooms to cross, then one per room plans the moves.
128 unseen 16x16 mazes with one route of 36 to 48 moves:

| Arm | Whole route right | Any length from 4 moves | Thoughts right |
|---|---:|---:|---:|
| Text chain of thought | 50.8% | 62.5% | - |
| Flat chain of `int64` thoughts | 0.0% | 0.0% | 0.4% |
| Two planes of `int64` thoughts | 0.0% | 0.0% | 0.8% |
| Control: two planes, room plan of another maze | 0.0% | 0.0% | 0.1% |

**This failed.** Both thinking arms never learned the task (final training loss 0.66 and 0.93, text 0.01), so it cannot say whether two planes beat one.
We first blamed the size of a thought (up to 16 moves at once), but a follow-up on the same mazes (`results/stacked_25d_small.md`) rules that out as the only cause: with 2 moves per thought
the flat chain still scores 0.0%, also when each thought stores the cell it reaches. 9.4% and 10.2% of those thoughts are right, and guessing without turning back gives about
11%. An untested difference: the text arm trains on written steps, and here no written steps are replaced in stages, which is how the hidden thoughts above learned. The maze format
was redesigned twice after early runs in which no arm learned.

**Whole-sentence `int64` bottleneck** (`bitwalk/semantic_codec.py`, `results/semantic_codec.md`). Tested whether 1, 2, or 4 `int64` codes can hold the full meaning of an English algebra sentence (1,000 unseen equations per column, 0.5B model, seed 0, 212 min training):

| Arm | New equations (Eng → eq) | Unseen wordings (Eng → eq) | 6 ops, trained on 1–5 | Validation |
|---|---:|---:|---:|---:|
| 1 `int64` | 0.8% | 0.0% | 0.0% | 1.2% |
| 2 `int64` | 40.9% | 6.3% | 0.0% | 39.6% |
| 4 `int64` | 91.4% | 16.8% | 9.0% | 92.9% |
| 4 free vectors (256 floats each) | 99.4% | 11.6% | 37.1% | 98.6% |
| Text: LLM reads input itself | 100.0% | 57.8% | 72.9% | 100.0% |

**Stop rule triggered (gate closed):** no code count reached 90% on all validation meanings, and unseen wordings collapsed (`16.8%` vs `57.8%` text). This negative result directly motivated Design D: keep natural language in Transformer hidden states and reserve `int64` registers for per-position/per-chunk recurrent state transitions.

### Agents, packets and lookup

**Coding agent with a small memory** (`BitWalkAgentHarness`, `results/harness_coding.md`). The agent fixes 2 bugs in a small generated repository
by running shell commands. Old turns are kept as 8 picked key-value pairs per chunk instead of the full cache. 64 unseen repositories:

| Agent | Resolved | Memory of old turns | Peak VRAM | Time per task |
|---|---:|---:|---:|---:|
| Full cache, not trained | 0.0% | 218 MB | 1,702 MB | 2.5 s |
| Full cache | 100.0% | 66 MB | 1,211 MB | 1.7 s |
| BitWalk harness | 96.9% | 2.3 MB | 1,110 MB | 1.7 s |
| Control: harness with random key-value pairs | 15.6% | 2.5 MB | 1,117 MB | 1.9 s |

Old turns take 29 times less memory, but the peak drops by only 8% because the model itself takes most of it, and the harness is not faster. The
first version resolved 46.9% on another 64 repositories: it copied numbers wrongly from the compressed task text, so that text is now
kept in full. The repositories are much simpler than real ones. The `int64` token is a record of the history; its own effect was not tested.

**Two agents that talk in `int64`** (`results/swarm_engram_llm.md`). Each agent holds 16 private facts and must answer a question about a fact of the
other. First packet: what I need. Second packet: the reply. 128 pairs:

| Arm | Right answers |
|---|---:|
| Two rounds of `int64` packets | 100.0% |
| Control: packets of another pair | 1.2% |
| One agent that sees all 32 facts | 100.0% |

The agents did not invent this scheme: they were taught it with the right packets as targets, and write their own in the test. A first version without that
teaching scored 1.2%, no better than its control.

**A lookup table beside the model** (`ArtificialEngramModule`, same file). 5,000 made-up API signatures, 128 asked in new wording:

| Arm | New wording | Training wording | Trained numbers on the GPU |
|---|---:|---:|---:|
| Model alone | 0.0% | 0.0% | 0 |
| LoRA | 3.9% | 38.3% | 1,081,344 |
| LoRA, 10 x the learning rate | 3.1% | 93.0% | 1,081,344 |
| Engram table, frozen model | 89.1% | 100.0% | 303,104 |
| Control: table with its rows shuffled | 0.0% | 0.0% | 303,104 |

The table itself takes another 64 MB of CPU memory. It recalls stored facts; it does not work out new ones.

### Overview

![The main benchmarks: the model alone, BitWalk and the strongest simple control](results/figures/fig5_all_results.png)

**Overall.** Search with a rule checker makes a small model far better at puzzles. The soft token carries the plan to the model, but
nothing here shows it beats writing the plan as text. Hidden `int64` thoughts can carry a chain of simple steps when training forces the
model to use them. That is shown on three made-up tasks: following a chain, deduction, and adding up numbers with a separate
thinking core. Hidden thoughts failed on long mazes. Story arcs scored with a self-written rubric do not beat plain fine-tuning.
Packets between two agents, a lookup table and a small agent memory work on made-up tests.

### Speed of the thinking core

`BitWalkThinkingCore.think(..., use_cuda_graph=True)` records all steps once and replays them as one launch, forward and backward.
`bitwalk/triton_kernels.py` packs logits into an int64, and turns an int64 into its rotary vector, in one GPU kernel each. The core
uses these kernels whenever CUDA and Triton are there; results and gradients match PyTorch to 1e-5.

| ms per core step (reserved MB), 64 steps, 1 problem | Thinking | Training |
|---|---:|---:|
| PyTorch eager | 2.22 (56) | 5.07 (112) |
| Triton kernels | 2.00 (56) | 4.84 (112) |
| CUDA Graph | 0.45 (98) | 1.20 (638) |
| Both | 0.40 (96) | 1.14 (638) |

Nearly all of the gain is the recording: before it, Python spent more time launching operations than the GPU spent on them. The kernels
alone are 3 to 11 times faster than the operations they replace, but those are a small part of a step. The price is memory: a recorded
training graph keeps 3 to 6 times as much. Each number of steps and prompt shape needs its own recording.
`bench_thinking_core.py` uses it for evaluation, and for training once its lists have reached full length. All sizes: [results/kernel_speedup.md](results/kernel_speedup.md).

A third kernel plays the Sokoban rules. One search of 32,768 walks on each of two levels, median of 5:

| ms | PyTorch | Kernel | Faster |
|---|---:|---:|---:|
| Rules only | 24.6 | 0.3 | 73 times |
| Whole search, random moves | 34.1 | 2.4 | 14 times |
| Whole search, trained proposer | 147.5 | 111.5 | 1.3 times |

With the trained proposer, nearly all the time goes into the proposer network, which the kernel does not touch. The results in this
README were measured before this kernel existed.

**Fused Triton kernels for the Unified Recurrent Transformer** (`bitwalk/unified_kernels.py`, RTX 5070, fwd + bwd, GPU at 84–88% util from concurrent jobs; all 8 kernels are CUDA-Graph-capture safe with zero host sync):

| Kernel & shape | Eager PyTorch | Fused Triton | Speedup | Peak VRAM saved |
|---|---:|---:|---:|---:|
| `fused_rmsnorm` `(8192×896 bf16)` | 2.289 ms / 218.4 MB | 0.174 ms / 56.9 MB | **13.15×** | **-161.4 MB** |
| `fused_gated_residual_rmsnorm` `(32768×256 bf16)` | 5.637 ms / 368.1 MB | 0.560 ms / 159.1 MB | **10.06×** | **-209.0 MB** |
| `chunked_ce_per_seq` / `fused_online_ce_vec` `(B=16, 256v, 152k bf16)` | 21.417 ms / 330.1 MB | 2.247 ms / 255.6 MB | **9.53×** | **-74.6 MB** |
| `fused_online_ce_sum` `(128×151936 bf16)` | 2.560 ms / 417.2 MB | 0.315 ms / 232.6 MB | **8.13×** | **-184.6 MB** |
| `fused_scaled_rope_embed` `(32768×256 bf16)` | 1.622 ms / 152.6 MB | 0.530 ms / 88.6 MB | **3.06×** | **-64.0 MB** |
| `rotation_ste_bitpack` `(32768×64 fp32)` | 0.491 ms / 98.8 MB | 0.188 ms / 56.3 MB | **2.61×** | **-42.5 MB** |
| `fused_bit_margin_loss` `(32768×64 fp32)` | 0.358 ms / 164.0 MB | 0.168 ms / 116.0 MB | **2.13×** | **-48.0 MB** |
| `fused_scaled_ste_bitpack` `(32768×64 fp32)` | 0.293 ms / 166.0 MB | 0.169 ms / 140.3 MB | **1.73×** | **-25.8 MB** |

*(These are kernel micro-benchmarks. Full 5-arm Design D model training benchmarks in `scripts/bench_unified_cell.py` are unit-tested (`145/145`) and ready to run, with no trained checkpoint numbers reported yet.)*

**Hoisted `kv_out` + chunk-grouped `W→T` SDPA (`bitwalk/unified_cell.py`, `B=4, d=896, d_w=256, BF16`, fwd+bwd, RTX 5070):**

| `chunk_size` & `L` | Before (`kv_out` on `U_tok`) | After (hoisted on `U`) | Speedup | Peak VRAM saved |
|---|---:|---:|---:|---:|
| `chunk_size=16, L=512` | 11.031 ms / 1,360.7 MB | **5.707 ms / 220.7 MB** | **1.93×** | **-1,140.0 MB (-83.8%)** |
| `chunk_size=64, L=512` | 9.949 ms / 1,335.2 MB | **5.364 ms / 145.6 MB** | **1.85×** | **-1,189.6 MB (-89.1%)** |
| `chunk_size=16, L=1024` | 21.673 ms / 2,723.1 MB | **7.732 ms / 439.7 MB** | **2.80×** | **-2,283.4 MB (-83.9%)** |
| `chunk_size=64, L=1024` | 19.162 ms / 2,646.6 MB | **5.290 ms / 270.0 MB** | **3.62×** | **-2,376.6 MB (-89.8%)** |

## Reproduce

Each script writes its table and raw numbers to `results/`. Most take `--out` for another name and `--help` for all options.

The data is not included. PPNL, Boxoban with its A* solutions, WritingPrompts, KernelBench and KernelBook go in `data/`;
MATH is read from the Hugging Face cache. Each script's header names its source.

```bash
.venv/bin/python scripts/bench_ppnl.py
.venv/bin/python scripts/bench_boxoban_search.py && .venv/bin/python scripts/bench_boxoban.py
.venv/bin/python scripts/pipeline.py          # needs the two Boxoban runs above
.venv/bin/python scripts/bench_math.py
.venv/bin/python scripts/bench_writing.py --judge path/to/a/local/chat/model
.venv/bin/python scripts/bench_kernels.py     # runs generated code in a bubblewrap sandbox
.venv/bin/python scripts/bench_hybrid_sketch_extension.py --read_steps 8000 --out results/hybrid_sketch_extension_long
.venv/bin/python scripts/bench_novelty_discovery.py    # needs the PPNL run above
.venv/bin/python scripts/bench_hypernet_and_context.py
.venv/bin/python scripts/bench_long_horizon.py    # ~70 min
.venv/bin/python scripts/bench_latent_tree_search.py    # ~65 min
.venv/bin/python scripts/bench_latent_reasoning.py    # ~55 min
.venv/bin/python scripts/bench_latent_reasoning.py --must_use --steps 3000 --rate 0.25 --out results/latent_reasoning_must_use    # ~40 min
.venv/bin/python scripts/bench_latent_reasoning.py --must_use --show_question --steps 3000 --rate 0.25 --out results/latent_reasoning_question_visible    # ~40 min
.venv/bin/python scripts/bench_latent_tree_search.py --must_use --steps 3000 --rate 0.25 --out results/latent_tree_search_must_use    # ~40 min
.venv/bin/python scripts/bench_tree_decoupled.py    # two-stage tree
.venv/bin/python scripts/bench_kv_graph.py    # ~72 min
.venv/bin/python scripts/bench_variable_halt.py    # ~50 min
.venv/bin/python scripts/bench_open_ended_rubric.py --judge path/to/a/local/chat/model
.venv/bin/python scripts/bench_harness_coding.py    # ~50 min, runs the agent in a bubblewrap sandbox
.venv/bin/python scripts/bench_engine.py    # ~1 min, Python against C++
.venv/bin/python scripts/bench_25d_stacked.py    # ~2.3 h
.venv/bin/python scripts/bench_25d_stacked.py --small --out results/stacked_25d_small    # ~1.5 h
.venv/bin/python scripts/bench_swarm_and_engram_llm.py    # ~1 h
.venv/bin/python scripts/bench_coconut_showdown.py    # many hours; continues after a stop
.venv/bin/python scripts/bench_emergent_language.py  # not run in full yet; needs data/kernelbook, or --tasks chain sums
.venv/bin/python scripts/bench_thinking_core.py      # about 8 hours for all tasks and arms, projected from 50 steps each; only the two one-path cores on chain and sums have run in full
.venv/bin/python scripts/bench_thinking_core_english.py --allow_download   # MuSiQue and GSM8K; not run yet, needs about 11 GB of free GPU memory
.venv/bin/python scripts/split_audit.py       # 32 s, CPU: no test problem of chain, sums, MuSiQue or GSM8K is in training
.venv/bin/python scripts/bench_kernel_speedup.py    # ~3 min, needs CUDA and Triton
.venv/bin/python scripts/bench_semantic_codec.py    # whole-sentence int64 bottleneck (~3.5 h)
.venv/bin/python scripts/bench_unified_cell.py --dry_run   # CPU sanity check for Design D (all 5 arms)
.venv/bin/python scripts/bench_unified_cell.py --arms A A_prime B C D --seeds 0 1 2 --steps 4000 --n_eval 1500 --out results/unified_cell_p1   # Design D baseline (mod97; GPU, not yet run)
.venv/bin/python scripts/bench_unified_cell.py --arms B C D --task s5 --chunk_size 16 --quant_mode rotation --lr_schedule cosine --eval_ks 1 2 4 8 --step_emb --out results/unified_cell_s5   # NC1-complete S5 scaling run (GPU, not yet run)
.venv/bin/python scripts/bench_unified_cell.py --arms C D --task multireg --n_regs 10 --chunk_size 16 --quant_mode rotation --out results/unified_cell_multireg   # >64-bit capacity elbow (GPU, not yet run)
.venv/bin/python -m pytest tests/test_math_foundations.py -v   # numerical checks behind BITWALK_MATHEMATICAL_FOUNDATIONS.md
# MATHLIB_PACKAGES=/path/to/.lake/packages ./formal/check.sh   # check Lean 4.36.0-rc1 proofs in formal/BitWalkFoundations.lean
.venv/bin/python scripts/make_figures.py      # draws results/figures/ from the saved results, also the chart at the top; new runs appear by themselves
```

## Not shown yet

`LatentSwarmOrchestrator` is the token-free communication primitive for an OpenCode-backed worker swarm. Give it a
`(batch, workers, hidden_size)` tensor of worker hidden states; it returns each worker a latent context built only from
the other active workers. Its interface accepts no text, tokenizer, or token IDs. The existing
`bitwalk.server` OpenAI-compatible endpoint is still a single-agent chat backend: this primitive is not yet wired to
OpenCode's native subagent lifecycle, and native OpenCode agents should not be assumed to use the latent bus.

## Limits

- **Small models.** Nearly everything uses a 0.5B model; one benchmark uses a 1.5B model.
- **One seed.** Only the staged hidden thoughts on the chain task have two. Small differences may be chance.
- **Made-up tasks.** Mazes, chains, sums, deduction, messages and repositories are generated. Most have cheap exact solvers.
- **Text is a strong rival.** A plan written as text was about as good as the soft token or better, and written steps as good as hidden
  thoughts or better.
- **Design choices followed failures.** Several arms were redesigned after a failed run on the same task, as their sections say.
- **Unfinished.** `bench_emergent_language.py` and most arms of `bench_thinking_core.py` have not run in full.

The kernel results above come from a judge that ran generated code in the same process as its checks, so code
written to cheat could have faked a pass; no such case was looked for. The judge now keeps the right outputs in a separate sandbox, but the
kernels have not been judged again, and it still takes a kernel's own word for its speed. The server was tested with a client that sends OpenCode's format, not with OpenCode itself.

The paper with the theory, diagrams and all results is [paper/main.pdf](paper/main.pdf) (source: `paper/main.tex`).

## License

Proprietary - All Rights Reserved. See [LICENSE](LICENSE).
