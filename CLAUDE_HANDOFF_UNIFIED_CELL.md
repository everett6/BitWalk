# Claude Code Handoff — BitWalk Unified Recurrent Transformer (Prototype 1, Design D)

Date: 2027-01-01  
Repo: `/home/everett/BitWalk`  
Python env: **Always use `.venv/bin/python`** (system `python3` hits `libtorchaudio.abi3.so: undefined symbol`).  
Hardware: RTX 5070 12 GB, Ryzen 9 7950X, Ubuntu 24.04 (`torch 2.10.0+cu128`, `cuda 12.8`, `triton 3.6.0`, `transformers 5.17.0`).

---

## 1. Hard Guardrails (Do Not Violate)

1. **NEVER touch Version 2** (`.claude/worktrees/bitwalk-2`, branch `bitwalk-2`) — do not read, edit, run, or inspect its files/results/checkpoints.
2. **Do not modify** existing `SemanticCodec` code, datasets, checkpoints, or prior `results/semantic_codec*.{json,md}` unless explicitly requested.
3. **Do not commit or push** anything unless explicitly requested.
4. **Always check `nvidia-smi` before loading Qwen onto CUDA.** Last check: `2,082 MiB` used / **`9,750 MiB` free** / `12,227 MiB` total (`87%` util — another process may still be running; do not kill live jobs).
5. **Keep the project name `BitWalk`.**
6. **No training has been run for Prototype 1 yet.** Wait for explicit user confirmation before launching full multi-seed runs.

---

## 2. Executive Summary of What Was Built & Verified

Implemented **Design D (`10 + 4K + 10`)** on `Qwen2.5-Coder-0.5B-Instruct` (`494,032,768` exact params with `q/k/v` biases, tied embeddings, `d=896, L=24, I=4864, H_q=14, H_kv=2, d_h=64, V=151936`):

- **Prelude**: Qwen layers `0..9`
- **Unified Recurrent Cell (`K` iterations, shared weights)**: Qwen layers `10..13` + `UnifiedBitWalkCell` (separated discrete `4 × int64` registers + `4 × 256` continuous scratchpad, strict prefix-causal memory scoping, zero-init `g_out` gate giving exact Qwen identity at `K=1`)
- **Coda**: Qwen layers `14..23`
- **5 Controlled Arms** (`bench_unified_cell.py`):
  - `A`: Standard Qwen24 + LoRA (no recurrence, no extra params)
  - `A_prime`: Standard Qwen24 + LoRA + `MatchedMLPControl(hidden=3032)` hooked after layer 13 (`5,434,241` params, **`-0.02%`** vs `D`)
  - `B`: `LoopedQwen` (`10 + 4K + 10`, zero extra params, **no cell**, same `K` schedule)
  - `C`: `UnifiedQwenDesignD(..., mode="continuous")` (twin continuous streams, `5,418,498` params, **`-0.31%`** vs `D`)
  - `D`: `UnifiedQwenDesignD(..., mode="hybrid")` (`4 × int64` discrete + `4 × 256` continuous, `5,435,202` params)

All **115/115 unified tests pass** in `21.19s`:
```bash
.venv/bin/python -m pytest tests/test_unified_cell.py tests/test_unified_kernels.py tests/test_bench_unified_cell.py tests/test_bench_unified_runs.py -v
```

---

## 3. Exact File Map (Uncommitted Working Tree)

### Prototype 1 files (ready & verified)
- `bitwalk/unified_cell.py` — `RMSNorm` (uses fused kernel), `UnifiedBitWalkCell` (`hybrid`/`continuous`/`discrete`, `chunk_size=1` Topology 2 & `chunk_size>1` Topology 6, `quant_mode="ste"|"rotation"`, optional zero-init `use_step_emb`/`max_steps`, split `W_gu`/`W_gs` zero-concat gate, GQA `enable_gqa=True` `_causal_mem_xattn` with `is_causal=True` fast path, `m_mask` support, deduplicated `_build_masked_allow`, incremental `kv_cached` updates, bounded 64-entry mask cache, causal interventions, `disable_disc` cutting `block_cont` context), `DesignDCache` (incl. `M_mask_hist` & `KV_mem_hist`), `run_qwen_slice(..., layer_idx=start)`, `UnifiedQwenDesignD` (keeps `codec`, `norm_q`, `W_q`, `halt_head` in FP32 even on BF16 Qwen; fixes checkpoint closure `step_i=k`), `stage_b_losses`, `stage_d_halt_loss`, `chunked_ce`, `chunked_ce_per_seq`, `workspace_metrics` (incl. `margin_band_frac`), `estimate_cell_spectral_norm`.
- `bitwalk/unified_kernels.py` — 8 fused CUDA/Triton kernels (100% CUDA-Graph-capture safe, zero host sync, exact PyTorch CPU/non-Triton fallbacks): `fused_rmsnorm`, `fused_gated_residual_rmsnorm`, `fused_scaled_ste_bitpack`, `rotation_ste_bitpack` (fused SO(N) Householder-pair backward), `fused_bit_margin_loss`, `fused_scaled_rope_embed`, `fused_online_ce_sum`, and `fused_online_ce_vec` (per-row FP32 CE vector for `chunked_ce_per_seq`).
- `scripts/bench_unified_cell.py` — Arms `A`, `A_prime`, `B`, `C`, `D`; formal scaling task suite (`--task mod97|s5|multireg`, `--n_regs`), held-out pairs `{("A","D"), ("D","B"), ("A","C")}`, lengths `1..4` train / `5..8` depth extrap; **leak-free training**; zero-pad length-bucketed cached `evaluate_split` (fixes `chunk_size > 1` left-pad chunk-boundary shift & unlocks `is_causal=True`); `MasterAdamW.set_lr` + `lr_at_step` (`constant` / `cosine`); `LoopedQwen` (Arm `B`, supports `return_deep=True`); `verify_program_trace`; `op_token_positions`; vectorized `per_seq_ce`; `self_distill_loss`; `state_supervision_loss`; `fit_depth_scaling` (`beta_K`, `R^2`, `delta_acc`); `--dry_run`; `--profile`; optional scaling flags (all default off).
- `tests/test_unified_cell.py` — 48 tests (theorems 1–3, exact zero-gate identity, KV-cache parity `n=1` & `n>1` with/without left-padding, incremental `KV_mem_hist` parity across chunk boundaries for `hybrid`/`continuous`, zero-init `use_step_emb` identity & distinct checkpointed grads, `margin_band_frac`, `attention_mask` applied to workspace memory, `disable_disc` cutting `block_cont` context, checkpointed STE grad flow, Stage B/D losses, interventions, `<1%` param parity).
- `tests/test_unified_kernels.py` — 48 tests (FP32 & BF16 fwd+bwd parity for all 8 kernels incl. `V=151,936`, `-100` & all-ignored rows, strided slices, `N=1,6,64` sign-bit-63 packing, `out_dtype=bf16` RoPE embed with FP32 STE grads, simultaneous CUDA-Graph capture+replay, end-to-end BF16 `UnifiedQwenDesignD` on CUDA, FP32 precision guards, `rotation_ste_bitpack` exactness/CUDA-Graph/non-vanishing grads at `|z|=10`, `fused_online_ce_vec` & `chunked_ce_per_seq` parity/CUDA-Graph).
- `tests/test_bench_unified_cell.py` — 7 tests (leak-free `in_dist` exclusion, Arm `B` `LoopedQwen` parity/cache/no-cell check, end-to-end combo step with trace verifier, zero-pad cached `evaluate_split` == unpadded `batch=1`, `s5` & `multireg` generators/verifiers/probes/splits, `fit_depth_scaling`, `cosine` LR, report rendering).
- `tests/test_bench_unified_runs.py` — 12 tests (`MasterAdamW`, resume-safe `.partial.json`, validation-only `K` selection, 25% length cap, disjoint splits, exact `mcnemar`, all 5 arms tiny-CPU training smoke).

### Prior uncommitted files (pre-existing, do not alter unless asked)
- `bitwalk/__init__.py`, `bitwalk/semantic_codec.py`, `scripts/bench_semantic_codec.py`, `scripts/meanings.py`, `tests/test_semantic_codec.py`, `results/semantic_codec*.{json,md}`

### Research & theorem docs (pushed in `docs/`)
- `docs/BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md` (927 lines, verdict: `CONDITIONAL GO`)
- `docs/BITWALK_LLM_ARCHITECTURE_RESEARCH.md`
- `docs/BITWALK_EXACT_COMPOSITION_THEOREM.md` (Theorem 1–3 proofs verified to `1e-8`, `Z_97` & `S_5^9`)

---

## 4. Bugs Found & Fixed (All Covered by Regression Tests)

1. **`_margin_bwd` host sync**: `grad_out.item()` broke CUDA-Graph capture → replaced with GPU `grad_out_ptr` tensor.
2. **RoPE embed backward slowness (`0.87×` vs eager)**: 3× `(T, D)` scattered gathers in Triton → replaced with cuBLAS/Tensor-Core `g2 @ atoms.T` + fused `_scores_to_dbits` Triton kernel (`3.06×` combined fwd+bwd speedup).
3. **BF16 precision/dtype mismatch in `UnifiedQwenDesignD`**: `.to(dtype=bf16)` cast `codec.atoms`, `norm_q`, `W_q`, and `halt_head` to BF16 → now explicitly kept in FP32.
4. **Attention mask ignored by workspace memory**: left-padded tokens leaked into `M_full` (`diff = 1.31–2.85`) → added `m_mask`, zeroed padded rows in `M_new`, masked `key_mask` in `_causal_mem_xattn` with zero-sync `has_any` / dummy-key-0 guard, masked `h_summary`/`p_halt`, stored `M_mask_hist` in `DesignDCache`.
5. **`disable_disc` leaked into continuous block**: `E_reg` + `W_r` + `o_d_mem` still flowed via `flat_d` into `block_cont(..., ctx=flat_d)` (`max diff = 0.87` into `C`) → now passes `ctx=None` under `disable_disc`, and zeroes `force_continuous` discrete `ws_parts`.
6. **Multi-token cached calls (`n > 1`) broken**: `create_causal_mask` defaulted to `layer_idx=0` on `cache.middle[k]` and `cache.coda` (returned `0`), causing `RuntimeError: size 9 vs 4` with `attention_mask` and `diff ~ 1.4` without → extracted `run_qwen_slice(..., layer_idx=start)` and explicitly rejected `share_mid_kv=True` when `cache is not None and K > 1`.
7. **`in_dist` train/eval leakage**: `eval-id` sampled from the same ~18.6k space as `64,000` train draws → `train_arm` now builds `splits` upfront and passes `forbidden = {p for p, _ in splits["in_dist"]}` to `sample_train_program_with_trace`.
8. **Missing loop-only control arm**: added Arm `B` (`LoopedQwen`).
9. **Dead `halt_head` grad at `K=2, 3`**: `K_min=min(2, K - 1)` masked out every halt slot → fixed to `K_min=min(2, max(0, K - 2))`.

---

## 5. Measured RTX 5070 Kernel Micro-Benchmark (fwd + bwd)

Measured on `NVIDIA GeForce RTX 5070` (GPU at 84–88% util from concurrent jobs):

| Kernel & Shape | Eager PyTorch | Fused Triton | Speedup | Peak VRAM Saved |
|---|---:|---:|---:|---:|
| `rmsnorm` `(8192×896 bf16)` | 2.289 ms / 218.4 MB | 0.174 ms / 56.9 MB | **13.15×** | **-161.4 MB** |
| `gated_res_rmsnorm` `(32768×256 bf16)` | 5.637 ms / 368.1 MB | 0.560 ms / 159.1 MB | **10.06×** | **-209.0 MB** |
| `scaled_ste_bitpack` `(32768×64 fp32)` | 0.293 ms / 166.0 MB | 0.169 ms / 140.3 MB | **1.73×** | **-25.8 MB** |
| `bit_margin_loss` `(32768×64 fp32)` | 0.358 ms / 164.0 MB | 0.168 ms / 116.0 MB | **2.13×** | **-48.0 MB** |
| `scaled_rope_embed` `(32768×256 bf16)` | 1.622 ms / 152.6 MB | 0.530 ms / 88.6 MB | **3.06×** | **-64.0 MB** |
| `online_ce` `(128×151936 bf16)` | 2.560 ms / 417.2 MB | 0.315 ms / 232.6 MB | **8.13×** | **-184.6 MB** |
| `rotation_ste_bitpack` `(32768×64 fp32)` | 0.491 ms / 98.8 MB | 0.188 ms / 56.3 MB | **2.61×** | **-42.5 MB** |
| `chunked_ce_per_seq` `(B=16, 256v, 152k bf16)` | 21.417 ms / 330.1 MB | 2.247 ms / 255.6 MB | **9.53×** | **-74.6 MB** |

*(For `scaled_rope_embed` in `bf16`, backward uses BF16 tensor-core matmul with cosine similarity `> 0.9999` vs FP32 reference; FP32 outputs run exact FP32 cuBLAS matmul to `atol=1e-4, rtol=1e-3`. Incremental `KV_mem_hist` decode matched full `kv_proj(M_full)` to `0.000e+00` in BF16 at `L=1024`; latency was parity `1.92 ms` because `B=1` decode is launch-bound at `L=1024`.)*

---

## 6. Key Verified Scaling-Law Numbers (Exact Analytical, From Code)

- **Empirical scaling laws ($L = E + AN^{-\alpha} + BD^{-\beta}$) are NOT proven** — only resource laws and conditional bounds (rate-distortion floor, $\text{TC}^0$ sequential-depth horizon, Lyapunov spectral threshold $\rho \approx 1$) are proven.
- **Parameter ratio** (`1 UnifiedBitWalkCell` vs `4` Qwen2.5 layers):
  - Fixed `d_w=256`: `9.1%` (0.5B) → `4.9%` (1.5B) → `4.3%` (3B) → `3.5%` (7B) ($\Theta(d^{-1})$).
  - Proportional `d_w ≈ 0.286d`: `9.1%` → `8.6%` → `8.9%` → `9.1%` ($\Theta(1)$).
- **Effective non-embedding params** on Qwen2.5-0.5B (`N_static = 363.30M`): `K=1: 363.3M (1.02×)`, `K=2: 428.4M (1.20×)`, `K=4: 558.5M (1.56×)`, `K=7: 753.8M (2.11×)`, `K=28: 2.12B (5.93×)`.
- **Middle-block FLOPs/tok** (`4×Qwen` vs `cell`):
  - `chunk_size=1`: cell costs `32.7M` (`27.2%` of 4L) @ `L=128` to `65.8M` (`36.9%`) @ `L=8192`; quadratic `mem_attn` slope is `4,096 FLOPs/tok^2` (**57.1%** of 4 Qwen layers' `7,168`).
  - `chunk_size=16` (Topology 6): cell drops to `13.3M` (`11.1%`) @ `L=128` to `15.4M` (`8.6%`) @ `L=8192`; `mem_attn` slope drops **16×** to `256 FLOPs/tok^2` (**3.6%** of 4 Qwen layers).
- **KV + workspace cache (BF16, `share_mid_kv=False`)**: `12,288 B/tok` base + `2,560 B/tok` per `K` (`+20.8%` per `K`; `15,360 B/tok` = `+25.0%` at `K=2`).
- **Discrete capacity note**: `mod 97` needs only `6.6` bits, so `m_b=4` (`256` bits) has a **`0.00 nat`** floor — it tests *compositionality & depth*, not discrete channel capacity.

---

## 7. Scaling-Law Training Flags (All Default Off for Controlled Baseline)

In `scripts/bench_unified_cell.py`:
- `--task {mod97,s5,multireg}` (default `mod97`; `s5` = Barrington $\mathsf{NC}^1$-complete group, `multireg` = coupled $\mathbb{Z}_{97}^r$ capacity scaling)
- `--n_regs INT` (default `2`; register count for `--task multireg`)
- `--eval_ks INT ...` (default `1 2 4`; recurrent depths evaluated for looped arms & `beta_K` fit)
- `--chunk_size INT` (default `1`; use `16` for Topology 6 scaling runs)
- `--quant_mode {ste,rotation}` (default `ste`; `rotation` enables fused Triton SO(N) rotation trick)
- `--step_emb` (adds zero-initialized loop-step embedding inside `UnifiedBitWalkCell`)
- `--lr_schedule {constant,cosine}` (default `constant`; `cosine` = 5% linear warmup + cosine decay to `0.1 * lr`)
- `--w_deep FLOAT` (default `0.0`; intermediate-loop CE deep supervision via `chunked_ce`)
- `--w_distill FLOAT` (default `0.0`; cosine self-distillation from detached deepest `K` loop)
- `--w_state FLOAT` (default `0.0`; causal per-op intermediate-state probe CE across all arms)
- `--w_halt FLOAT` (default `0.0`; Stage D PonderNet+Ouro `stage_d_halt_loss` using vectorized `chunked_ce_per_seq`)
- `--k_min INT` / `--k_max INT` (default `1` / `4`)
- `--log_rho` (logs power-iteration `rho_hat = ||J_cell||_2` on log steps)

---

## 8. Instructions & Recommended Next Sequence for Claude Code

1. **Re-check GPU first**:
   ```bash
   nvidia-smi --query-gpu=memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader
   ```
2. **Run `--dry_run` + unit tests if you make any edits**:
   ```bash
   .venv/bin/python -m pytest tests/test_unified_cell.py tests/test_unified_kernels.py tests/test_bench_unified_cell.py -v
   .venv/bin/python scripts/bench_unified_cell.py --dry_run
   ```
3. **Profile real hardware VRAM & latency** (requires user go-ahead / free GPU):
   ```bash
   .venv/bin/python scripts/bench_unified_cell.py --profile --out checkpoints/run/unified_profile
   ```
4. **20-step sanity smoke test before full pilot**:
   ```bash
   .venv/bin/python scripts/bench_unified_cell.py --arms D --seeds 0 --steps 20 --n_eval 32 --log_rho --out checkpoints/run/unified_smoke
   ```
   Check `gn_total`, `gn_lora`, `gn_extra`, `h_rms`, `g_out`, `z_abs`, `z_min_margin`, `erank`, `dead_bits`, `unique_frac`, and `rho_hat`.
5. **Controlled Prototype 1 pilot (baseline defaults, 3 seeds, McNemar `N=1500`)**:
   ```bash
   .venv/bin/python scripts/bench_unified_cell.py --arms A A_prime B C D --seeds 0 1 2 --steps 4000 --n_eval 1500 --out results/unified_cell_p1
   ```
6. **Scaling-lever ablation** (run *after* baseline, do not confound them):
   ```bash
   .venv/bin/python scripts/bench_unified_cell.py --arms B C D --seeds 0 1 2 --chunk_size 16 --quant_mode rotation --w_deep 0.2 --w_distill 0.2 --w_state 0.2 --log_rho --out results/unified_cell_scaling
   ```
7. **Post-pilot scaling-law validation**: sweep `K in {1, 2, 4, 8}`, fit the recurrence-exchange exponent `gamma`, verify `erank` does not collapse with `D`, add a high-entropy task (`> 64` bits) if testing the Proposition 1 capacity elbow, and test `Qwen2.5-Coder-1.5B` / `3B` only if `D > C` clears McNemar significance.

### Kill Criteria
- **$\gamma \le 0$** (increasing `K` fails to beat `K=1` / Arm `A'` after Stage C) → abandon recurrence.
- **Arm `D` ≤ Arm `C`** at matched params & FLOPs (paired McNemar, `N >= 1500`, or interventions `disable_disc`/`swap_disc` show negligible drop) → discrete registers do not add value over continuous recurrence.
- **Rank/logit collapse** (`erank` collapses or stalls while `C` keeps improving, or `rho_hat` diverges far from `1.0`) → fix estimator/regularization before scaling `N` or `D`.

---

## 9. Known Caveats & Open Follow-Ups

- **`evaluate_split` is now zero-pad length-bucketed cached eval** (exact for `chunk_size=1` and `chunk_size > 1`, eliminates left-pad chunk-boundary shift).
- **`.claude/` is now in `.gitignore`** (`formal/` is intentionally not ignored).
- **`state_supervision_loss` probe uses `h_final`**: fair across all 5 arms (`97` / `120` / `r * 97` classes); a separate diagnostic probe on `B_codes` / `U_tok` can be added if auditing discrete-only information content.
- **Do not fix unrelated pre-existing audit findings unasked** (tracked earlier: `bitwalk/harness.py:39` shell breakout, `torch.load` without `weights_only=True` in `server.py:134` + scripts, `engine.cpp:35-63` bounds checks, `unified_engine.py:47-48` device mismatch, `kv_graph.py:83,106`, `thinking_core.py:239-240` CUDA graph key).
