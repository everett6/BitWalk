# BitWalk proof audit

Date: 2027-01-01. Audited: commit `f8de17e` on `main`. The corrected mathematics is in [BITWALK_MATHEMATICAL_FOUNDATIONS.md](BITWALK_MATHEMATICAL_FOUNDATIONS.md),
called **MF** here. Labels are defined there. "Lean" means checked by [`formal/BitWalkFoundations.lean`](../formal/BitWalkFoundations.lean).

## 1. Claims of the exact-composition document

| # | Original claim | Result | Correction | Status now | Where |
|---|---|---|---|---|---|
| 1 | Packing 32 symbols into an `int64` is reversible | Right, also for bit 63 | Only for symbols 0..3, which are not checked | **PROVEN**, Lean | `codec.py` `pack_int64` |
| 2 | Gram matrix of the atoms | Right | | **PROVEN**, sum in Lean | `codec.py` `atoms` |
| 3 | Injective, decoding exact | Right over the reals | For the rounded FP32 table, recovery for all 2⁶⁴ words holds up to noise 0.1249 | **PROVEN**; FP32: **FINITE-CASE VERIFIED** plus a rounding bound by hand | `encode`, `decode` |
| 4 | Radius 1/√(2T) = 0.125, sharp if 4T ≤ d | Right | Also sharp in the relaxed case, and no decoder can do better. Unit length also holds there | **PROVEN** | MF Theorem 1 |
| 5 | Theorem 2 applies T̂ to D(E(b)+η) | **Ill-defined**: that word can lie outside the valid set, where T̂ has no value | Repair first, then make the transition | **PROVEN** as corrected, Lean | MF Theorem 2 |
| 6 | Valid-state invariant | Right | Valid does not mean correct, and repair can hide an error | **PROVEN** | `_project_valid` |
| 7 | Exact composition for any length, no error accumulates | Right under (A1) and (A2) | Any *finite* length. Concerns the abstract machine | **PROVEN**, Lean | MF Theorem 2 |
| 8 | (A2) with r* describes the neural cell | **FALSE** for the implementation: the cell never calls `decode` | The logit margin is what counts | corrected | `_quantize`, `forward` |
| 9 | "Exhaustively verified" by 10,000 random steps | **FALSE** wording: a random run is not exhaustive | All 388 pairs are now checked, in the real cell class with weights written by hand | **FINITE-CASE VERIFIED** | `_hand_built_cell` in the tests |
| 10 | Jacobian norm ≥ 1 makes errors grow to εT, "unconditional" | **FALSE**. Counterexample e → −e+ε | For slope ≤ 1, worst-case noise merges two states after D/(2ε) steps. Holding states forever needs L ≥ 1+2ε/D | **PROVEN**, Lean | MF Theorems 5, 6 |
| 11 | Precision Ω(log T) is required | Not shown: only under worst-case rounding and no squeezing | Removed | **UNPROVEN** | |
| 12 | Fewer than R bits fail | Right for a one-pass machine | Does not separate discrete from continuous | **PROVEN** | MF Prop. 5 |
| 13 | History models need Ω(T) memory and Ω(T²) time, "unconditional" | True of one algorithm, not of the task | Recurrent models and fixed-window chains of thought tie with BitWalk. The implemented hybrid itself keeps the history | **PROVEN** for that algorithm | MF Prop. 6 |
| 14 | Constant-depth Transformers cannot solve S₅ | Right if TC⁰ ≠ NC¹ | Also applies to BitWalk at fixed K. Does not apply to mod 97 | **CONDITIONAL** | MF Prop. 7 |
| 15 | 128 BF16 values against 2⁶⁴ | Arithmetic right, comparison unfair (16 bits against 64) | At equal bits the capacities are equal | corrected | |

## 2. Claims of the architecture document

| # | Original claim | Result | Correction | Status now |
|---|---|---|---|---|
| 16 | Theorem 1 (finite, well-defined) under 4T ≤ 2d | Condition incomplete | T must divide d in the relaxed case. Holds over the reals; floats can overflow | **PROVEN** over the reals |
| 17 | Theorem 3 (no position sees later ones) | Right for the states | `p_halt` averages over the whole sequence, so it must not steer per-position output in training | **PROVEN** for H, C, B; **NUMERICALLY TESTED** in code |
| 18 | RMSNorm's Jacobian is O(1/‖x‖) near zero, "exploding" | **FALSE** near zero | It levels off at ‖γ‖∞/√ε = 1000‖γ‖∞ | **PROVEN** |
| 19 | The inner matrix has eigenvalues in [0,1] "when ε → 0" | Imprecise | They are 1 and ε/r², for every ε > 0 | **PROVEN** |
| 20 | RMSNorm fixes the norm at √d‖γ‖∞ | Should be ≤ | Corrected | **PROVEN** |
| 21 | ε = 10⁻⁶ underflows in BF16 | **FALSE**: BF16 has FP32's range | The problem is 8-bit precision | corrected |
| 22 | Contraction rules out orbits | Only if the same map is used at every step | Added | **PROVEN** in that case |
| 23 | Sign quantizer margin | Right | Exact per-bit condition added. 0 and NaN give bit 0 | **PROVEN**, Lean |
| 24 | STE path factors 0.25ᴷ, "vanish identically" | Example values only | Ignores the factor 3 and the weights. Small, never exactly zero | illustration |
| 25 | This is "mathematically why" a continuous stream is needed | Not a proof | A design motivation | **UNPROVEN** |
| 26 | Theorem 4 (composition) | Right, but assumes the step depends on (B, o) only | Must hold in every context that occurs | **PROVEN**, Lean (`bridge`) |
| 27 | 99.9% per step gives 97.2% after 28 | Only for independent steps | In general at least 1 − Kp | **CONDITIONAL** |
| 28 | Theorem 6: pruning is safe *only if* one of three conditions holds | "Only if" was never proven and is false | "If" | **PROVEN** as corrected |
| 29 | A learned value head admits no upper bound | **FALSE**: with bounded rewards a constant is one | It has no *known* bound without an error proof | corrected |
| 30 | Appendix A: opposite atoms only at \|c−c′\| = 2 | **FALSE** for d = 3T, e.g. 96/32: it is 3 | d/T | **PROVEN** |
| 31 | Appendix B.2: gradient of `bit_usage_loss` for D = 256 | Does not describe the code: each register is a separate row, D is always 64 | The loss cannot see that two registers are copies of each other. Dropped term restored | **PROVEN**, **NUMERICALLY TESTED** |
| 32 | B.2 "algebraically explains" the low rank | Interpretation | Possible explanation | **UNPROVEN** |
| 33 | Counterexample 4: non-deterministic in BF16 | The tie is real, but scores are FP32 | Corrected | **PROVEN** |

## 3. Claims of the LLM research document

| # | Original claim | Result | Status now |
|---|---|---|---|
| 34 | Convergence "requires" spectral radius < 1, equated with Lipschitz < 1 | Two different conditions. Lipschitz < 1 is sufficient for a global fixed point. Corrected | **PROVEN** (Banach) |
| 35 | ‖c′−c‖ ≤ β‖c‖ keeps norms from exploding | **FALSE** alone: allows (1+β)ᵀ. The normalization does it. Corrected | corrected |
| 36 | Margin ratio must stay positive | Too weak: the margin must exceed the disturbance. Corrected | **PROVEN** |
| 37 | 100% recovery at 135.6 dB | Matches `results/theorem1_snr.md`, a sample | **NUMERICALLY TESTED** |
| 38 | Scores on deduction, sums, GSM8K and the semantic codec | Experiments, not re-run. They support no theorem | **EMPIRICAL** |
| 39 | Results quoted from other papers | Only those cited in MF were looked up | not audited |

## 4. Findings in the code

| Finding | Evidence | Action |
|---|---|---|
| With `halt=True`, registers were read with `encode` (drops what follows the stop) but written with `encode_bits` (kept it). The same code gave two vectors up to 1.28 apart, each of length 1 | `test_halt_codec_reads_and_writes_the_same_vector` failed before the fix | **Fixed** in `encode_bits`. Nothing changes for `halt=False`. No script passes bits to a codec with `halt=True`, so no earlier result is affected |
| `estimate_cell_spectral_norm` uses the quantizer's stand-in slope | reading the code | Docstring now says so |
| `z_min_margin` is a mean, so it is no worst case | `test_logged_margin_is_a_mean_and_not_a_guarantee` | Documented, not changed: renaming would break logs |
| NaN logits silently give code 0 | `test_sign_quantizer_at_zero_and_nan` | Documented, not changed |
| No projection by default: residues 97 to 127 and all unused bits are legal states | `_project_valid` | Documented |
| `bit_usage_loss` is blind across registers | 4 identical registers score 0.0005, 4 different ones 0.0001, where 1 is worst | Documented. The function belongs to earlier experiments |

## 5. The three review passes

**Pass 1, mathematics.** Every proof was rederived. Found: claims 5, 10, 28, 29, 30 above; the slope in MF Corollary 1 must hold on the whole ball, not at one point; Theorem 5 needs slope at most 1, the opposite of the old condition.

**Pass 2, code against definitions.** Checked: bit order, bit 63, FP32 and BF16 boundaries, the stop symbol, masks (existing tests), what the recurrence carries. Found: claims 8 and 31, the stop-symbol bug, and that my first
certificate of the FP32 table silently cut off numbers below 2⁻⁶⁰. It now uses 2⁻¹⁴⁹, where every FP32 number is an integer.

**Pass 3, hostile reviewer.** Objections and answers:

- *"This is a word-RAM program in disguise."* Yes. MF Proposition 8 says so.
- *"Your noise never touches the integer."* Right, and it is stated. Inside the stored vector, the same theorem needs noise below 0.125.
- *"Your hand-built cell is a lookup table."* Yes. It shows that the class contains an exact machine, nothing about learning.
- *"A tanh network can latch too."* Yes. MF Theorem 6 gives the price and a continuous map that reaches it.
- *"Worst-case noise is unrealistic."* Partly. The separation is proven for worst-case noise only, and that is listed as open.
- *"Is any of this new?"* Not claimed. Robust state-holding in noisy recurrent networks has been studied since at least 1996.
