# BitWalk: mathematical foundations

Date: 2027-01-01. Code: `main` at `f8de17e` plus the changes listed in [the proof audit](BITWALK_PROOF_AUDIT.md).

**The question.** Can BitWalk's structured discrete state give a provable advantage for exact, robust, compositional computation over
suitably defined continuous alternatives?

**The answer.** Yes against one precise class, no in general.

- **Yes:** take any recurrence, in any number of dimensions, whose steps never stretch distances. If each step may be off by up to ε,
  two states that start D apart can be merged after D/(2ε) steps, and no decoder can tell them apart (Theorem 5). A state that is
  rounded back to an exact code each step has no such limit, as long as each disturbance stays inside its margin (Theorem 2).
- **No:** a continuous recurrence that does stretch somewhere can also hold its states forever (Theorem 6 gives the exact price). And
  every machine here can be simulated by another digital machine with the same number of state bits (Proposition 8).
- **For a trained model** nothing here is a guarantee. Theorem 4 says exactly what would have to be checked.

## 0. How to read the labels

| Label | Meaning |
|---|---|
| **PROVEN** | Proof below, about real numbers, words or automata. "Lean" means the proof was also checked by the Lean 4 proof assistant |
| **CONDITIONAL** | Proven from an assumption that is itself open |
| **FINITE-CASE VERIFIED** | Every case of a finite list was computed |
| **NUMERICALLY TESTED** | Sampled cases agree. Not a proof |
| **EMPIRICAL** | Needs a trained model and measurements |

The word "exact" has four different meanings. This document always says which one:

1. **Integer exact.** Packing bits in an `int64`. No rounding exists.
2. **Real exact.** A statement about real numbers. Floating-point code only comes close to it.
3. **Exact recovery in floating point.** The vectors are rounded, but decoding still returns the right integer.
4. **Observed recovery.** No error was seen in a sample.

The Lean file is [`formal/BitWalkFoundations.lean`](../formal/BitWalkFoundations.lean). It uses only Lean's three standard axioms and has
no `sorry`. The tests are in [`tests/test_math_foundations.py`](../tests/test_math_foundations.py). A test is never called a proof here.

## 1. Packing: integer exact

A word is T = 32 symbols c₀…c₃₁ in {0,1,2,3}. `pack_int64` returns Σ cₜ·4ᵗ modulo 2⁶⁴, read as a signed number.

**Lemma 1 (PROVEN, Lean: `pack_eq_sum`, `unpack_eq_digit`, `signed_shift_then_mask`).** Packing is a bijection between the 4³² symbol
sequences and the 2⁶⁴ words. Symbol t is bits 2t and 2t+1. The code shifts a *signed* number, which copies the sign bit into the upper
places, but masking with 3 afterwards always removes the copies, also for symbol 31, which holds bit 63.

*Proof.* These are the base-4 digits of a number below 4³² = 2⁶⁴. For the shift: bit i < 2 of the result is bit 2t+i ≤ 63 of the word, so no
copied bit is read. ∎

*Limits.* For T < 32, `encode` ignores bits 2T and up, so it is injective only on words below 4ᵀ. `pack_int64` does not check its input: a
symbol outside 0..3 spills into the next one.

## 2. The codec

Let d be even, K = d/2, ω_k = π(k+½)/K. The atom of symbol c at step t (t = 0…T−1) has phase number n = t+1+cT and consists of the K pairs
(cos nω_k, sin nω_k)/√K. The code is E(w) = T^(−½) Σₜ a(t,cₜ). Decoding D(v) picks at each step the symbol with the largest ⟨a(t,c), v⟩.

The guard in [`codec.py`](../bitwalk/codec.py) allows two cases:

- **(O)** 4T ≤ d.
- **(A)** T divides d and 4T ≤ 2d. Beyond (O) this leaves only d = 2T and d = 3T.

### Theorem 1 (codec; PROVEN over the reals)

1. **Gram matrix.** For two atoms with phase numbers n ≠ n′: the inner product is −1 if |n−n′| = d, and 0 otherwise. In case (O) all atoms are
   orthonormal. In case (A) the only opposite pairs are at the same step with |c−c′| = d/T, which is **2 for d = 2T and 3 for d = 3T**.
2. **Length and distance.** ‖E(w)‖ = 1 in both cases. If w and w′ differ at h steps, and at a of them the two symbols are opposite, then
   ‖E(w)−E(w′)‖² = (2h+2a)/T. The smallest distance is √(2/T).
3. **Recovery.** D(E(w)+η) = w for every word w and every η with ‖η‖₂ < r* = 1/√(2T). So E is injective.
4. **Sharpness, in both cases.** For every word there is an η with ‖η‖ = r* that makes a tie, and any longer one in that direction flips a symbol.
   No other decoder can promise a larger radius for all words, because r* is half the smallest distance.

For d = 256, T = 32: r* = 1/√64 = **0.125**.

*Proof.* (1) The inner product is (1/K) Σ_k cos(πΔ(k+½)/K) with Δ = n−n′ and |Δ| ≤ 4T−1 < 2d. Multiply the sum by 2 sin(πΔ/2K). It telescopes to
sin(πΔ) = 0. So it vanishes unless sin(πΔ/2K) = 0, which means d | Δ: Δ = 0 or ±d. At Δ = ±d every term is cos(±π(2k+1)) = −1. In case (O),
|Δ| < d. In case (A), T | d | Δ and |t−t′| < T force t = t′, hence |c−c′| = d/T.
(2) Terms of different steps are orthogonal. At one step the squared difference is 2 for orthogonal atoms and 4 for opposite ones.
(3) The true symbol scores T^(−½). A wrong one scores 0 or −T^(−½). Orthogonal case: the lead is T^(−½) and noise can change it by at most √2‖η‖.
Opposite case: the lead is 2T^(−½) and noise can change it by at most 2‖η‖, which allows even ‖η‖ < 1/√T.
(4) Every symbol has an orthogonal alternative c′ at its step. Use η = r*(a(t,c′)−a(t,cₜ))/√2. For the last claim: two balls of radius r > r* around two
codes at distance 2r* share a point, and a decoder gives that point only one answer. ∎

*Lean:* `gram_zero` (the sum), `score`, `decode_noise` and `encode_injective`, for any orthonormal atoms, so case (O). Case (A) and point 4 are proven on
paper only.

**Why T must divide d in the tight case.** With d = 8, T = 3 (so 4T ≤ 2d) the words (0,1,2) and (1,1,3) have the same vector. The guard refuses this size.

### Floating point

The stored table is rounded, so Theorem 1 does not apply to it as it stands. This replaces it:

**Proposition 1 (FINITE-CASE VERIFIED, d = 256, T = 32, FP32).** For **all 2⁶⁴ words**, `decode(encode(w) + η) == w` whenever ‖η‖₂ ≤ 0.1249.

*Argument.* (a) Every FP32 number is an integer times 2⁻¹⁴⁹, so the Gram matrix of the stored table is an integer matrix and is computed without error.
The smallest lead over all words needs no list of words, because the worst symbol at each other step can be chosen separately. Result: the stored
table has radius at least 0.125 − 2·10⁻⁸. (b) Standard rounding bounds, valid for any order of summation: `encode` adds an error of norm at most
130·2⁻²⁴·√32 < 4.5·10⁻⁵, adding η costs less than 10⁻⁷, and the two rounded scores cost less than 2.5·10⁻⁵ of radius. Together that is less than 10⁻⁴. ∎
*Assumptions:* IEEE rounding to nearest. Part (a) is run in the tests, part (b) is by hand.

So FP32 keeps the *recovered integer* exact, while the vector and the radius are approximate. The `135.6 dB` in `results/theorem1_snr.md` is observed recovery.

**BF16.** The cell may cast the code to BF16. That moves it by at most 2⁻⁸ ≈ 0.0039 of its length (seen: 0.0022), far inside the radius.

### Paths that stop early (`halt=True`)

Symbol 3 stops the path. Later symbols are left out and the sum is divided by √u, where u counts the steps up to and including the stop. Let Π(w) be the word
with every symbol after the first stop set to 3.

**Proposition 2 (PROVEN).** ‖E(w)‖ = 1 and D(E(w)+η) = Π(w) for ‖η‖ < 1/√(2u), which is never smaller than r*. So E is injective on the words with Π(w) = w,
and only there. *Proof.* Up to the stop, the proof of Theorem 1.3 holds with u in place of T. Everything after the stop is overwritten by 3. ∎

## 3. Exact composition

**Setting.** M = (S, Σ, δ, s₀) is a finite automaton without accepting states. W is the set of all register contents, B ⊆ W the valid ones, φ: S → B an injection,
Π: W → B a map with Π(b) = b on B. The transition T̂: B × Σ → B is defined **on valid states only**.

**A correction to the old version.** It applied T̂ to D(E(b)+η), which may lie outside B, where T̂ has no meaning. The repair must come first:

  b_{k+1} = T̂( Π(w_k), o_{k+1} ),  w_k = D(E(b_k) + η_k).

### Theorem 2 (PROVEN, Lean: `exact_composition`)

Assume **(A1)** T̂(φ(s),o) = φ(δ(s,o)) for all s and o. Assume **(A2)** every read-out returns the stored word: w_k = b_k for b_k in φ(S). By Theorem 1 it is enough that
‖η_k‖ < r* in each register. With plain integers η_k = 0. Then:

1. φ, and the list of codes of its registers, is injective on S.
2. b_k ∈ B for every k, even without (A1) and (A2).
3. One step is right: from φ(s), operation o leads to φ(δ(s,o)).
4. For every finite sequence of operations, of any length, b_n = φ(δ*(s₀, o₁…o_n)). There is no discrete error to accumulate.
5. The state takes m·64 bits with m = ⌈R/64⌉ for |S| ≤ 2^R, which is less than R+64. The time is n times the cost of one step.

*Proof.* 1: a composition of injections. 2: T̂ only has values in B. 3: w = φ(s), Π changes nothing, then (A1). 4: induction with 3.
5: only the current state is kept. ∎

**Notes.**
- The registers' codes are put side by side. The old "E^{⊗m}" is a list, not a tensor product.
- "Arbitrary length" means every finite length.
- **Valid is not correct.** Π always returns a valid state, possibly the wrong one. With v mod 97 in 7 bits, flipping the lowest bit of 3 gives 2, which is also
  valid, so no projection can notice. Without Π, some errors would at least be visible as invalid states. Π hides them.
- The memory bound belongs to this abstract machine. The implemented cell inside Qwen keeps all earlier tokens as attention memory: Θ(n) memory and Θ(n²) time.

## 4. What the neural cell really computes

From [`unified_cell.py`](../bitwalk/unified_cell.py) and [`unified_kernels.py`](../bitwalk/unified_kernels.py). Both files were being edited by someone else during this work. The table also holds for the version of 15:48 on 2027-01-01, which adds
a cache and an optional learned vector per loop number (off by default; if on, the loop number joins the context κ of section 6). N is RMSNorm. At one position, in one loop:

| Step | Formula | Type |
|---|---|---|
| Memory | M = W_M N(H̃) + W_M0 N(H₀) | model type, often BF16 |
| Read the registers | V = √d·E(B), cast to the model type; u_d = W_r V + E_reg + Att_causal(·, M) | FP32, then BF16 |
| Continuous slots | u_c = C + E_slot + Att_causal(·, M) | BF16 |
| Transition | s = block_disc(u_d, reading u_c) | BF16 |
| Logits | **z = 3·(W_q N_q(s) + b_q)**, 64 per register | FP32 |
| Quantizer | **Q(z): bit i = 1 if z_i > 0**, Σ bitᵢ·2ⁱ | FP32 to int64 |
| Repair | B′ = Π(Q(z)). Default: Π does nothing and every `int64` is valid | int64 |
| Slots | C′ = N(C + σ(g)(s_c − C)) | |
| Write | H′ = H̃ + tanh(g_out)·Att(H̃, [E(B′), C′]) | |

Facts that matter for any guarantee:

- **The codec's radius plays no part in this loop.** `decode` is never called in it. Registers travel as integers. The quantity that decides whether a bit is right is
  the logit margin. The radius 0.125 would matter only if the vector itself were the stored state.
- B′ depends on the whole **context**: H̃, H₀, C, the memory of earlier positions, and the old B. It is not a function of (B, operation).
- C and H are not repaired by the quantizer. Errors in them can persist and later push a logit over zero.
- The gradient through Q is a stand-in (sigmoid slope). The true derivative is 0 wherever no logit is 0. `estimate_cell_spectral_norm` uses the stand-in and only the
  inputs H̃ and C, so it describes training signals, not error growth, and certifies nothing.
- The logged `z_min_margin` is an average over positions. One bit at margin 0 does not show in it.
- `z > 0` maps 0, −0 and NaN to bit 0. A cell full of NaN silently returns code 0.

## 5. Margins

### Theorem 3 (sign quantizer; PROVEN, Lean: `sign_margin`)

Let μ(z) = min_j |z_j|. If |η_j| < μ(z) for all j, then Q(z+η) = Q(z).

*Exact condition per bit:* a positive logit keeps its bit if and only if η_j > −z_j. A logit ≤ 0 keeps it if and only if η_j ≤ −z_j. So the bound is sharp, and it is empty if some
z_j = 0. The factor 3 changes no bit. It scales the margin and the noise alike, so a margin means something only next to the size of the disturbance. ∎

### Lemma 2 (RMSNorm; PROVEN)

N(x) = γ ⊙ x/r with r = √(‖x‖²/d + ε). Then J = (1/r)·diag(γ)·(I − xxᵀ/(d r²)), and

  ‖J‖₂ ≤ ‖γ‖∞ / r ≤ **‖γ‖∞ / √ε**.

The second bound is reached at x = 0, so it is the exact global Lipschitz constant.

*Proof.* ∂r/∂x = xᵀ/(d r) gives J. The symmetric matrix in brackets has eigenvalue 1 on the d−1 directions orthogonal to x, and 1 − ‖x‖²/(d r²) = ε/r² ∈ (0,1]
along x. So its norm is at most 1. Since r ≥ √ε the second bound follows, and at x = 0, J = diag(γ)/√ε. The mean value inequality turns the supremum of ‖J‖ into the Lipschitz constant. ∎

So the slope grows like √d/‖x‖ only while ‖x‖ is well above √(dε), then levels off. It never diverges. With ε = 10⁻⁶ the ceiling is 1000·‖γ‖∞: finite but large. The code computes N in FP32
even for BF16 input. Entries beyond about 1.8·10¹⁹ would overflow when squared.

### Corollary 1 (from the state to the code; PROVEN over the reals)

Let w_j be the rows of W_q, and take ρ ≥ 0. On the ball of radius ρ around s every logit has slope at most

  L(s,ρ) = 3·max_j‖w_j‖₂·‖γ_q‖∞ / √( max(‖s‖−ρ, 0)²/d + ε ).

If L(s,ρ)·ρ < μ(z(s)), then no change of s by up to ρ changes the code. With rounding, subtract an upper bound on the rounding error of z from μ first. The slope must hold on the **whole ball**.
The slope at s alone is not a certificate. This applies to the real read-out layer, since it is only N_q, a linear map and a sign.

Going further back, through attention and the MLP, a finite Lipschitz constant exists too: the inputs of both are normalized and hence bounded, and there dot-product attention is Lipschitz, although it is not on
unbounded inputs (Kim, Papamakarios and Mnih, 2021). But the constant built by multiplying layer bounds contains factors up to 1/√ε and is far too large to certify anything here. I did not compute one.

## 6. The neural bridge

Write one loop as b′ = F(b, κ), where the context κ collects everything else the cell sees (H̃, H₀, C, earlier positions). For each operation o let 𝒦(o) be the set of contexts that can occur
when o is the operation to apply.

### Theorem 4 (bridge; PROVEN, Lean: `bridge`)

Assume:

- **(B1) start:** b₀ = φ(s₀).
- **(B2) right operation:** at step k the context lies in 𝒦(o_k). This must hold for the contexts the recurrence itself creates, not just for those in the training data.
- **(B3) right transition:** F(φ(s), κ) = φ(δ(s,o)) for all s, o and **all** κ ∈ 𝒦(o).

Then b_n = φ(δ*(s₀, o₁…o_n)) for every finite n.

**What gives (B3).** It is enough that for each (s,o) there is a reference context where the 64m logits have the right signs with margin μ(s,o), and that over 𝒦(o), rounding included, no logit moves by μ(s,o) or more.
That is Theorem 3, used once for each pair.

*Proof.* Induction: if b_k = φ(s_k), then (B2) and (B3) give b_{k+1} = φ(δ(s_k,o_{k+1})). ∎

The conclusion needs every assumption. In particular, one-step accuracy measured on samples gives neither (B2) nor (B3).

### Which parts can be checked, and how

| Part | Analytic | By construction | By exhausting cases | Empirical only |
|---|---|---|---|---|
| Quantizer keeps the bits inside its margin | yes | | | |
| (B3) if F depends on (b,o) alone | | yes | **yes: 97 × 4 = 388 pairs** | |
| (B3) for the trained hybrid cell | | | no: C and H are continuous | yes, unless bounds over all of 𝒦(o) are found |
| (B2) reading the operation from a prompt | | | no | yes |

**The context set is at least bounded.** C′ is an RMSNorm output, so each slot has length at most √d_w·‖γ_C‖∞ after the first loop, and M is bounded for the same reason, whatever the prompt length. So proving (B3)
for a trained cell is a finite, well-posed certification problem. It is not solved here.

### Proposition 3 (the real cell class can do it; FINITE-CASE VERIFIED)

There are weights for the unmodified `UnifiedBitWalkCell` at its default size (4 registers, 4 slots, width 256) such that one call computes v → v+3, 2v+1, v−5 or 3v mod 97, whichever the input names, for **all 388 pairs**, with
every logit at least 11.9 from zero (FP32, CPU). Since those weights cut the paths from C and H₀ with zeros, the next code depends on (b,o) only, (B3) holds, and Theorem 4 covers every finite length.

*The weights are written by hand* in `_hand_built_cell`: seven channels hold the bits of v, two hold the operation, and 388 of the 512 MLP units each recognise one pair. 1000 steps in a row were also run.

*What this does not show:* that training finds such weights; that a prompt is read correctly (the operation is handed over as a one-hot vector, one per call, and attention sees one position); anything about language.
It is a lookup table. The experiment in `bench_unified_cell.py` is also different in kind: at `f8de17e` it runs 1, 2 or 4 loops for programs of up to 8 operations, so "one loop = one operation" is not even the
trained setting. There the state would need to include which operation comes next.

## 7. Error growth in continuous recurrences

**The old claim was false.** It said that with Jacobian norm ≥ 1, an error of ε per step grows to εT. Counterexample: e_{k+1} = −e_k + ε starting at 0 has slope of size exactly 1 and stays in {0, ε} forever (Lean: `no_growth`). A large norm
only says that *some* direction is stretched.

What is true, for steps x_{k+1} = f_k(x_k) + noise of size at most ε, compared with the noise-free path:

| Assumption on every step | Result | Kind |
|---|---|---|
| ‖f(x)−f(y)‖ ≤ L‖x−y‖ | error ≤ ε(1+L+…+L^{n−1}) | upper bound, always (Lean: `error_upper`) |
| the same with L < 1 | error ≤ ε/(1−L) for all n | bounded forever |
| ‖f(x)−f(y)‖ ≥ σ‖x−y‖ with σ ≥ 1, **and** noise chosen along the current error | error ≥ ε(1+σ+…+σ^{n−1}) | lower bound, worst-case noise |
| linear, distance-preserving, independent zero-mean noise with E‖n‖² = ε² | root-mean-square error = ε√n | not εn |

*Proof of the third row.* Choose the noise along f(x)−f(y). Lengths then add: e_{k+1} ≥ σe_k + ε. ∎ For a linear f, σ is the smallest singular value, so **all** of them must be at least 1, not just the largest.

### Theorem 5 (merging; PROVEN, Lean: `merge`)

Let every f_k satisfy ‖f_k(x)−f_k(y)‖ ≤ ‖x−y‖, in any normed space. Let x and y be two starting states with ‖x−y‖ = D. For every n ≥ D/(2ε) there are two noise sequences, each of size at most ε per step, after which both paths are at the
**same point**. So no decoder can tell which state it started from.

*Proof.* Push both points toward each other. If they are at most 2ε(n+1) apart, then so are their images, and moving each by 1/(2(n+1)) of the gap costs at most ε and leaves at most 2εn. Repeat. ∎

This is the correct form of the old "drift" claim, and the condition is the opposite one: slope **at most** 1. Examples of such steps: orthogonal RNNs, plain running sums, contractions. The noise is worst-case. The theorem
says nothing about random noise.

### Theorem 6 (the price of holding a state forever; PROVEN, Lean: `must_expand`)

Let f act on a normed space and let regions A_s, one for each s ∈ S (at least two), be pairwise disjoint. Suppose that from any point of A_s, one step of f followed by any noise of size ≤ ε lands in A_{δ(s)}, where δ is injective.
Let D be the smallest distance (infimum) between two regions. Then D > 0, and the Lipschitz constant of f satisfies

  **L ≥ 1 + 2ε/D.**

*Proof.* Take x ∈ A_s and y ∈ A_{s′}. If f(x) and f(y) were within 2ε, noise could bring both to one point of two disjoint regions. So they are further apart, and noise can bring them 2ε closer while they stay in different regions, hence at least D apart. So
D + 2ε ≤ ‖f(x)−f(y)‖ ≤ L‖x−y‖. Take the infimum over x, y, s, s′: D + 2ε ≤ L·D. ∎ *(Lean checks the inequality D + 2ε ≤ L‖x−y‖ for every pair. The last step, the infimum, is on paper.)*

**The bound is sharp, and a continuous map reaches it.** f(x) = clip(x/(1−ε), −1, 1) holds one bit forever for any ε < 1, with regions ±[1−ε, 1+ε], D = 2(1−ε) and L = 1/(1−ε) = 1 + 2ε/D.

This settles the comparison. What protects a state is stretching between the regions and squeezing inside them. Rounding to a code is the extreme case: an unlimited slope at the boundary, slope 0 elsewhere. It is not the only case, and continuous networks can
learn it. The idea is not new: that networks with bounded noise can hold finitely many states was studied by Casey (1996) and by Maass and Orponen (1996, 1998).
I have not checked whether this exact inequality appears in the literature, so I claim no novelty.

**Proposition 4 (noise limits capacity; PROVEN).** If in Theorem 6 the space has dimension m, S is finite and all regions lie in a ball of radius ρ, then log₂|S| ≤ m·log₂(ρ/ε).
*Proof.* The |S| balls of radius ε around f(x_s) lie in different regions, so they are disjoint and inside the large ball. Compare volumes. ∎ So real-valued states do not have unlimited capacity either once noise is counted.

## 8. Comparisons that hold, with their models

**Proposition 5 (state bits; PROVEN).** Model: a deterministic machine reads the input once, and everything it keeps fits in R′ bits. Task: after the input, name the state of an automaton with 2^R states that are all reachable. If the target state is uniform, the
success rate is at most 2^{R′−R}. *Proof.* R′ bits give at most 2^{R′} different answers. ∎
This separates fewer bits from more bits. It does **not** separate discrete from continuous: four BF16 numbers also have 64 bits. It does not apply to a model that may reread its input.

**Proposition 6 (keeping the history; PROVEN, but about algorithms).** Storing n input symbols takes n·log₂|Σ| bits, and full attention over them takes Θ(n²) pair scores. Theorem 2's machine takes a constant number of state bits and n steps. This compares two
*algorithms*. The task itself does not need the history, and an RNN, a state-space model or a chain of thought with a fixed window that rewrites the state each step has the same scaling as BitWalk. The implemented Qwen hybrid is on the history side.

**Proposition 7 (constant depth; CONDITIONAL on TC⁰ ≠ NC¹).** Model: Transformers with a fixed number of layers, size polynomial in n, O(log n)-bit numbers, no recurrence over n. They lie in uniform TC⁰ (Merrill and Sabharwal, 2023). The word problem of the group S₅
is complete for NC¹ (Barrington, 1989). So if TC⁰ ≠ NC¹ they cannot solve it for all n, while a machine that makes one step per symbol can. Limits:
- The cause is the number of sequential steps, not discreteness. A continuous recurrence with n steps does it as well.
- **BitWalk with a fixed number of loops K has constant depth too**, so the same limit applies to the implemented model.
- It is a statement about n → ∞. It says nothing about programs of at most 8 operations, on S₅ or anything else.
- It says nothing about the mod-97 benchmark. Its four operations are invertible affine maps and generate a *solvable* group of 97·48 = 4656 elements. Solvable automata have constant-depth Transformer solutions (Liu et al., 2023, Theorem 2).

**Proposition 8 (no advantage over digital machines; PROVEN).** Every deterministic machine with R state bits and a computable transition is simulated step by step by any other that has R state bits and the same transition table. In particular a word-RAM program does all of Theorem 2.
A Transformer, RNN or state-space model run on a computer is also a finite-state machine at fixed size and precision. So no statement of the form "BitWalk can compute what no continuous architecture can" is true at equal bits and equal steps. ∎

## 9. Summary of the comparison

| Aspect | Structured `int64` state | Continuous state | Who wins, provably |
|---|---|---|---|
| Capacity | 64 bits per word | as many bits as its number format, fewer with noise (Prop. 4) | nobody at equal bits |
| Injectivity | every word is a distinct state | depends on the map | tie: both can be injective |
| Noise inside the margin | removed in full each step | slope ≤ 1: accumulates in the worst case. Slope > 1 in the right place: also removed | BitWalk over slope ≤ 1 only |
| Noise beyond the margin | a wrong, perfectly valid-looking state | a gradual error | neither |
| Memory and time per step | constant | constant for a recurrence | tie |
| Simulation by a digital machine | yes | yes, at finite precision | tie |
| What it costs | no true gradient, hard boundaries | none of these | continuous |

**Strongest true statement.** *A recurrence with a correct transition that rounds its state to a code with margin greater than ε at every step computes every finite composition exactly, under every disturbance of size ε. On a task that must remember which of two states it
started from, no recurrence whose steps never stretch distances can do so beyond D/(2ε) steps. Any recurrence that holds the states of a reversible operation forever has a Lipschitz constant of at least 1 + 2ε/D.*

Two conditions on reading it. The integer in memory is assumed to be stored without error, as on any computer; the noise is in what the network computes between two roundings. And "margin" is a property of a given cell, which training may or may not produce.

## 10. What remains open

1. Whether training finds a transition that satisfies (B2) and (B3) on any task. **EMPIRICAL.**
2. A useful bound on the logits over all contexts of a trained hybrid cell. Interval or Lipschitz methods could be tried. Not done.
3. Case (A) of Theorem 1, sharpness, Lemma 2 and the rounding argument in Proposition 1 are proven on paper, not in Lean.
4. The rounding argument assumes IEEE arithmetic. The Triton kernels are compared with the plain code on sample inputs only.
5. Whether random rather than worst-case noise gives a comparable separation.

## References

- D. A. Barrington, *Bounded-width polynomial-size branching programs recognize exactly those languages in NC¹*, JCSS 38, 1989.
- M. Casey, *The dynamics of discrete-time computation, with application to recurrent neural networks and finite state machine extraction*, Neural Computation 8, 1996.
- W. Maass, P. Orponen, [*On the effect of analog noise in discrete-time analog computations*](https://papers.neurips.cc/paper_files/paper/1996/hash/33ceb07bf4eeb3da587e268d663aba1a-Abstract.html), NIPS 1996; Neural Computation 10, 1998.
- H. Kim, G. Papamakarios, A. Mnih, [*The Lipschitz constant of self-attention*](https://arxiv.org/abs/2006.04710), ICML 2021.
- W. Merrill, A. Sabharwal, [*The parallelism tradeoff: limitations of log-precision Transformers*](https://arxiv.org/abs/2207.00729), TACL 11, 2023.
- B. Liu, J. T. Ash, S. Goel, A. Krishnamurthy, C. Zhang, [*Transformers learn shortcuts to automata*](https://arxiv.org/abs/2210.10749), ICLR 2023.

I checked what the linked papers state through their abstracts and search summaries, not by reading them in full. Barrington and Casey are cited from general knowledge.
