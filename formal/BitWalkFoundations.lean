import Mathlib

/-!
Machine-checked core of `docs/BITWALK_MATHEMATICAL_FOUNDATIONS.md`.

These are statements about real numbers, 64-bit words and finite automata. Nothing here is about a trained network or about
floating-point arithmetic. Check it with `formal/check.sh`.
-/

open scoped BigOperators

namespace BitWalk

/-! ## 1. Packing -/

/-- 32 two-bit symbols are the base-4 digits of exactly one number below `2 ^ 64`: `pack c = ∑ t, c t * 4 ^ t`. -/
def pack : (Fin 32 → Fin 4) ≃ Fin (2 ^ 64) :=
  finFunctionFinEquiv.trans (finCongr (by norm_num))

theorem pack_eq_sum (c : Fin 32 → Fin 4) : (pack c : ℕ) = ∑ t, (c t : ℕ) * 4 ^ (t : ℕ) := by
  simpa [pack] using finFunctionFinEquiv_apply c

/-- Unpacking is shift and mask: digit `t` of `w` is `w / 4 ^ t % 4`. -/
theorem unpack_eq_digit (w : Fin (2 ^ 64)) (t : Fin 32) : ((pack.symm w) t : ℕ) = (w : ℕ) / 4 ^ (t : ℕ) % 4 := by
  simp [pack, finFunctionFinEquiv]

/-- The code shifts a *signed* int64. Sign extension cannot reach a symbol, not even the one that holds bit 63. -/
theorem signed_shift_then_mask (w : BitVec 64) (t : Fin 32) :
    (w.sshiftRight (2 * t)) &&& 3#64 = (w >>> (2 * (t : ℕ))) &&& 3#64 := by
  ext i hi
  have ht := t.isLt
  by_cases h : i < 2
  · have h1 : 2 * (t : ℕ) + i < 64 := by omega
    simp [BitVec.getElem_sshiftRight, h1]
  · have h3 : (3#64)[i] = false := by interval_cases i <;> simp_all
    simp only [BitVec.getElem_and, h3, Bool.and_false]

/-! ## 2. Codec geometry, for any orthonormal atoms -/

section Codec
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {T : ℕ}
open scoped RealInnerProductSpace

/-- `E(w) = 1/√T ∑ₜ a (t, wₜ)` -/
noncomputable def encode (a : Fin T × Fin 4 → E) (w : Fin T → Fin 4) : E :=
  (1 / Real.sqrt T) • ∑ t, a (t, w t)

theorem score {a : Fin T × Fin 4 → E} (ha : Orthonormal ℝ a) (w : Fin T → Fin 4) (t : Fin T) (c : Fin 4) :
    ⟪a (t, c), encode a w⟫ = if c = w t then 1 / Real.sqrt T else 0 := by
  have h : ∀ x, ⟪a (t, c), a (x, w x)⟫ = if t = x ∧ c = w x then (1 : ℝ) else 0 := by
    intro x
    rw [orthonormal_iff_ite.1 ha]
    simp [Prod.ext_iff]
  simp only [encode, inner_smul_right, inner_sum, h]
  by_cases hc : c = w t
  · subst hc
    rw [Finset.sum_eq_single t] <;> simp +contextual [eq_comm]
  · rw [Finset.sum_eq_zero]
    · simp [hc]
    · intro x _
      rw [ite_eq_right]
      rintro ⟨rfl, h⟩
      exact hc h

/-- Theorem 1.3: below `1/√(2T)` every true symbol still scores strictly highest. -/
theorem decode_noise {a : Fin T × Fin 4 → E} (ha : Orthonormal ℝ a) (w : Fin T → Fin 4) (η : E)
    (hη : Real.sqrt 2 * ‖η‖ < 1 / Real.sqrt T) (t : Fin T) (c : Fin 4) (hc : c ≠ w t) :
    ⟪a (t, c), encode a w + η⟫ < ⟪a (t, w t), encode a w + η⟫ := by
  have hd : ‖a (t, c) - a (t, w t)‖ = Real.sqrt 2 := by
    have h0 : ⟪a (t, c), a (t, w t)⟫ = 0 := by
      rw [orthonormal_iff_ite.1 ha]
      simp [hc]
    have h := norm_sub_sq_real (a (t, c)) (a (t, w t))
    rw [h0, ha.1, ha.1] at h
    rw [← Real.sqrt_sq (norm_nonneg _), h]
    norm_num
  have h1 := real_inner_le_norm (a (t, c) - a (t, w t)) η
  rw [hd, inner_sub_left] at h1
  rw [inner_add_right, inner_add_right, score ha, score ha]
  simp only [hc, ite_false, ite_true]
  linarith

/-- The code is injective. -/
theorem encode_injective {a : Fin T × Fin 4 → E} (ha : Orthonormal ℝ a) : Function.Injective (encode a) := by
  intro w w' h
  funext t
  by_contra hne
  have h1 := score ha w t (w t)
  have h2 := score ha w' t (w t)
  rw [h, h2] at h1
  have hT : (0 : ℝ) < T := by exact_mod_cast (Fin.pos t)
  have : 0 < 1 / Real.sqrt T := by positivity
  simp [hne] at h1
  have := Real.sqrt_pos.2 hT
  exact absurd h1 (by positivity)

/-- The sum behind the Gram matrix: `2 sin h · ∑ₖ cos((2k+1)h) = sin(2Kh)`. -/
theorem dirichlet (h : ℝ) (K : ℕ) : 2 * Real.sin h * ∑ k ∈ Finset.range K, Real.cos ((2 * k + 1) * h) = Real.sin (2 * K * h) := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, mul_add, ih]
    have e1 : Real.sin (2 * (n : ℝ) * h) = Real.sin ((2 * n + 1) * h - h) := by ring_nf
    have e2 : Real.sin (2 * ((n + 1 : ℕ) : ℝ) * h) = Real.sin ((2 * n + 1) * h + h) := by push_cast; ring_nf
    rw [e1, e2, Real.sin_sub, Real.sin_add]
    ring

/-- Atoms whose offsets differ by `m`, not a multiple of `2K = d`, are orthogonal. -/
theorem gram_zero (K : ℕ) (hK : 0 < K) (m : ℤ) (hm : ¬ (2 * K : ℤ) ∣ m) :
    ∑ k ∈ Finset.range K, Real.cos (Real.pi * m * (k + 1 / 2) / K) = 0 := by
  have hK' : (K : ℝ) ≠ 0 := by positivity
  have hs : Real.sin (Real.pi * m / (2 * K)) ≠ 0 := by
    intro h0
    obtain ⟨n, hn⟩ := Real.sin_eq_zero_iff.1 h0
    apply hm
    refine ⟨n, ?_⟩
    have : (m : ℝ) = 2 * K * n := by
      field_simp at hn
      linarith
    exact_mod_cast this
  have h := dirichlet (Real.pi * m / (2 * K)) K
  have e : 2 * (K : ℝ) * (Real.pi * m / (2 * K)) = m * Real.pi := by field_simp
  rw [e, Real.sin_int_mul_pi] at h
  have h2 := (mul_eq_zero.1 h).resolve_left (by simpa using hs)
  rw [← h2]
  refine Finset.sum_congr rfl fun k _ => ?_
  congr 1
  field_simp
end Codec

/-! ## 3. Valid states and exact composition -/

section Composition
variable {S O W X : Type*}

/-- One step: read out a word that may be invalid, repair it, then make the transition, which is defined on valid states only. -/
def step (B : Set W) (P : W → B) (That : B → O → B) (w : W) (o : O) : B := That (P w) o

/-- Exact composition over any finite number of steps. `read k b` is the word that step `k` reads out of state `b`. -/
theorem exact_composition (B : Set W) (P : W → B) (hP : ∀ b : B, P b = b) (That : B → O → B) (δ : S → O → S) (φ : S → B)
    (commute : ∀ s o, That (φ s) o = φ (δ s o)) (read : ℕ → B → W) (erased : ∀ k s, read k (φ s) = φ s) (s₀ : S) (ops : ℕ → O)
    (b : ℕ → B) (h0 : b 0 = φ s₀) (hb : ∀ k, b (k + 1) = step B P That (read k (b k)) (ops k))
    (s : ℕ → S) (hs0 : s 0 = s₀) (hs : ∀ k, s (k + 1) = δ (s k) (ops k)) : ∀ k, b k = φ (s k) := by
  intro k
  induction k with
  | zero => rw [h0, hs0]
  | succ n ih => rw [hb, ih, step, erased, hP, commute, hs]

/-- The bridge: a cell `F` that also sees a context. `K o` holds every context that can occur while `o` is the operation. -/
theorem bridge (F : W → X → W) (δ : S → O → S) (φ : S → W) (K : O → Set X)
    (correct : ∀ s o, ∀ x ∈ K o, F (φ s) x = φ (δ s o)) (s₀ : S) (ops : ℕ → O) (ctx : ℕ → X) (extract : ∀ k, ctx k ∈ K (ops k))
    (b : ℕ → W) (h0 : b 0 = φ s₀) (hb : ∀ k, b (k + 1) = F (b k) (ctx k))
    (s : ℕ → S) (hs0 : s 0 = s₀) (hs : ∀ k, s (k + 1) = δ (s k) (ops k)) : ∀ k, b k = φ (s k) := by
  intro k
  induction k with
  | zero => rw [h0, hs0]
  | succ n ih => rw [hb, ih, correct _ _ _ (extract n), hs]
end Composition

/-! ## 4. The sign quantizer -/

/-- Logit noise below the distance to zero never changes a bit. Bit = 1 exactly if the logit is above 0, as in the code. -/
theorem sign_margin {ι : Type*} (z η : ι → ℝ) (μ : ℝ) (hμ : ∀ j, μ ≤ |z j|) (hη : ∀ j, |η j| < μ) (j : ι) :
    0 < z j + η j ↔ 0 < z j := by
  have h1 := hμ j
  have h2 := abs_lt.1 (hη j)
  constructor <;> intro h
  · by_contra hz
    rw [abs_of_nonpos (not_lt.1 hz)] at h1
    linarith [h2.2]
  · rw [abs_of_pos h] at h1
    linarith [h2.1]

/-! ## 5. What perpetual noise tolerance costs -/

section Lipschitz
variable {S E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Any recurrence `f` that keeps the states of a reversible operation `δ` apart forever under every disturbance of size `ε` must
stretch somewhere: its Lipschitz constant is at least `1 + 2ε/D`, where `D` is the gap between the state regions. -/
theorem must_expand (A : S → Set E) (f : E → E) (δ : S → S) (hδ : Function.Injective δ) (ε D L : ℝ) (hε : 0 < ε)
    (stay : ∀ s, ∀ x ∈ A s, ∀ n : E, ‖n‖ ≤ ε → f x + n ∈ A (δ s))
    (gap : ∀ s s', s ≠ s' → ∀ x ∈ A s, ∀ y ∈ A s', D ≤ ‖x - y‖)
    (apart : ∀ s s', s ≠ s' → Disjoint (A s) (A s')) (hL : ∀ x y, ‖f x - f y‖ ≤ L * ‖x - y‖)
    (s s' : S) (hs : s ≠ s') (x y : E) (hx : x ∈ A s) (hy : y ∈ A s') : D + 2 * ε ≤ L * ‖x - y‖ := by
  refine le_trans ?_ (hL x y)
  have hne := hδ.ne hs
  set v := f y - f x with hv
  have hvn : ‖f x - f y‖ = ‖v‖ := by rw [hv, norm_sub_rev]
  rw [hvn]
  by_cases hbig : ‖v‖ ≤ 2 * ε
  · -- the two disturbed points can meet in the middle, which would mix up two states
    exfalso
    have hhalf : ‖(1 / 2 : ℝ) • v‖ ≤ ε := by rw [norm_smul]; norm_num; linarith
    have h1 := stay s x hx ((1 / 2 : ℝ) • v) hhalf
    have h2 := stay s' y hy (-((1 / 2 : ℝ) • v)) (by rwa [norm_neg])
    have e : f x + (1 / 2 : ℝ) • v = f y + -((1 / 2 : ℝ) • v) := by rw [hv]; module
    rw [e] at h1
    exact Set.disjoint_left.1 (apart _ _ hne) h1 h2
  · have hpos : 0 < ‖v‖ := by linarith [not_le.1 hbig]
    have hn : ‖(ε / ‖v‖) • v‖ ≤ ε := by
      rw [norm_smul, Real.norm_of_nonneg (by positivity), div_mul_cancel₀ _ hpos.ne']
    have h1 := stay s x hx ((ε / ‖v‖) • v) hn
    have h2 := stay s' y hy (-((ε / ‖v‖) • v)) (by rwa [norm_neg])
    have h3 := gap _ _ hne _ h1 _ h2
    have e : f x + (ε / ‖v‖) • v - (f y + -((ε / ‖v‖) • v)) = (-(1 - 2 * ε / ‖v‖)) • v := by rw [hv]; module
    rw [e, norm_smul, norm_neg, Real.norm_of_nonneg] at h3
    · have : (1 - 2 * ε / ‖v‖) * ‖v‖ = ‖v‖ - 2 * ε := by field_simp
      linarith
    · rw [sub_nonneg, div_le_one hpos]
      linarith [not_le.1 hbig]

/-- Where a noisy recurrence can be after `n` steps from `x`, if every step may be off by up to `ε`. -/
def reach (ε : ℝ) : ℕ → (ℕ → E → E) → E → Set E
  | 0, _, x => {x}
  | n + 1, f, x => {z | ∃ x', ‖x' - f 0 x‖ ≤ ε ∧ z ∈ reach ε n (fun k => f (k + 1)) x'}

/-- If no step stretches distances, two starting points `D` apart can end at the same point after `n ≥ D / (2ε)` steps. So no
decoder can tell them apart. This needs the Jacobian norm to be at most 1, not at least 1. -/
theorem merge (ε : ℝ) (n : ℕ) : ∀ (f : ℕ → E → E), (∀ k x y, ‖f k x - f k y‖ ≤ ‖x - y‖) → ∀ x y, ‖x - y‖ ≤ 2 * ε * n →
    (reach ε n f x ∩ reach ε n f y).Nonempty := by
  induction n with
  | zero =>
    intro f _ x y h
    have : x = y := by simpa [sub_eq_zero] using h
    exact ⟨x, by simp [reach], by simp [reach, this]⟩
  | succ n ih =>
    intro f hf x y h
    have hn : (0 : ℝ) < n + 1 := by positivity
    set a := f 0 x
    set b := f 0 y
    set t : ℝ := 1 / (2 * (n + 1)) with ht
    have ht0 : 0 ≤ t := by positivity
    have hab : ‖b - a‖ ≤ 2 * ε * (n + 1) := by
      rw [norm_sub_rev]
      exact (hf 0 x y).trans (by exact_mod_cast h)
    have hm : ‖t • (b - a)‖ ≤ ε := by
      rw [norm_smul, Real.norm_of_nonneg ht0]
      calc t * ‖b - a‖ ≤ t * (2 * ε * (n + 1)) := by gcongr
        _ = ε := by rw [ht]; field_simp
    have hd : ‖(a + t • (b - a)) - (b - t • (b - a))‖ ≤ 2 * ε * n := by
      have e : (a + t • (b - a)) - (b - t • (b - a)) = (-(1 - 2 * t)) • (b - a) := by module
      have h1 : 1 - 2 * t = n / (n + 1) := by rw [ht]; field_simp; ring
      have h2 : 0 ≤ 1 - 2 * t := by rw [h1]; positivity
      rw [e, norm_smul, norm_neg, Real.norm_of_nonneg h2]
      calc (1 - 2 * t) * ‖b - a‖ ≤ (1 - 2 * t) * (2 * ε * (n + 1)) := by gcongr
        _ = 2 * ε * n := by rw [h1]; field_simp
    obtain ⟨z, hz1, hz2⟩ := ih (fun k => f (k + 1)) (fun k => hf (k + 1)) _ _ hd
    refine ⟨z, ⟨_, ?_, hz1⟩, ⟨_, ?_, hz2⟩⟩
    · change ‖a + t • (b - a) - a‖ ≤ ε
      rwa [add_sub_cancel_left]
    · change ‖b - t • (b - a) - b‖ ≤ ε
      rwa [sub_sub_cancel_left, norm_neg]
end Lipschitz

/-! ## 6. Error growth -/

/-- Upper bound, always true for an `L`-Lipschitz step. -/
theorem error_upper (e : ℕ → ℝ) (L ε : ℝ) (hL : 0 ≤ L) (h0 : e 0 = 0) (h : ∀ k, e (k + 1) ≤ L * e k + ε) (n : ℕ) :
    e n ≤ ε * ∑ j ∈ Finset.range n, L ^ j := by
  induction n with
  | zero => simp [h0]
  | succ n ih =>
    rw [Finset.sum_range_succ', mul_add]
    have h1 := h n
    have h2 := mul_le_mul_of_nonneg_left ih hL
    have e1 : ∑ k ∈ Finset.range n, L ^ (k + 1) = L * ∑ k ∈ Finset.range n, L ^ k := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
    rw [e1]
    linarith

/-- The counterexample to "errors grow like `ε T` when the Jacobian norm is 1": this error never leaves `{0, ε}`. -/
theorem no_growth (e : ℕ → ℝ) (ε : ℝ) (h0 : e 0 = 0) (h : ∀ k, e (k + 1) = -e k + ε) (n : ℕ) : e n = 0 ∨ e n = ε := by
  induction n with
  | zero => exact Or.inl h0
  | succ n ih => rcases ih with h1 | h1 <;> rw [h, h1] <;> simp

end BitWalk

#print axioms BitWalk.pack_eq_sum
#print axioms BitWalk.unpack_eq_digit
#print axioms BitWalk.signed_shift_then_mask
#print axioms BitWalk.decode_noise
#print axioms BitWalk.encode_injective
#print axioms BitWalk.gram_zero
#print axioms BitWalk.exact_composition
#print axioms BitWalk.bridge
#print axioms BitWalk.sign_margin
#print axioms BitWalk.must_expand
#print axioms BitWalk.merge
#print axioms BitWalk.error_upper
#print axioms BitWalk.no_growth
