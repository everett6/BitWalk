# Theorem: Efficient Exact Composition through Structured Discrete State

**Project:** BitWalk  
**Date:** 2027-01-01  
**Status:** Corrected on 2027-01-01. Full statements and proofs: [BITWALK_MATHEMATICAL_FOUNDATIONS.md](BITWALK_MATHEMATICAL_FOUNDATIONS.md). What was wrong before: [BITWALK_PROOF_AUDIT.md](BITWALK_PROOF_AUDIT.md). "Verified" below means numerical checks in Python, not formal proof. Parts checked in Lean are in [`formal/`](../formal/BitWalkFoundations.lean).  
**Companion Report:** [BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md](BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md)

---

## 0. Epistemic Scope (Read First)

Exact `int64` packing is mathematically reversible, **but reversibility of a container does not make a learned semantic codec or Transformer transition exact.** Everything below strictly separates:

| Claim | Established Without Benchmarking? | Scope of Proof |
|---|---|---|
| BitWalk's `RoPEBitWalkCodec` uniquely embeds every `int64` state and erases perturbations inside a sharp radius | **Yes (Theorem 1)** | The codec over real numbers. For the rounded FP32 table, see Proposition 1 of the foundations (radius 0.1249 for `d=256`) |
| BitWalk preserves valid-state invariants under $\Pi_{\mathcal{B}}$ and closed transitions | **Yes (Theorem 2, Claim 2)** | Formal transition system |
| Specified discrete transitions execute arbitrarily long compositions with zero drift | **Yes (Theorem 2, Claims 3–5)** | Formal transition system |
| Better than *some* constrained alternatives, never than all continuous models (Theorem 3) | **Yes, each under its own model; the constant-depth one is conditional on $\mathsf{TC}^0 \ne \mathsf{NC}^1$** | Formal machine models |
| A *learned* Qwen + `UnifiedBitWalkCell` model discovers an exact transition $\widehat{T}$ | **No** | Empirical hypothesis (Prototype 1) |
| Learned BitWalk generalizes better or beats other LLMs in practice | **No** | Requires empirical benchmarks |

---

## 1. Formal Definitions

Let a **finite-state compositional family** be a deterministic finite semiautomaton
$$\mathcal{M} = (\mathcal{S}, \Sigma, \delta, s_0), \qquad |\mathcal{S}| \le 2^R, \qquad \delta : \mathcal{S} \times \Sigma \to \mathcal{S},$$
with extended composition $\delta^*(s, \epsilon) = s$ and $\delta^*(s, w o) = \delta(\delta^*(s, w), o)$ for $w \in \Sigma^*$, $o \in \Sigma$.

A **BitWalk Discrete State Machine** (BDSM) with $m_b = \lceil R / 64 \rceil$ 64-bit registers and RoPE embedding dimension $d$ ($d$ even, $T_s = 32$ two-bit symbols per register, $4 T_s \le d$ when $T_s \nmid d$, or $4 T_s \le 2d$ when $T_s \mid d$) is the tuple $(\mathcal{B}, \phi, E, D, \Pi_{\mathcal{B}}, \widehat{T})$:

- **Register space:** $\mathcal{W} = \{0, 1\}^{64} \cong \text{int64}$, ambient register bank $\mathcal{W}^{m_b}$ ($64 m_b$ bits), valid subset $\mathcal{B} \subseteq \mathcal{W}^{m_b}$ with bijection $\phi : \mathcal{S} \xrightarrow{\sim} \mathcal{B}$ (an injection into $\mathcal{W}^{m_b}$).
- **Retraction (validity projector):** $\Pi_{\mathcal{B}} : \mathcal{W}^{m_b} \to \mathcal{B}$ satisfying $\Pi_{\mathcal{B}}(b) = b$ for all $b \in \mathcal{B}$.
- **RoPE superposition encoder/decoder** (per register, matching [codec.py](../bitwalk/codec.py#L50-L111)): with $K = d/2$, $\omega_k = \frac{\pi(k + 1/2)}{K}$ for $k = 0, \dots, K-1$, define atoms $a_{t, c} \in \mathbb{R}^d$ ($t \in \{0, \dots, T_s - 1\}$, $c \in \{0, 1, 2, 3\}$) with 2D blocks
  $$(a_{t, c})_{2k:2k+2} = \frac{1}{\sqrt{K}}\bigl(\cos((t + 1 + c T_s)\omega_k),\; \sin((t + 1 + c T_s)\omega_k)\bigr).$$
  For a word $w = (c_0, \dots, c_{T_s - 1}) \in \{0,1,2,3\}^{T_s}$,
  $$E(w) = \frac{1}{\sqrt{T_s}} \sum_{t=0}^{T_s - 1} a_{t, c_t} \in \mathbb{R}^d, \qquad D(v)_t = \arg\max_{c \in \{0,1,2,3\}} \langle a_{t, c}, v \rangle.$$
- **Discrete transition:** $\widehat{T} : \mathcal{B} \times \Sigma \to \mathcal{B}$. (When coupled with a continuous scratchpad/Transformer perturbation $\eta_k \in \mathbb{R}^{m_b d}$, the noisy readout is $b' = \Pi_{\mathcal{B}}\bigl(D(E(b) + \eta_k)\bigr)$.)

---

## 2. Theorem 1 — Exact Injectivity, Orthonormality, and Sharp Noise Erasure of `RoPEBitWalkCodec`

**Theorem 1.** Let $d$ be even, $K = d/2$, and $1 \le T_s \le 32$.
1. **(Exact Gram structure)** If $4T_s \le d$, all $4T_s$ atoms $\{a_{t, c}\}$ are **strictly orthonormal**: $\langle a_{t_1, c_1}, a_{t_2, c_2} \rangle = \delta_{t_1, t_2}\delta_{c_1, c_2}$. If $T_s \mid d$ and $4T_s \le 2d$, then
   $$\langle a_{t_1, c_1}, a_{t_2, c_2} \rangle = \begin{cases} +1 & \text{if } (t_1, c_1) = (t_2, c_2), \\ -1 & \text{if } t_1 = t_2 \text{ and } |c_1 - c_2| T_s = d, \\ 0 & \text{otherwise.} \end{cases}$$
2. **(Injectivity & exact distance)** Every $w \in \mathcal{W}$ maps uniquely to $E(w)$ with $D(E(w)) = w$, and $\|E(w)\|_2 = 1$ in both cases. Under $4T_s \le d$, for any $w, w' \in \mathcal{W}$ differing in $h = d_{\text{sym}}(w, w')$ symbols,
   $$\|E(w) - E(w')\|_2 = \sqrt{\frac{2h}{T_s}} \ge \sqrt{\frac{2}{T_s}}.$$
3. **(Sharp noise-erasure radius)** For any $w \in \mathcal{W}$ and any perturbation $\eta \in \mathbb{R}^d$,
   $$\|\eta\|_2 < r^* := \frac{1}{\sqrt{2 T_s}} \implies D(E(w) + \eta) = w \quad \text{identically for all } T_s \text{ symbols.}$$
   Moreover, $r^*$ is **tight** in both cases: for any $c' \neq c_0$ whose atom is orthogonal to that of $c_0$ (one always exists), $\eta = (r^* + \varepsilon) \frac{a_{0, c'} - a_{0, c_0}}{\sqrt{2}}$ flips symbol $0$ for every $\varepsilon > 0$.

### Proof
1. Let $n_i = t_i + 1 + c_i T_s \in \{1, \dots, 4T_s\}$ and $\Delta = n_1 - n_2$. Note $|\Delta| \le 4T_s - 1$. By the angle-difference identity,
   $$\langle a_{t_1, c_1}, a_{t_2, c_2} \rangle = \frac{1}{K} \sum_{k=0}^{K-1} \cos\left(\frac{\pi \Delta (k + 1/2)}{K}\right).$$
   - If $\Delta = 0$, every term is $1$, so the average is $+1$.
   - If $\Delta = \pm d = \pm 2K$, every term is $\cos(\pm \pi(2k+1)) = -1$, so the average is $-1$. Note that because $|t_1 - t_2| \le T_s - 1$, $\Delta = (c_1 - c_2)T_s + (t_1 - t_2)$ is divisible by $T_s$ **iff** $t_1 = t_2$; thus when $T_s \mid d$, $\Delta = \pm d$ occurs **only** within the same step $t_1 = t_2$ with $|c_1 - c_2|T_s = d$ (hence $c_1 \neq c_2$). Since $|\Delta| \le 4T_s - 1 \le 2d - 1 < 2d$, no higher multiple $\pm 2d, \dots$ is reachable.
   - If $0 < |\Delta| < 2d$ and $\Delta \neq \pm d$, then $\frac{\Delta}{2K} \notin \mathbb{Z}$, so $\sin\bigl(\frac{\pi \Delta}{2K}\bigr) \neq 0$. Multiplying by $2\sin\bigl(\frac{\pi \Delta}{2K}\bigr)$ gives a telescoping sum:
     $$2\sin\left(\frac{\pi\Delta}{2K}\right) \sum_{k=0}^{K-1} \cos\left(\frac{\pi\Delta(k+1/2)}{K}\right) = \sum_{k=0}^{K-1}\left[\sin\left(\frac{\pi\Delta(k+1)}{K}\right) - \sin\left(\frac{\pi\Delta k}{K}\right)\right] = \sin(\pi\Delta) - \sin(0) = 0.$$
     Dividing by $2K\sin\bigl(\frac{\pi\Delta}{2K}\bigr) \neq 0$ yields $0$.
   *(Note: if $T_s \nmid d$ and $d < 4T_s \le 2d$, then $\Delta = \pm d$ pairs different steps $t_1 \neq t_2$, which can cancel a true symbol (for example `d=8, T=3`) — explaining the guard `4 * steps <= (d if d % steps else 2 * d)` in [codec.py](../bitwalk/codec.py#L47).)*
2. By Part 1, for every $t$ and $c$, $\langle a_{t, c}, E(w) \rangle = \frac{1}{\sqrt{T_s}} \sum_{t'} \langle a_{t, c}, a_{t', c_{t'}} \rangle \in \bigl\{\frac{1}{\sqrt{T_s}}\bigr\}$ if $c = c_t$, and $\in \bigl\{0, -\frac{1}{\sqrt{T_s}}\bigr\}$ if $c \neq c_t$. Thus $c_t$ is the unique maximizer, so $D(E(w)) = w$ (injective). Different steps are orthogonal in both cases, so $\|E(w)\|_2^2 = \frac{1}{T_s} \sum_t 1 = 1$. When $4T_s \le d$, $E(w) - E(w') = \frac{1}{\sqrt{T_s}} \sum_{t: c_t \neq c_t'} (a_{t, c_t} - a_{t, c_t'})$ is a sum of $h$ mutually orthogonal vectors each of squared norm $2$, giving $\|E(w) - E(w')\|_2 = \sqrt{2h/T_s}$. (If $a$ of the $h$ steps hold opposite atoms, the value is $\sqrt{(2h+2a)/T_s}$.)
3. Fix any $t$ and wrong symbol $c \neq c_t$. By Part 1, $\langle a_{t, c_t} - a_{t, c}, E(w) \rangle \ge \frac{1}{\sqrt{T_s}}$ (equals $\frac{2}{\sqrt{T_s}}$ in the antipodal case, $\frac{1}{\sqrt{T_s}}$ otherwise). Also $\|a_{t, c_t} - a_{t, c}\|_2 = \sqrt{2}$ (orthogonal) or $2$ (antipodal):
   - Orthogonal case: $|\langle a_{t, c_t} - a_{t, c}, \eta \rangle| \le \sqrt{2}\|\eta\|_2 < \frac{1}{\sqrt{T_s}} \iff \|\eta\|_2 < \frac{1}{\sqrt{2T_s}}$.
   - Antipodal case: $|\langle a_{t, c_t} - a_{t, c}, \eta \rangle| \le 2\|\eta\|_2 < \frac{2}{\sqrt{T_s}} \iff \|\eta\|_2 < \frac{1}{\sqrt{T_s}}$ (strictly weaker).
   Therefore $\|\eta\|_2 < \frac{1}{\sqrt{2T_s}}$ guarantees $\langle a_{t, c_t}, E(w) + \eta \rangle > \langle a_{t, c}, E(w) + \eta \rangle$ for every $t$ and every $c \neq c_t$. For tightness, take $c'$ with an orthogonal atom and the unit vector $u = (a_{0, c'} - a_{0, c_0})/\sqrt{2}$ and $\eta = (r^* + \varepsilon) u$: then $\langle a_{0, c_0} - a_{0, c'}, E(w) + \eta \rangle = \frac{1}{\sqrt{T_s}} - \sqrt{2}(r^* + \varepsilon) = -\sqrt{2}\varepsilon < 0$, so $c'$ beats $c_0$. $\square$

> **Numerical verification (Prototype 1 default $d=256, T_s=32 \Rightarrow r^* = 1/8 = 0.125$):**  
> - `d=256, T=32`: `diag_err = 7.59e-08`, `cross_step_max = 1.06e-08`, `same_step_off = [0, 0]`.  
> - `d=96, T=32` & `d=64, T=32` ($T_s \mid d$): `cross_step_max <= 1.29e-08`, `same_step_off = [-1.000, 0.000]`.  
> - `d_sym = 1` Euclidean distance: `0.250000` vs $\sqrt{2/32} = 0.250000$.  
> - Noise erasure: `500/500` random batches at `0.999 * r*` decoded 100% exact; adversarial unit vector holds at `0.999 * r*` and flips at `1.001 * r*`.

---

## 3. Theorem 2 — Efficient Exact Composition (Claims 1–5)

**Theorem 2 (Efficient Exact Composition through Structured Discrete State).** Let $\mathcal{M} = (\mathcal{S}, \Sigma, \delta, s_0)$ be a finite-state compositional problem with $|\mathcal{S}| \le 2^R$, and let $(\mathcal{B}, \phi, E, D, \Pi_{\mathcal{B}}, \widehat{T})$ be a BDSM with $m_b = \lceil R / 64 \rceil$ registers satisfying Theorem 1 and per-operation transition cost $c_{\text{op}}$ bit operations. Assume:
- **(A1 Commutation)** $\widehat{T}(\phi(s), o) = \phi(\delta(s, o))$ for all $s \in \mathcal{S}$, $o \in \Sigma$.
- **(A2 Per-step margin)** The state is stored or sent as the vector $E(b)$ and read back with $D$. Each such read-out adds a perturbation $\eta_k \in \mathbb{R}^d$ with $\|\eta_k\|_2 < r^* = \frac{1}{\sqrt{2T_s}}$ per register (or $\eta_k = 0$ in direct `int64` execution). *The implemented `UnifiedBitWalkCell` never calls $D$: it carries the integers, so its margin is the one of its logits, not $r^*$.*

Then:
1. **(Unique Representation)** The composite encoding $\Phi = E^{\otimes m_b} \circ \phi : \mathcal{S} \to \mathbb{R}^{m_b d}$ is injective on all reachable states, with exact inverse $\phi^{-1} \circ D^{\otimes m_b}$.
2. **(Valid-State Invariant)** Starting from $b^{(0)} = \phi(s_0) \in \mathcal{B}$, every iterate $b^{(k+1)} = \widehat{T}\bigl(\Pi_{\mathcal{B}}(D^{\otimes m_b}(E^{\otimes m_b}(b^{(k)}) + \eta_k)), o_{k+1}\bigr)$ satisfies $b^{(k)} \in \mathcal{B}$ for all $k \ge 0$. *(Note: syntactic validity $b^{(k)} \in \mathcal{B}$ holds unconditionally under $\Pi_{\mathcal{B}}$ even without (A1) or (A2); semantic correctness requires (A1)+(A2). The repair $\Pi_{\mathcal{B}}$ comes before $\widehat{T}$, because $\widehat{T}$ is defined on $\mathcal{B}$ only and a disturbed read-out can lie outside it. $E^{\otimes m_b}$ means: encode each register, then put the vectors side by side.)*
3. **(Exact Single-Step Transition)** For every $s \in \mathcal{S}$ and $o \in \Sigma$, $\widehat{T}(\Pi_{\mathcal{B}}(D^{\otimes m_b}(E^{\otimes m_b}(\phi(s)) + \eta)), o) = \phi(\delta(s, o))$.
4. **(Unbounded-Horizon Composition)** For every finite sequence $w = o_1 o_2 \cdots o_T \in \Sigma^T$ of **arbitrary length $T \ge 0$**, $b^{(T)} = \phi(\delta^*(s_0, w))$ with **zero accumulated error**.
5. **(Bounded Complexity)** Total time is $O(T \cdot c_{\text{op}})$ (plus $O(T \cdot m_b T_s d)$ if decoding/encoding via RoPE), and persistent state memory is $64 m_b < R + 64$ bits — **strictly independent of sequence length $T$**.

### Proof
1. $\phi$ is injective by construction ($|\mathcal{S}| \le 2^{64 m_b}$) and $E$ is injective with left-inverse $D$ by Theorem 1.2; the composition of injections is injective with left-inverse $\phi^{-1} \circ D^{\otimes m_b}$.
2. Follows directly from $\Pi_{\mathcal{B}}$ and $\widehat{T}$ having values in $\mathcal{B}$, and $\phi(s_0) \in \mathcal{B}$.
3. By (A2) and Theorem 1.3, $D^{\otimes m_b}(E^{\otimes m_b}(\phi(s)) + \eta) = \phi(s)$ exactly. Since $\Pi_{\mathcal{B}}|_{\mathcal{B}} = \mathrm{id}$, it stays $\phi(s)$. By (A1) the result is $\phi(\delta(s, o))$.
4. **Induction on $T$:** Base case $T = 0$: $b^{(0)} = \phi(s_0) = \phi(\delta^*(s_0, \epsilon))$. Inductive step: assume $b^{(T)} = \phi(\delta^*(s_0, w))$. Applying Claim 3 with $s = \delta^*(s_0, w)$ and $o = o_{T+1}$ gives $b^{(T+1)} = \phi(\delta(\delta^*(s_0, w), o_{T+1})) = \phi(\delta^*(s_0, w o_{T+1}))$. Because $\eta_k$ is fully erased at every step $k$, it never enters $b^{(k+1)}$ and cannot compound with $T$.
5. At step $k$, only $b^{(k-1)} \in \mathcal{W}^{m_b}$ ($64 m_b = O(R)$ bits) is retained; updating it executes $\widehat{T}$ once ($O(c_{\text{op}})$) and optional RoPE encode/decode ($O(m_b T_s d)$). Summing over $k = 1, \dots, T$ yields total time $O(T \cdot c_{\text{op}})$ (or $O(T \cdot m_b T_s d)$ with RoPE) and state space $O(R)$. $\square$

### Concrete Verified Instantiations
| Family | State Size $\|\mathcal{S}\|$ | BitWalk Packing | Per-Op Transition | What was checked |
|---|---:|---|---|---|
| Prototype 1 modular affine monoid ($\mathbb{Z}_{97}, \{A,B,C,D\}$) | $97$ | `7` bits in `1 × int64` | 1 modular affine op, $O(1)$ | All 388 pairs (97 states × 4 operations), in the real cell class with hand-written weights. Not a trained model |
| Non-solvable group word problem $S_5^{\times 9}$ | $120^9 = 5.16\times 10^{18}$ | **`63/64` bits in `1 × int64`** (9 × 7-bit regs) | 7-bit lookup + shift/mask, $O(1)$ | By construction: the lookup table is the group's table. Earlier notes report a 10,000-step run; the repository has no script for it |
| AST / Dyck balanced traces (a validity rule, not a transition) ([codec.py](../bitwalk/codec.py#L143)) | Dyck prefix $\le 32$ steps | `64` bits in `1 × int64` | Push/pop depth guard (`depth >= 0`, `depth[-1] == 0`) | Valid-state rule already implemented in `validate_trace` |

*(Wait: note that `OPS` on `Z_97` and `S_5^9` above are algebraic constructions satisfying (A1) identically. A **neural** `UnifiedBitWalkCell` does **not** inherit (A1) or (A2) unless training finds a commuting $\widehat{T}$ with enough logit margin in every context that occurs (Theorem 4 of the foundations).)*

---

## 4. Theorem 3 — Comparisons with Constrained Alternatives (rewritten)

Each row holds only in its own model. Proofs are in sections 7 and 8 of the [foundations](BITWALK_MATHEMATICAL_FOUNDATIONS.md).

| Alternative | What is true | What it does not show | Status |
|---|---|---|---|
| **(i)** A one-pass machine that keeps only $R' < R$ bits | Names a uniformly random one of $2^R$ reachable states with probability at most $2^{R'-R}$ | Anything about continuous states with as many bits, or about models that may reread the input | **PROVEN** |
| **(ii)** A recurrence whose steps never stretch distances (slope **at most** 1), disturbed by up to $\epsilon$ per step | Two states $D$ apart can be merged after $D/(2\epsilon)$ steps of worst-case noise, in any dimension | Anything about recurrences that stretch somewhere. Those can hold states forever, with Lipschitz constant at least $1 + 2\epsilon/D$, and that bound is reached | **PROVEN** (also in Lean) |
| **(iii)** The *algorithm* that stores all $n$ tokens and attends to all of them | Uses $n \log_2 |\Sigma|$ bits and $\Theta(n^2)$ time against constant state and $n$ steps | That the task needs this. An RNN, a state-space model or a fixed-window chain of thought scales like BitWalk. The implemented Qwen hybrid itself keeps all tokens | **PROVEN**, for that algorithm |
| **(iv)** Transformers of constant depth, polynomial size and $O(\log n)$-bit numbers, on the $S_5$ word problem | Cannot solve it for all $n$ | That discreteness is the reason: the number of steps is. BitWalk with a fixed $K$ has constant depth too. The mod-97 operations generate a solvable group, so this row does not apply to that benchmark | **CONDITIONAL** on $\mathsf{TC}^0 \ne \mathsf{NC}^1$ |

The earlier version claimed in (ii) that a Jacobian norm of at least 1 makes errors grow to $\epsilon T$, "unconditionally". That is **false**: $e \mapsto -e + \epsilon$ has slope 1 in size and stays in $\{0, \epsilon\}$.

*(BF16: the spacing above 1.0 is $2^{-7}$, and there are 128 values in $[0.5, 1)$. Comparing those with the $2^{64}$ values of an `int64` compares 16 bits with 64. At equal bits the capacities are equal.)*

---

## 5. Honest Adversarial Critique (What This Theorem Does *Not* Prove)

1. **Formal equivalence to a word-RAM automaton:** On $S_5^{\times 9}$ and $\mathbb{Z}_{97}$, Claims 1–5 also hold for a classical C/Python `int64` interpreter. The theorem establishes that BitWalk's *discrete substrate* (`RoPEBitWalkCodec` + $\Pi_{\mathcal{B}}$ + `int64` registers) is mathematically sound and free of accumulated discrete error inside its margin — **not** that a learned neural network beats a hardcoded interpreter.
2. **The bridge assumption (A1)+(A2) is the whole empirical game:** Prototype 1 (`bench_unified_cell.py`) exists specifically to test whether a *learned* hybrid cell (`Arm D`) can discover (A1) + maintain (A2) better than a matched continuous-only recurrent cell (`Arm C`) and a loop-only Transformer (`Arm B`) on unseen compositions and depth extrapolation.
3. **Why this still matters for BitWalk research:** Before spending GPU hours on scaling runs, it separates container reversibility (`int64`), sharp codec geometry (Theorem 1, $r^* = 1/\sqrt{2T_s}$), invariant preservation (Claim 2), and unbounded composition (Claims 3–5) cleanly from the unproved neural-learning hypothesis — and names diagnostics (`erank`, `z_min_margin`, `rho_hat`, `disable_disc`/`swap_disc` interventions) that give hints about (A1) and (A2). None of them certifies either: `z_min_margin` is an average of per-position margins, and `rho_hat` uses the stand-in gradient of the quantizer.
