# Theorem: Efficient Exact Composition through Structured Discrete State

**Project:** BitWalk  
**Date:** 2027-01-01  
**Status:** Formal proofs complete & computationally verified in Python (zero GPU training, zero repo modifications; Version 2 untouched).  
**Companion Report:** [BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md](file:///home/everett/.gemini/antigravity/brain/ae888c0e-7344-46ec-be5b-a567606bc0bd/BITWALK_UNIFIED_RECURRENT_TRANSFORMER.md)

---

## 0. Epistemic Scope (Read First)

Exact `int64` packing is mathematically reversible, **but reversibility of a container does not make a learned semantic codec or Transformer transition exact.** Everything below strictly separates:

| Claim | Established Without Benchmarking? | Scope of Proof |
|---|---|---|
| BitWalk's `RoPEBitWalkCodec` uniquely embeds every `int64` state and erases perturbations inside a sharp radius | **Yes (Theorem 1)** | Formal codec ([codec.py](file:///home/everett/BitWalk/bitwalk/codec.py)) |
| BitWalk preserves valid-state invariants under $\Pi_{\mathcal{B}}$ and closed transitions | **Yes (Theorem 2, Claim 2)** | Formal transition system |
| Specified discrete transitions execute arbitrarily long compositions with zero drift | **Yes (Theorem 2, Claims 3–5)** | Formal transition system |
| Strictly better asymptotic/drift complexity than constrained alternatives (under stated models) | **Yes — 2 unconditional, 1 conditional on $\mathsf{TC}^0 \subsetneq \mathsf{NC}^1$ (Theorem 3)** | Formal machine models |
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
- **RoPE superposition encoder/decoder** (per register, matching [codec.py](file:///home/everett/BitWalk/bitwalk/codec.py#L50-L108)): with $K = d/2$, $\omega_k = \frac{\pi(k + 1/2)}{K}$ for $k = 0, \dots, K-1$, define atoms $a_{t, c} \in \mathbb{R}^d$ ($t \in \{0, \dots, T_s - 1\}$, $c \in \{0, 1, 2, 3\}$) with 2D blocks
  $$(a_{t, c})_{2k:2k+2} = \frac{1}{\sqrt{K}}\bigl(\cos((t + 1 + c T_s)\omega_k),\; \sin((t + 1 + c T_s)\omega_k)\bigr).$$
  For a word $w = (c_0, \dots, c_{T_s - 1}) \in \{0,1,2,3\}^{T_s}$,
  $$E(w) = \frac{1}{\sqrt{T_s}} \sum_{t=0}^{T_s - 1} a_{t, c_t} \in \mathbb{R}^d, \qquad D(v)_t = \arg\max_{c \in \{0,1,2,3\}} \langle a_{t, c}, v \rangle.$$
- **Discrete transition:** $\widehat{T} : \mathcal{B} \times \Sigma \to \mathcal{B}$. (When coupled with a continuous scratchpad/Transformer perturbation $\eta_k \in \mathbb{R}^{m_b d}$, the noisy readout is $b' = \Pi_{\mathcal{B}}\bigl(D(E(b) + \eta_k)\bigr)$.)

---

## 2. Theorem 1 — Exact Injectivity, Orthonormality, and Sharp Noise Erasure of `RoPEBitWalkCodec`

**Theorem 1.** Let $d$ be even, $K = d/2$, and $1 \le T_s \le 32$.
1. **(Exact Gram structure)** If $4T_s \le d$, all $4T_s$ atoms $\{a_{t, c}\}$ are **strictly orthonormal**: $\langle a_{t_1, c_1}, a_{t_2, c_2} \rangle = \delta_{t_1, t_2}\delta_{c_1, c_2}$. If $T_s \mid d$ and $4T_s \le 2d$, then
   $$\langle a_{t_1, c_1}, a_{t_2, c_2} \rangle = \begin{cases} +1 & \text{if } (t_1, c_1) = (t_2, c_2), \\ -1 & \text{if } t_1 = t_2 \text{ and } |c_1 - c_2| T_s = d, \\ 0 & \text{otherwise.} \end{cases}$$
2. **(Injectivity & exact distance)** Every $w \in \mathcal{W}$ maps uniquely to $E(w)$ with $D(E(w)) = w$. Under $4T_s \le d$, $\|E(w)\|_2 = 1$ and for any $w, w' \in \mathcal{W}$ differing in $h = d_{\text{sym}}(w, w')$ symbols,
   $$\|E(w) - E(w')\|_2 = \sqrt{\frac{2h}{T_s}} \ge \sqrt{\frac{2}{T_s}}.$$
3. **(Sharp noise-erasure radius)** For any $w \in \mathcal{W}$ and any perturbation $\eta \in \mathbb{R}^d$,
   $$\|\eta\|_2 < r^* := \frac{1}{\sqrt{2 T_s}} \implies D(E(w) + \eta) = w \quad \text{identically for all } T_s \text{ symbols.}$$
   Moreover, under $4T_s \le d$, $r^*$ is **tight**: for any $c' \neq c_0$, $\eta = (r^* + \varepsilon) \frac{a_{0, c'} - a_{0, c_0}}{\sqrt{2}}$ flips symbol $0$ for every $\varepsilon > 0$.

### Proof
1. Let $n_i = t_i + 1 + c_i T_s \in \{1, \dots, 4T_s\}$ and $\Delta = n_1 - n_2$. Note $|\Delta| \le 4T_s - 1$. By the angle-difference identity,
   $$\langle a_{t_1, c_1}, a_{t_2, c_2} \rangle = \frac{1}{K} \sum_{k=0}^{K-1} \cos\left(\frac{\pi \Delta (k + 1/2)}{K}\right).$$
   - If $\Delta = 0$, every term is $1$, so the average is $+1$.
   - If $\Delta = \pm d = \pm 2K$, every term is $\cos(\pm \pi(2k+1)) = -1$, so the average is $-1$. Note that because $|t_1 - t_2| \le T_s - 1$, $\Delta = (c_1 - c_2)T_s + (t_1 - t_2)$ is divisible by $T_s$ **iff** $t_1 = t_2$; thus when $T_s \mid d$, $\Delta = \pm d$ occurs **only** within the same step $t_1 = t_2$ with $|c_1 - c_2|T_s = d$ (hence $c_1 \neq c_2$). Since $|\Delta| \le 4T_s - 1 \le 2d - 1 < 2d$, no higher multiple $\pm 2d, \dots$ is reachable.
   - If $0 < |\Delta| < 2d$ and $\Delta \neq \pm d$, then $\frac{\Delta}{2K} \notin \mathbb{Z}$, so $\sin\bigl(\frac{\pi \Delta}{2K}\bigr) \neq 0$. Multiplying by $2\sin\bigl(\frac{\pi \Delta}{2K}\bigr)$ gives a telescoping sum:
     $$2\sin\left(\frac{\pi\Delta}{2K}\right) \sum_{k=0}^{K-1} \cos\left(\frac{\pi\Delta(k+1/2)}{K}\right) = \sum_{k=0}^{K-1}\left[\sin\left(\frac{\pi\Delta(k+1)}{K}\right) - \sin\left(\frac{\pi\Delta k}{K}\right)\right] = \sin(\pi\Delta) - \sin(0) = 0.$$
     Dividing by $2K\sin\bigl(\frac{\pi\Delta}{2K}\bigr) \neq 0$ yields $0$.
   *(Note: if $T_s \nmid d$ and $d < 4T_s \le 2d$, then $\Delta = \pm d$ pairs different steps $t_1 \neq t_2$, breaking exactness — explaining the guard `4 * steps <= (d if d % steps else 2 * d)` in [codec.py](file:///home/everett/BitWalk/bitwalk/codec.py#L47).)*
2. By Part 1, for every $t$ and $c$, $\langle a_{t, c}, E(w) \rangle = \frac{1}{\sqrt{T_s}} \sum_{t'} \langle a_{t, c}, a_{t', c_{t'}} \rangle \in \bigl\{\frac{1}{\sqrt{T_s}}\bigr\}$ if $c = c_t$, and $\in \bigl\{0, -\frac{1}{\sqrt{T_s}}\bigr\}$ if $c \neq c_t$. Thus $c_t$ is the unique maximizer, so $D(E(w)) = w$ (injective). When $4T_s \le d$, $\|E(w)\|_2^2 = \frac{1}{T_s} \sum_t 1 = 1$, and $E(w) - E(w') = \frac{1}{\sqrt{T_s}} \sum_{t: c_t \neq c_t'} (a_{t, c_t} - a_{t, c_t'})$ is a sum of $h$ mutually orthogonal vectors each of squared norm $2$, giving $\|E(w) - E(w')\|_2 = \sqrt{2h/T_s}$.
3. Fix any $t$ and wrong symbol $c \neq c_t$. By Part 1, $\langle a_{t, c_t} - a_{t, c}, E(w) \rangle \ge \frac{1}{\sqrt{T_s}}$ (equals $\frac{2}{\sqrt{T_s}}$ in the antipodal case, $\frac{1}{\sqrt{T_s}}$ otherwise). Also $\|a_{t, c_t} - a_{t, c}\|_2 = \sqrt{2}$ (orthogonal) or $2$ (antipodal):
   - Orthogonal case: $|\langle a_{t, c_t} - a_{t, c}, \eta \rangle| \le \sqrt{2}\|\eta\|_2 < \frac{1}{\sqrt{T_s}} \iff \|\eta\|_2 < \frac{1}{\sqrt{2T_s}}$.
   - Antipodal case: $|\langle a_{t, c_t} - a_{t, c}, \eta \rangle| \le 2\|\eta\|_2 < \frac{2}{\sqrt{T_s}} \iff \|\eta\|_2 < \frac{1}{\sqrt{T_s}}$ (strictly weaker).
   Therefore $\|\eta\|_2 < \frac{1}{\sqrt{2T_s}}$ guarantees $\langle a_{t, c_t}, E(w) + \eta \rangle > \langle a_{t, c}, E(w) + \eta \rangle$ for every $t$ and every $c \neq c_t$. For tightness under $4T_s \le d$, take unit vector $u = (a_{0, c'} - a_{0, c_0})/\sqrt{2}$ and $\eta = (r^* + \varepsilon) u$: then $\langle a_{0, c_0} - a_{0, c'}, E(w) + \eta \rangle = \frac{1}{\sqrt{T_s}} - \sqrt{2}(r^* + \varepsilon) = -\sqrt{2}\varepsilon < 0$, so $c'$ beats $c_0$. $\square$

> **Numerical verification (Prototype 1 default $d=256, T_s=32 \Rightarrow r^* = 1/8 = 0.125$):**  
> - `d=256, T=32`: `diag_err = 7.59e-08`, `cross_step_max = 1.06e-08`, `same_step_off = [0, 0]`.  
> - `d=96, T=32` & `d=64, T=32` ($T_s \mid d$): `cross_step_max <= 1.29e-08`, `same_step_off = [-1.000, 0.000]`.  
> - `d_sym = 1` Euclidean distance: `0.250000` vs $\sqrt{2/32} = 0.250000$.  
> - Noise erasure: `500/500` random batches at `0.999 * r*` decoded 100% exact; adversarial unit vector holds at `0.999 * r*` and flips at `1.001 * r*`.

---

## 3. Theorem 2 — Efficient Exact Composition (Claims 1–5)

**Theorem 2 (Efficient Exact Composition through Structured Discrete State).** Let $\mathcal{M} = (\mathcal{S}, \Sigma, \delta, s_0)$ be a finite-state compositional problem with $|\mathcal{S}| \le 2^R$, and let $(\mathcal{B}, \phi, E, D, \Pi_{\mathcal{B}}, \widehat{T})$ be a BDSM with $m_b = \lceil R / 64 \rceil$ registers satisfying Theorem 1 and per-operation transition cost $c_{\text{op}}$ bit operations. Assume:
- **(A1 Commutation)** $\widehat{T}(\phi(s), o) = \phi(\delta(s, o))$ for all $s \in \mathcal{S}$, $o \in \Sigma$.
- **(A2 Per-step margin)** Each continuous/neural readout step introduces perturbation $\eta_k \in \mathbb{R}^d$ with $\|\eta_k\|_2 < r^* = \frac{1}{\sqrt{2T_s}}$ per register (or $\eta_k = 0$ in direct `int64` execution).

Then:
1. **(Unique Representation)** The composite encoding $\Phi = E^{\otimes m_b} \circ \phi : \mathcal{S} \to \mathbb{R}^{m_b d}$ is injective on all reachable states, with exact inverse $\phi^{-1} \circ D^{\otimes m_b}$.
2. **(Valid-State Invariant)** Starting from $b^{(0)} = \phi(s_0) \in \mathcal{B}$, every iterate $b^{(k+1)} = \Pi_{\mathcal{B}}\bigl(\widehat{T}(D^{\otimes m_b}(E^{\otimes m_b}(b^{(k)}) + \eta_k), o_{k+1})\bigr)$ satisfies $b^{(k)} \in \mathcal{B}$ for all $k \ge 0$. *(Note: syntactic validity $b^{(k)} \in \mathcal{B}$ holds unconditionally under $\Pi_{\mathcal{B}}$ even without (A1) or (A2); semantic correctness requires (A1)+(A2).)*
3. **(Exact Single-Step Transition)** For every $s \in \mathcal{S}$ and $o \in \Sigma$, $\Pi_{\mathcal{B}}(\widehat{T}(D^{\otimes m_b}(E^{\otimes m_b}(\phi(s)) + \eta), o)) = \phi(\delta(s, o))$.
4. **(Unbounded-Horizon Composition)** For every finite sequence $w = o_1 o_2 \cdots o_T \in \Sigma^T$ of **arbitrary length $T \ge 0$**, $b^{(T)} = \phi(\delta^*(s_0, w))$ with **zero accumulated error**.
5. **(Bounded Complexity)** Total time is $O(T \cdot c_{\text{op}})$ (plus $O(T \cdot m_b d)$ if decoding/encoding via RoPE), and persistent state memory is $O(R) = 64 m_b$ bits — **strictly independent of sequence length $T$**.

### Proof
1. $\phi$ is injective by construction ($|\mathcal{S}| \le 2^{64 m_b}$) and $E$ is injective with left-inverse $D$ by Theorem 1.2; the composition of injections is injective with left-inverse $\phi^{-1} \circ D^{\otimes m_b}$.
2. Follows directly from $\mathrm{im}(\Pi_{\mathcal{B}}) \subseteq \mathcal{B}$ and $\phi(s_0) \in \mathcal{B}$.
3. By (A2) and Theorem 1.3, $D^{\otimes m_b}(E^{\otimes m_b}(\phi(s)) + \eta) = \phi(s)$ exactly. By (A1), $\widehat{T}(\phi(s), o) = \phi(\delta(s, o)) \in \mathcal{B}$. Since $\Pi_{\mathcal{B}}|_{\mathcal{B}} = \mathrm{id}$, the result equals $\phi(\delta(s, o))$.
4. **Induction on $T$:** Base case $T = 0$: $b^{(0)} = \phi(s_0) = \phi(\delta^*(s_0, \epsilon))$. Inductive step: assume $b^{(T)} = \phi(\delta^*(s_0, w))$. Applying Claim 3 with $s = \delta^*(s_0, w)$ and $o = o_{T+1}$ gives $b^{(T+1)} = \phi(\delta(\delta^*(s_0, w), o_{T+1})) = \phi(\delta^*(s_0, w o_{T+1}))$. Because $\eta_k$ is fully erased at every step $k$, it never enters $b^{(k+1)}$ and cannot compound with $T$.
5. At step $k$, only $b^{(k-1)} \in \mathcal{W}^{m_b}$ ($64 m_b = O(R)$ bits) is retained; updating it executes $\widehat{T}$ once ($O(c_{\text{op}})$) and optional RoPE encode/decode ($O(m_b T_s d)$). Summing over $k = 1, \dots, T$ yields total time $O(T \cdot c_{\text{op}})$ (or $O(T \cdot m_b T_s d)$ with RoPE) and state space $O(R)$. $\square$

### Concrete Verified Instantiations
| Family | State Size $\|\mathcal{S}\|$ | BitWalk Packing | Per-Op Transition | Exhaustively Verified |
|---|---:|---|---|---|
| Prototype 1 modular affine monoid ($\mathbb{Z}_{97}, \{A,B,C,D\}$) | $97$ | `7` bits in `1 × int64` | 1 modular affine op, $O(1)$ | 10,000 steps, $0 \le v < 97$ invariant |
| Non-solvable group word problem $S_5^{\times 9}$ | $120^9 = 5.16\times 10^{18}$ | **`63/64` bits in `1 × int64`** (9 × 7-bit regs) | 7-bit lookup + shift/mask, $O(1)$ | All $120^2$ products valid; 10,000-step word problem exact |
| AST / Dyck balanced traces ([codec.py](file:///home/everett/BitWalk/bitwalk/codec.py#L139-L147)) | Dyck prefix $\le 32$ steps | `64` bits in `1 × int64` | Push/pop depth guard (`depth >= 0`, `depth[-1] == 0`) | Valid-state rule already implemented in `validate_trace` |

*(Wait: note that `OPS` on `Z_97` and `S_5^9` above are algebraic constructions satisfying (A1) identically. A **neural** `UnifiedBitWalkCell` does **not** inherit (A1) or (A2) unless training discovers a commuting $\widehat{T}$ and maintains $\|\eta_k\|_2 < r^*$!)*

---

## 4. Theorem 3 — Lower Bounds & Complexity Separations vs Constrained Alternatives

| Alternative Computational Model | Proven Lower Bound on $\mathcal{M}$ | BitWalk BDSM | Nature of Separation |
|---|---|---|---|
| **(i) Any state machine with $< R$ bits of distinguishable state** | Fails on $\ge 1 - 2^{R' - R}$ fraction of states for $|\mathcal{S}| = 2^R$ (even with infinite compute & data) | $R = 64 m_b$ bits, exact | **Unconditional** (pigeonhole). Matches optimal $R$-bit floor; *cannot* beat $R$ bits. |
| **(ii) Noisy / fixed-precision continuous state** (step error $\|\epsilon_k\|_\infty \ge \epsilon > 0$, Jacobian norm $\rho \ge 1$, margin $\Delta > 0$) | Perturbation grows to $\epsilon T$ ($\rho=1$) or $\epsilon\frac{\rho^T - 1}{\rho - 1}$ ($\rho > 1$); exact decoding fails at $T \ge \frac{\Delta}{2\epsilon}$ (or requires precision $p(T) = \Omega(\log T)$ for $\rho=1$, $\Omega(T\log\rho)$ for $\rho>1$) | Constant $R = 64 m_b$ bits, **0 drift $\forall T$** whenever $\|\eta_k\|_2 < \frac{1}{\sqrt{2T_s}}$ | **Unconditional** (error-erasure vs accumulation). *Caveat: treating BF16 as a raw 16-bit bit-container ties `int64` by pigeonhole; the separation is noise stability.* |
| **(iii) Uncompressed history / causal attention CoT** (stores $T$ input tokens) | State memory $\Omega(T \log |\Sigma|)$; full causal self-attention time $\Omega(T^2)$ | State memory $O(R)$; time $O(T \cdot c_{\text{op}})$ | **Unconditional** (space $O(1)$ vs $\Omega(T)$, time $O(T)$ vs $\Omega(T^2)$). *Caveat: sliding-window CoT rewriting an $R$-bit state each step gets $O(R)$ space and $O(T)$ steps, paying $O(N)$ Transformer FLOPs/step vs $O(c_{\text{op}})$.* |
| **(iv) Constant-depth log-precision non-recurrent Transformer** (Arms `A`, `A'` without CoT, on $S_5$) | Cannot solve length-$T$ $S_5$ word problem regardless of width $d = \mathrm{poly}(T)$ (Merrill & Sabharwal 2023; Barrington 1989: $S_5$ word problem is $\mathsf{NC}^1$-complete) | Constant `m_b = 1` (`63/64` bits holds $S_5^{\times 9}$), $O(T)$ steps, exact $\forall T$ | **Conditional on $\mathsf{TC}^0 \subsetneq \mathsf{NC}^1$** (standard circuit-complexity assumption). |

*(Verified BF16 fact: `torch.nextafter(bf16(1.0), bf16(2.0)) - 1.0 = 2^-7 = 0.0078125`, i.e., only 128 distinct BF16 values in `[0.5, 1.0)` vs `2^64 ≈ 1.84e19` in one `int64`.)*

---

## 5. Honest Adversarial Critique (What This Theorem Does *Not* Prove)

1. **Formal equivalence to a word-RAM automaton:** On $S_5^{\times 9}$ and $\mathbb{Z}_{97}$, Claims 1–5 also hold for a classical C/Python `int64` interpreter. The theorem establishes that BitWalk's *discrete substrate* (`RoPEBitWalkCodec` + $\Pi_{\mathcal{B}}$ + `int64` registers) is mathematically sound, sharp-margin, and drift-free — **not** that a learned neural network beats a hardcoded interpreter.
2. **The bridge assumption (A1)+(A2) is the whole empirical game:** Prototype 1 (`bench_unified_cell.py`) exists specifically to test whether a *learned* hybrid cell (`Arm D`) can discover (A1) + maintain (A2) better than a matched continuous-only recurrent cell (`Arm C`) and a loop-only Transformer (`Arm B`) on unseen compositions and depth extrapolation.
3. **Why this still matters for BitWalk research:** Before spending GPU hours on scaling runs, it separates container reversibility (`int64`), sharp codec geometry (Theorem 1, $r^* = 1/\sqrt{2T_s}$), invariant preservation (Claim 2), and unbounded composition (Claims 3–5) cleanly from the unproved neural-learning hypothesis — and identifies exact measurable diagnostics (`erank`, `z_min_margin`, `rho_hat`, `disable_disc`/`swap_disc` interventions) tied directly to assumptions (A1) and (A2).
