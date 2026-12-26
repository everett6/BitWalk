# Grid planning: BitWalk against the base model

| Arm | Pass@1 | Avg output tokens | ms/puzzle, batch 1 | ms/puzzle, batch 32 | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| 1. Base, direct answer | 3.5% | 17.0 | 237.4 | 10.24 | 1265 |
| 2. Base + text CoT | 35.5% | 141.9 | 1857.6 | 124.09 | 1266 |
| 3. BitWalk: search + soft token | 97.3% | 17.0 | 273.1 | 15.93 | 1420 |
| 4. BitWalk oracle plan | 99.6% | 17.0 | 262.0 | 10.96 | 1267 |
| A. Same search, no LLM | 97.1% | 0.0 | 5.4 | 4.47 | 1420 |
| B. Same search, plan as text | 96.7% | 17.0 | 226.1 | 15.96 | 1420 |
| C. Arm 1 + checker, best of 64 | 44.3% | 1088.1 | 458.3 | 275.76 | 4492 |
| D. Plain BFS on CPU, no learning | 100.0% | 0.0 | 0.1 | 0.06 | 1046 |

Search alone solves 97.9% of puzzles (4.20 ms/puzzle when batched over all of them). Peak training VRAM: 9291 MB.
512 unseen puzzles, 64000 training puzzles, 3000 steps x batch 16 per adapter, seed 0.

## Reading the table

- **Arm 3 beats both base-model arms on accuracy:** 97.3% against 35.5% (text CoT) and 3.5% (direct). It is 6.8x faster
  than CoT at batch 1 and 7.8x at batch 32, with 8.3x fewer output tokens. It is slower than the direct answer
  (15% at batch 1, 56% at batch 32).
- **The search does the planning, not the soft token or the LLM.** The same search scores 97.1% with no LLM (A) and
  96.7% with its plan passed as text (B). These gaps are within search randomness, since each arm searches again.
- **Arms 1 and 2 have no rule checker; Arm 3 does.** Giving Arm 1 the checker and 64 tries (C) raises it to 44.3%.
  CoT with a checker was not tested.
- **BFS solves every puzzle in under 0.1 ms (D),** so this task does not need a learned planner.
- CoT training loss was still falling slowly at the end, so more training might raise Arm 2.
- The proposer was trained on solved puzzles. The subtractive grader is on, but made no measurable difference on
  development puzzles (96.9% with it, 97.1% without).
