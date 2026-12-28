# Tree search on top of a trained single path

| Arm | In distribution, 2-4 steps | Out of distribution, 5-6 steps | Deduction 2-4 | Tracking 2-4 | Deduction 5-6 | Tracking 5-6 |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1 only: one path | 49.6% | 41.2% | 99.2% | 0.0% | 82.4% | 0.0% |
| Stage 2: tree, value head picks 2 of 8 | 49.7% | 41.2% | 99.3% | 0.0% | 82.4% | 0.0% |
| Control: tree, 2 of 8 at random | 49.5% | 41.0% | 99.0% | 0.0% | 82.0% | 0.0% |
| Control: one path kept, the other at random | 49.7% | 41.3% | 99.3% | 0.0% | 82.6% | 0.0% |
| Control: one path, thoughts of another question | 2.5% | 2.4% | 4.9% | 0.0% | 4.9% | 0.0% |
| Control: tree, thoughts of another question | 2.5% | 2.2% | 5.1% | 0.0% | 4.5% | 0.0% |

| Same problems, difference in points | 2-4 steps | 5-6 steps |
|---|---:|---:|
| Tree minus one path | +0.1 (-0.1 to +0.2) | +0.0 (-0.8 to +0.8) |
| Value head minus random second path | +0.0 (-0.2 to +0.2) | -0.1 (-0.9 to +0.7) |

| Tree | 2-4 steps | 5-6 steps |
|---|---:|---:|
| At least one of the two paths is right | 49.7% | 42.1% |
| The two paths hold different thoughts | 100.0% | 100.0% |

256 unseen problems per task and number of steps; intervals are 95%. Guessing gives 50% on deduction and 10% on tracking. The question is hidden from every token after the first thought.
Stage 1: 12000 steps x 32, learning rate x 0.25, 42 minutes; written steps taken away: deduction 4 of 4, tracking 0 of 4. Stage 2: 1000 steps x 64 on the value head alone, 4 minutes; 50.1% of its training paths were right. Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0.
