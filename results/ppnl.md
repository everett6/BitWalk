# PPNL: a public path-planning benchmark

| Success | 6x6, new maps | 5x5 | 7x7 | 6x6, 6-11 obstacles |
|---|---:|---:|---:|---:|
| Direct answer | 88.0% | 87.2% | 69.1% | 63.7% |
| Text chain of thought | 91.9% | 91.6% | 89.8% | 70.5% |
| Search, no LLM | 99.6% | 99.4% | 100.0% | 96.1% |
| Search + plan as text | 99.6% | 99.4% | 100.0% | 96.1% |
| BitWalk: search + 1 soft token | 99.3% | 99.2% | 97.5% | 94.9% |
| BitWalk, benchmark's own plan | 99.5% | 99.6% | 97.9% | 96.6% |
| BitWalk, another puzzle's plan | 1.1% | 1.7% | 0.9% | 0.8% |
| Direct, best of 64 with checker | 98.0% | 97.0% | 79.0% | 87.0% |
| Paper: BART-large | 94.1% | 96.4% | 58.6% | 36.9% |
| Paper: T5-base | 97.9% | 96.9% | 54.8% | 85.7% |

| Optimal | 6x6, new maps | 5x5 | 7x7 | 6x6, 6-11 obstacles |
|---|---:|---:|---:|---:|
| Direct answer | 87.9% | 87.1% | 69.0% | 63.5% |
| Text chain of thought | 91.5% | 91.0% | 89.2% | 70.0% |
| Search, no LLM | 99.6% | 99.3% | 99.9% | 95.7% |
| Search + plan as text | 99.6% | 99.3% | 99.9% | 95.7% |
| BitWalk: search + 1 soft token | 99.3% | 99.2% | 97.5% | 94.8% |
| BitWalk, benchmark's own plan | 99.5% | 99.6% | 97.9% | 96.6% |
| BitWalk, another puzzle's plan | 1.0% | 1.7% | 0.9% | 0.8% |
| Direct, best of 64 with checker | 97.0% | 97.0% | 78.0% | 85.5% |

| Unreachable_acc | 6x6, new maps | 5x5 | 7x7 | 6x6, 6-11 obstacles |
|---|---:|---:|---:|---:|
| Direct answer | 0.0% | 0.0% | n/a | 0.0% |
| Text chain of thought | 0.0% | 0.0% | n/a | 0.0% |
| Search, no LLM | 100.0% | 100.0% | n/a | 100.0% |
| Search + plan as text | 100.0% | 100.0% | n/a | 100.0% |
| BitWalk: search + 1 soft token | 100.0% | 100.0% | n/a | 100.0% |
| BitWalk, benchmark's own plan | n/a | n/a | n/a | n/a |
| BitWalk, another puzzle's plan | n/a | n/a | n/a | n/a |
| Direct, best of 64 with checker | n/a | n/a | n/a | n/a |

| Cost on 7x7 | Output tokens | ms per puzzle |
|---|---:|---:|
| Direct answer | 5.5 | 2.9 |
| Text chain of thought | 41.3 | 32.8 |
| Search, no LLM | 0.0 | 2.5 |
| Search + plan as text | 5.8 | 6.0 |
| BitWalk: search + 1 soft token | 5.7 | 5.6 |
| BitWalk, benchmark's own plan | 5.7 | 3.1 |
| BitWalk, another puzzle's plan | 5.7 | 3.1 |
| Direct, best of 64 with checker | 361.0 | 180.3 |

Model Qwen/Qwen2.5-Coder-0.5B-Instruct; 3000 steps x batch 16 per adapter on the 6x6 training set only; seed 0; times at batch 128 (best-of-64: batch 8, first 200 reachable puzzles).
Reachable test puzzles: 6x6, new maps 5023, 5x5 3706, 7x7 3750, 6x6, 6-11 obstacles 3964.
