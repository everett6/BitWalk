# Thinking core, one path

Only this arm of `scripts/bench_thinking_core.py` has run; the other arms have not. Qwen2.5-Coder-0.5B is frozen. Trained on 2 to 8 steps, 256 unseen problems per column, one seed.

| Task | 4 steps | 8 steps | 16 steps | 32 steps | 64 steps |
|---|---:|---:|---:|---:|---:|
| chain (4,000 training steps) | 100.0% | 99.2% | 99.2% | 99.6% | 97.7% |
| chain, thoughts of another problem | 2.7% | 1.2% | 3.1% | 3.9% | 2.7% |
| sums (6,000 training steps) | 73.8% | 60.2% | 45.7% | 32.4% | 17.2% |
| sums, thoughts of another problem | 10.2% | 9.4% | 10.9% | 7.8% | 10.5% |

A guess is right about 5% of the time on chain and 10% on sums. Share of whole thoughts that say the right step on 8-step sums, step 1 to 8: 98%, 87%, 74%, 59%, 58%, 55%, 52%, 52%.
