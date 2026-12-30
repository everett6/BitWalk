# Hidden thoughts on a 1.5B reasoning model: deduction

The GSM8K half of `scripts/bench_coconut_showdown.py` is still running.

| Arm | 2-4 steps | 5-6 steps, never trained | Thoughts of another problem, 2-4 / 5-6 | Tokens | ms per problem |
|---|---:|---:|---:|---:|---:|
| Untrained model, its own long reasoning | 3.4% | 3.5% | - | 1017 | 359 |
| Base, direct answer | 48.2% | 50.4% | - | 1 | 39 |
| Base + text chain of thought | 100.0% | 100.0% | - | 8 | 103 |
| Vanilla Coconut | 100.0% | 50.0% | 4.9% / 7.8% | 1 | 102 |
| BitWalk-Coconut (int64 thoughts) | 25.8% | 10.2% | 8.3% / 8.2% | 2 | 109 |
| BitWalk-Coconut, learned bits | 100.0% | 77.0% | 6.0% / 7.0% | 1 | 124 |

DeepSeek-R1-Distill-Qwen-1.5B, 128 unseen problems per number of steps, one seed; a guess is right 50% of the time between the two options. The untrained model is cut off at 1,024 tokens. The arms with hidden thoughts train for 12,000 steps, the others for 6,000. The arm with learned bits was designed after the first BitWalk arm had failed, and its reader learned from 3,200 extra problems before each new thought.
