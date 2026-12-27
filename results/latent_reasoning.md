# Reasoning in hidden vectors, with no planner

| Arm | 1 step | 2 steps | 3 steps | 4 steps | 6 steps | 8 steps | 10 steps | 12 steps | 16 steps | Mean, 1-12 | Mean with another question's thoughts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No thinking, answers only | 100% | 88% | 70% | 58% | 34% | 18% | 10% | 7% | 7% | 48.1% |  |
| No thinking, written steps taken away | 100% | 100% | 96% | 92% | 79% | 53% | 31% | 19% | 0% | 71.2% |  |
| Constant pause tokens | 100% | 100% | 96% | 90% | 75% | 51% | 37% | 14% | 14% | 70.3% |  |
| Hidden thoughts, free vectors (Coconut style) | 100% | 100% | 93% | 89% | 80% | 57% | 38% | 21% | 5% | 72.3% | 72.4% |
| Hidden thoughts, one BitWalk int64 each | 100% | 100% | 95% | 88% | 79% | 45% | 36% | 18% | 9% | 70.1% | 69.3% |
| Written thinking | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100.0% |  |

Correct final letters on 256 unseen maps per column; a guess is right about 5% of the time. 16 steps never appear in training. Every thinking arm gets exactly one token or vector per step.
3000 steps x 32 per arm on the same problems; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 53 minutes of training.
