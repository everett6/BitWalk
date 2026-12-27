# Reasoning in hidden vectors, with no planner

| Arm | 1 step | 2 steps | 3 steps | 4 steps | 6 steps | 8 steps | 10 steps | 12 steps | 16 steps | Mean, 1-12 | Mean with another question's thoughts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hidden thoughts, free vectors (Coconut style) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100.0% | 4.9% |
| Hidden thoughts, one BitWalk int64 each | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100.0% | 4.9% |
| No thinking, written steps taken away | 99% | 90% | 76% | 61% | 0% | 0% | 0% | 0% | 0% | 40.8% |  |

Correct final letters on 256 unseen maps per column; a guess is right about 5% of the time. 16 steps never appear in training. Every thinking arm gets exactly one token or vector per step.
3000 steps x 32 per arm on the same problems; Qwen/Qwen2.5-Coder-0.5B-Instruct; learning rate x 0.25; seed 1; 38 minutes of training. With hidden thoughts, no token after the first thought can see the question.
