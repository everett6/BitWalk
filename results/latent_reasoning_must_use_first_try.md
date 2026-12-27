# Reasoning in hidden vectors, with no planner

| Arm | 1 step | 2 steps | 3 steps | 4 steps | 6 steps | 8 steps | 10 steps | 12 steps | 16 steps | Mean, 1-12 | Mean with another question's thoughts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hidden thoughts, free vectors (Coconut style) | 7% | 4% | 4% | 5% | 5% | 3% | 4% | 5% | 6% | 4.6% | 5.4% |
| Hidden thoughts, one BitWalk int64 each | 7% | 5% | 7% | 4% | 7% | 4% | 5% | 4% | 3% | 5.3% | 5.6% |

Correct final letters on 256 unseen maps per column; a guess is right about 5% of the time. 16 steps never appear in training. Every thinking arm gets exactly one token or vector per step.
3000 steps x 32 per arm on the same problems; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 28 minutes of training. The question is hidden from every token after the first thought is made.
