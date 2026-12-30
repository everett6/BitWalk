# Coding agent: full cache against the BitWalk harness

| Agent | Resolved | Mean tests passed in the last run | Peak VRAM (MB) | Peak VRAM above the model (MB) | Memory of old turns (MB) | Longest prompt (tokens) | Time per task (s) | Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full KV cache, not trained | 0.0% | 53.0 of 55 | 1,702 | 739 | 218.44 | 19,413 | 2.5 | 10.0 |
| Full KV cache | 100.0% | 55.0 of 55 | 1,211 | 247 | 66.00 | 6,284 | 1.7 | 6.0 |
| BitWalkAgentHarness (KV graph + int64 token) | 96.9% | 55.0 of 55 | 1,110 | 147 | 2.29 | 6,350 | 1.7 | 6.0 |
| Control: same harness, random nodes | 15.6% | 53.9 of 55 | 1,117 | 154 | 2.53 | 7,758 | 1.9 | 6.3 |

64 unseen repositories from the generator in this script: 5 modules, 55 tests, 2 bugs, at most 10 turns. Resolved means that all 55 original tests pass in a clean copy after the agent stopped. The trained agents saw 600 worked examples (2500 steps x 2 turns each); Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 44 minutes. The memory column is the mean size of what is kept of turns older than the newest 512 to 1,023 tokens, at the longest prompt of a task; the full cache keeps those tokens too. The repositories are much simpler than real ones.
