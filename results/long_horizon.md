# Long-horizon planning: Tower of Hanoi

| Arm | 5 disks (31) | 8 disks (255) | 9 disks (511) | 10 disks (1,023) | 11 disks (2,047) | 12 disks (4,095) | 13 disks (8,191) | 14 disks (16,383) | Moves / shortest | Chunks copied exactly | ms per chunk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLM plans alone, one try, stops at an illegal move | 100% | 75% † | 50% † | 19% † | 0% † | 0% † | 0% † | 0% † | 1.158 |  | 27 |
| LLM plans alone, 8 tries, legal majority vote | 100% | 88% | 81% † | 19% † | 12% † | 6% † | 0% † | 0% † | 1.299 |  | 28 |
| BitWalk: planner + int64 soft token + LLM | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 1.000 | 100.0% | 10 |
| Control: same planner, plan as text + LLM | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 1.000 | 100.0% | 10 |
| Control: same planner, no LLM | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 1.000 | 100.0% | 1 |

Share solved of 16 starts per size: the classic start (all disks on A, moves in brackets) and random ones, which need about two thirds as many moves. † the classic start was not solved. A run may use twice the moves and chunks of a shortest solution.
11 to 14 disks never appear in training; some states of 3 to 10 disks do. The well-known recursive rule solves every size at once.
Planner 4000 steps x 1024, self-planning LLM and soft-token reader 4000 x 64, text reader 500 x 64; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 67 minutes.
