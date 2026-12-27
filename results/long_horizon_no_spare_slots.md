# Long-horizon planning: Tower of Hanoi

| Arm | 3 disks (7) | 5 disks (31) | 7 disks (127) | 8 disks (255) | 9 disks (511) | 10 disks (1,023) | 11 disks (2,047) | 12 disks (4,095) | Moves / shortest | Chunks copied exactly | ms per chunk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLM plans alone, one try, stops at an illegal move | 100% | 100% | 100% | 75% | 38% † | 19% † | 0% † | 0% † | 1.127 |  | 16 |
| LLM plans alone, 8 tries, legal majority vote | 100% | 100% | 100% | 94% | 81% | 31% † | 6% † | 0% † | 1.290 |  | 22 |
| BitWalk: planner + int64 soft token + LLM | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 0% † | 1.000 | 100.0% | 13 |
| Control: same planner, plan as text + LLM | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 0% † | 1.000 | 100.0% | 13 |
| Control: same planner, no LLM | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 0% † | 1.000 | 100.0% | 1 |

Share solved of 16 starts per size: the classic start (all disks on A, moves in brackets) and random ones, which need about two thirds as many moves. † the classic start was not solved. A run may use twice the moves and chunks of a shortest solution.
11 and 12 disks never appear in training; some states of 3 to 10 disks do. The well-known recursive rule solves every size at once.
Planner 4000 steps x 1024, self-planning LLM and soft-token reader 4000 x 64, text reader 500 x 64; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 39 minutes.

The 12-disk failure of the planner is a flaw of this setup: it had always seen empty slots in front of the disks and 12 disks fill all slots. `long_horizon.md` is the run with spare slots.
