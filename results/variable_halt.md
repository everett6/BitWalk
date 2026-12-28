# Walks that may stop: HALT against a mandatory 32 moves

| Arm | Pass@1 (goal reached) | Stops on the goal | Avg moves used | Moves above shortest, if solved | Trailing error rate | 4-12 moves | 13-20 moves | 21-28 moves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed 32 moves | 64.6% | 0.2% | 32.0 | 19.8 | 99.7% | 97.9% | 68.7% | 21.3% |
| Fixed 32 moves (search only, no LLM) | 64.6% | 0.2% | 32.0 | 19.8 | 99.7% | 97.9% | 68.7% | 21.3% |
| HALT + step penalty | 43.2% | 43.2% | 9.4 | 0.2 | 0.0% | 90.5% | 26.4% | 4.4% |
| HALT + step penalty (search only, no LLM) | 43.2% | 43.2% | 7.2 | 0.2 | 0.0% | 90.5% | 26.4% | 4.4% |
| Control: HALT, no step penalty | 53.9% | 52.5% | 13.8 | 0.6 | 2.5% | 95.8% | 49.1% | 9.4% |
| Control: HALT, no step penalty (search only, no LLM) | 53.9% | 52.5% | 13.8 | 0.6 | 2.5% | 95.8% | 49.1% | 9.4% |
| Control: HALT + penalty, unused steps not masked | 43.2% | 43.2% | 7.3 | 0.2 | 0.0% | 90.5% | 26.4% | 4.4% |
| Control: plain shortest-path search, no learning | 100.0% | 100.0% | 15.8 | 0.0 | 0.0% | 100.0% | 100.0% | 100.0% |

512 unseen puzzles, equally many of every shortest length from 4 to 28 (mean 15.8). Pass@1: the goal is reached by legal moves after the checkpoint, even if the walk goes on. Trailing error: of the walks that reached the goal, the share that then left it for good or hit an obstacle. The last three columns split Pass@1 by shortest length. The search checks 2560 walks per puzzle. 4000 training steps x batch 32 for each LLM adapter, 4000 for each proposer, seed 0.

## All real moves read back after noise of 0.06 per number

| Codec | 4 moves | 16 moves | 28 moves |
|---|---:|---:|---:|
| 32 mandatory moves | 82.6% | 45.8% | 25.4% |
| HALT repeated in all unused steps | 82.3% | 45.7% | 25.6% |
| HALT, unused steps zero-masked | 100.0% | 91.0% | 35.1% |
