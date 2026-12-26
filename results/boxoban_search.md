# Boxoban (Sokoban) test set: search only

| Search only, no LLM | All 1000 test levels | The 562 with a checked solution of up to 32 moves | ms per level |
|---|---:|---:|---:|
| Random moves + evolution, 2,048 walks | 1.6% | 2.8% | 2 |
| Trained proposer, samples only, 2,048 walks | 22.5% | 39.9% | 19 |
| Trained proposer + evolution, 2,048 walks | 18.0% | 31.9% | 5 |
| Random moves + evolution, 32,768 walks | 10.5% | 18.5% | 18 |
| Trained proposer, samples only, 32,768 walks | 39.6% | 68.5% | 297 |
| Trained proposer + evolution, 32,768 walks | 40.0% | 69.9% | 75 |

Proposer: 4000 steps x 2,048 on 525185 training levels; seed 0.
