# Boxoban (Sokoban) test set

| Solved | All 1000 test levels | The 562 with a checked solution of up to 32 moves | Plans copied exactly | Output tokens | ms per level |
|---|---:|---:|---:|---:|---:|
| Direct answer | 0.1% | 0.2% |  | 27.9 | 9 |
| Text chain of thought | 0.2% | 0.4% |  | 198.6 | 55 |
| Direct, best of 64 with checker | 1.0% | 1.9% |  | 1692.2 | 360 |
| Search, no LLM | 39.6% | 69.4% |  | 0.0 | 73 |
| Search + plan as text | 38.9% | 68.1% | 100.0% | 24.1 | 77 |
| BitWalk: search + 1 soft token | 22.7% | 39.7% | 51.2% | 24.1 | 76 |
| BitWalk, released solution | 29.1% | 51.8% | 50.9% | 24.8 | 5 |
| BitWalk, another level's plan | 0.0% | 0.0% | 50.1% | 24.1 | 4 |

Model Qwen/Qwen2.5-Coder-0.5B-Instruct; batch 16; 6000 steps for direct and chain of thought, 3000 for the two plan readers; seed 0. Search budget 32,768 walks. Best-of-64 uses the first 200 levels. Blocked moves do nothing, as in the game.
