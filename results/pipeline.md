# The joined solver

| Boxoban, 1000 test levels | Search alone | Whole solver (LLM answers) | Plans copied exactly | ms per level |
|---|---:|---:|---:|---:|
| Before | 38.1% | 24.3% | 58.3% | 83 |
| After reader training | 39.1% | 33.6% | 85.7% | 82 |
| After reader training and RL | 37.8% | 34.2% | 0.8% | 83 |

- Solver after minus solver before: +9.9% (95% interval +7.8% to +12.1%)
- Search after RL minus search before: -0.3% (95% interval -1.8% to +1.2%)

| Validation, never used for training | Step | Score |
|---|---:|---:|
| reader | 0 | 23.6% |
| reader | 1000 | 40.2% |
| reader | 2000 | 54.8% |
| reader | 3000 | 66.8% |
| reader | 4000 | 82.8% |
| reader | 5000 | 87.6% |
| reader | 6000 | 92.0% |
| search | 0 | 40.0% |
| search | 500 | 24.8% |
| search | 1000 | 21.4% |
| search | 1500 | 24.8% |
| search | 2000 | 28.2% |
| search | 2500 | 27.2% |
| search | 3000 | 29.0% |
| llm | 0 | 81.2% |
| llm | 75 | 77.7% |
| llm | 150 | 79.7% |
| llm | 225 | 87.1% |
| llm | 300 | 87.1% |

Model Qwen/Qwen2.5-Coder-0.5B-Instruct; search budget 32,768 walks; 6000 reader steps, 3000 proposer RL steps, 300 LLM RL steps; 61 minutes; seed 0. Reader score: random routes read back exactly. Search score: levels solved. LLM score: searched plans that still solve the level after the LLM wrote them out. Plans of 32 moves are not used (no room for the end mark).
