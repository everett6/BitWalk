# A second solution after the first is banned

| Round 2 arm | Novel Pass@1 | Reaches the goal | Novel before the LLM writes it | Squares shared with the banned route | Extra moves | ms per task |
|---|---:|---:|---:|---:|---:|---:|
| Base LLM, asked for a different approach | 0.8% | 9.4% |  | 80% | 0.0 | 20.4 |
| LLM trained with text reasoning, sampled again | 67.2% | 90.6% |  | 32% | 0.0 | 11.5 |
| BitWalk without M_anti | 75.8% | 100.0% | 75.8% | 44% | 0.0 | 5.3 |
| BitWalk + SubtractiveMatrixGrader | 93.0% | 93.0% | 100.0% | 35% | 0.2 | 5.7 |
| Control: BitWalk + plain 'not the same route' check | 100.0% | 100.0% | 100.0% | 47% | 0.0 | 5.2 |

Round 1, shortest route found: Search alone 100.0%, BitWalk, written by the LLM 100.0%.
Novel means it reaches the goal by a different list of moves than the banned route. Shared squares and extra moves count novel answers only. This is a new route on a small map, not a new idea.
128 unseen 6x6 maps with at least two shortest routes; adapters from the PPNL benchmark; alpha 10 moves; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; times at batch 128.
