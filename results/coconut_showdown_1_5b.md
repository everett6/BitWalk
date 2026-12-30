# Hidden thoughts on a 1.5B model: int64 codes against raw Coconut

| Arm | Deduction, 2-4 hops | Deduction, 5-6 hops | GSM8K | Tokens written, deduction | Tokens written, GSM8K | ms per problem, deduction | ms per problem, GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base, direct answer | 48.2% | 50.4% | 30.5% | 1 | 2 | 39 | 55 |
| Base + text chain of thought | 100.0% | 100.0% | 63.3% | 8 | 40 | 103 | 549 |
| Vanilla Coconut | 100.0% | 50.0% | 14.1% | 1 | 3 | 102 | 149 |
| Control: Vanilla Coconut, thoughts of another problem | 4.9% | 7.8% | 9.4% |  |  |  |  |
| BitWalk-Coconut (int64 thoughts) | 25.8% | 10.2% | 14.8% | 2 | 3 | 109 | 150 |
| Control: BitWalk-Coconut (int64 thoughts), thoughts of another problem | 8.3% | 8.2% | 10.9% |  |  |  |  |
| BitWalk-Coconut, learned bits | 100.0% | 77.0% | 11.7% | 1 | 3 | 124 | 142 |
| Control: BitWalk-Coconut, learned bits, thoughts of another problem | 6.0% | 7.0% | 10.2% |  |  |  |  |
| Untrained model, its own long reasoning | 3.4% | 3.5% | 62.5% | 1017 | 858 | 362 | 937 |

128 unseen deduction problems per number of hops and 128 random problems from the GSM8K test split; deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B; seed 0. Guessing gives 50% on deduction. The deduction problems are made in the style of ProsQA, not taken from it. Trained arms: LoRA, 6000 steps x 16 on deduction (twice as many for the thinking arms), 3000 x 16 on the GSM8K training split (7,335 problems; Coconut's paper used 385,000 made-up ones); 705 minutes in all. Thinking arms: 4 thoughts on deduction, 6 on GSM8K. In both, no token after the first thought sees the question (on GSM8K the last sentence; the story stays visible). The arm with learned bits was designed after the first BitWalk arm had failed on deduction, and 3,200 more problems teach its reader before each new thought. The untrained model may write 1024 tokens; cut-off answers count as wrong. ms: one problem at a time, for the untrained model the time of a batch divided by its size.
