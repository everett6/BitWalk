# Tree search inside hidden thoughts

| Arm | In distribution, 2-4 steps | Out of distribution, 5-6 steps | Deduction 2-4 | Tracking 2-4 | Deduction 5-6 | Tracking 5-6 | Tokens written | ms per problem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla Coconut (free vectors, one path) | 51.8% | 14.1% | 97.7% | 6.0% | 22.7% | 5.5% | 1.0 | 70 |
| BitWalk-Coconut (int64 thoughts, one path) | 1.6% | 0.0% | 3.1% | 0.0% | 0.0% | 0.0% | 1.0 | 71 |
| BitWalk-Tree (8 thoughts, keep 2) | 2.3% | 0.0% | 4.7% | 0.0% | 0.0% | 0.0% | 1.0 | 72 |
| Control: pause tokens | 49.3% | 31.1% | 98.7% | 0.0% | 62.1% | 0.0% | 1.0 | 23 |

What the hidden thoughts and the search do (same trained models):

| Check | In distribution | Out of distribution |
|---|---:|---:|
| Vanilla Coconut (free vectors, one path), thoughts of another question | 7.7% | 5.7% |
| BitWalk-Coconut (int64 thoughts, one path), thoughts of another question | 1.4% | 0.0% |
| BitWalk-Tree (8 thoughts, keep 2), thoughts of another question | 1.7% | 0.0% |
| Tree, thoughts and final path picked at random | 2.3% | 0.0% |
| Tree, at least one surviving path is right | 2.9% | 0.0% |
| Tree, both surviving paths give the same answer | 95.7% | 95.3% |

128 unseen problems per task and number of steps. Guessing gives 50% on deduction and 10% on tracking. The thinking arms use 4 ticks for every problem and write only the answer. ms: one problem at a time, 4 steps.
All arms are trained: 3000 steps x 32 on the same problems; Qwen/Qwen2.5-Coder-0.5B-Instruct; learning rate x 0.25; seed 0; 38 minutes of training. Problems are generated in the style of ProsQA, not taken from it. With hidden thoughts, no token after the first thought can see the question.
