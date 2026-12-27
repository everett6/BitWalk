# Tree search inside hidden thoughts

| Arm | In distribution, 2-4 steps | Out of distribution, 5-6 steps | Deduction 2-4 | Tracking 2-4 | Deduction 5-6 | Tracking 5-6 | Tokens written | ms per problem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct answer | 32.6% | 29.7% | 54.7% | 10.4% | 49.2% | 10.2% | 1.0 | 23 |
| Text chain-of-thought | 96.9% | 54.9% | 100.0% | 93.8% | 100.0% | 9.8% | 7.7 | 86 |
| Vanilla Coconut (free vectors, one path) | 54.6% | 49.2% | 99.7% | 9.4% | 89.8% | 8.6% | 1.0 | 64 |
| BitWalk-Coconut (int64 thoughts, one path) | 54.8% | 46.9% | 99.7% | 9.9% | 84.8% | 9.0% | 1.0 | 65 |
| BitWalk-Tree (8 thoughts, keep 2) | 55.2% | 48.6% | 100.0% | 10.4% | 87.9% | 9.4% | 1.0 | 67 |
| Control: pause tokens | 54.6% | 49.0% | 100.0% | 9.1% | 87.1% | 10.9% | 1.0 | 23 |

What the hidden thoughts and the search do (same trained models):

| Check | In distribution | Out of distribution |
|---|---:|---:|
| Vanilla Coconut (free vectors, one path), thoughts of another question | 54.9% | 49.4% |
| BitWalk-Coconut (int64 thoughts, one path), thoughts of another question | 55.1% | 46.7% |
| BitWalk-Tree (8 thoughts, keep 2), thoughts of another question | 54.8% | 49.4% |
| Tree, thoughts and final path picked at random | 54.9% | 48.8% |
| Tree, at least one surviving path is right | 55.7% | 49.4% |
| Tree, both surviving paths give the same answer | 93.9% | 92.6% |

128 unseen problems per task and number of steps. Guessing gives 50% on deduction and 10% on tracking. The thinking arms use 4 ticks for every problem and write only the answer. ms: one problem at a time, 4 steps.
All arms are trained: 3000 steps x 32 on the same problems; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 62 minutes of training. Problems are generated in the style of ProsQA, not taken from it.
