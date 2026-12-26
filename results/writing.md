# Writing

| Blind comparison on 300 test prompts | First one wins | 95% interval |
|---|---:|---:|
| BitWalk, guessed plan vs Normal model | 72.0% | 67.0% to 77.0% |
| BitWalk, guessed plan vs Normal model, fine-tuned | 45.2% | 39.5% to 50.8% |
| BitWalk, guessed plan vs BitWalk, another prompt's plan | 44.5% | 39.0% to 50.0% |
| BitWalk, plan of the person's story vs Normal model, fine-tuned | 53.3% | 47.8% to 58.8% |
| Normal model, fine-tuned vs Normal model | 78.3% | 73.7% to 82.8% |
| Person vs Normal model | 99.7% | 99.0% to 100.0% |
| Judge check: a person's story vs a person's story for another prompt | 73.5% | 68.7% to 78.3% |

| Stories | Words | Distinct three-word phrases | ms per story |
|---|---:|---:|---:|
| Normal model | 272 | 67% | 109 |
| Normal model, fine-tuned | 231 | 56% | 128 |
| BitWalk, guessed plan | 169 | 70% | 129 |
| BitWalk, another prompt's plan | 167 | 68% | 129 |
| BitWalk, plan of the person's story | 230 | 58% | 127 |

Model Qwen/Qwen2.5-Coder-0.5B-Instruct; 600 steps x 16 on 2752 stories; seed 0; one story per prompt at temperature 0.7. Judge: Jan-v1-4B. 50% means no difference.
