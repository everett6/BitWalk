# MATH-500

| MATH-500 (500 problems) | Correct | No answer | Tokens | ms per problem |
|---|---:|---:|---:|---:|
| Normal model | 8.6% | 34.8% | 401 | 221 |
| Normal model, fine-tuned | 8.6% | 23.4% | 222 | 228 |
| BitWalk, guessed plan | 6.8% | 15.2% | 173 | 228 |
| BitWalk, another problem's plan | 8.8% | 15.8% | 174 | 228 |
| BitWalk, plan taken from the answer key | 7.4% | 29.4% | 258 | 228 |
| BitWalk adapter trained on PPNL grids | 9.0% | 27.6% | 364 | 228 |
| Normal model, vote of 8 | 13.6% | 4.4% | 3197 | 1255 |
| Normal model, fine-tuned, vote of 8 | 10.2% | 0.0% | 1455 | 1312 |
| BitWalk, vote of 8 guessed plans | 10.2% | 0.0% | 1595 | 1311 |

- BitWalk, guessed plan minus Normal model: -1.8% (95% interval -4.8% to +1.2%)
- BitWalk, guessed plan minus Normal model, fine-tuned: -1.8% (95% interval -4.4% to +0.8%)
- BitWalk, guessed plan minus BitWalk, another problem's plan: -2.0% (95% interval -4.4% to +0.6%)
- BitWalk, vote of 8 guessed plans minus Normal model, vote of 8: -3.4% (95% interval -6.4% to -0.4%)
- BitWalk, vote of 8 guessed plans minus Normal model, fine-tuned, vote of 8: +0.0% (95% interval -2.6% to +2.6%)

Model Qwen/Qwen2.5-Coder-0.5B-Instruct; 1400 steps x 16 on 6619 MATH training problems; seed 0. The plan from the answer key uses the reference solution, so it is a ceiling and not a score.
