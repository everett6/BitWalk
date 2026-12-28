# Open-ended prompts: rhetorical arcs chosen with a self-written rubric

| Blind comparison | All prompts, first one wins | 95% interval | Stories | Dilemmas |
|---|---:|---:|---:|---:|
| BitWalk-Rubric vs Normal model | 66.8% | 58.6% to 74.6% | 81.2% | 23.4% |
| BitWalk-Rubric vs Plain fine-tuned | 48.8% | 40.2% to 57.4% | 52.1% | 39.1% |
| BitWalk-Rubric vs BitWalk, wrong plan | 53.1% | 44.5% to 61.7% | 51.0% | 59.4% |
| Plain fine-tuned vs Normal model | 65.6% | 57.0% to 74.2% | 82.3% | 15.6% |
| BitWalk, wrong plan vs Plain fine-tuned | 42.6% | 34.4% to 51.2% | 41.7% | 45.3% |
| Judge check: a person's story vs a person's story for another prompt | 81.2% | 73.4% to 88.5% | 81.2% | - |

| Texts | Words | Distinct three-word phrases | Beats that match the chosen arc | Own rubric grade | ms per text |
|---|---:|---:|---:|---:|---:|
| Normal model | 221 | 79% | 18.2% | +0.05 | 94 |
| Plain fine-tuned | 201 | 59% | 24.4% | +0.01 | 103 |
| BitWalk, wrong plan | 217 | 58% | 26.6% | +0.01 | 103 |
| BitWalk-Rubric | 217 | 58% | 31.2% | +0.00 | 103 |

- Beats that match the chosen arc, BitWalk-Rubric minus wrong plan: +4.6% (95% interval +0.6% to +8.6%)
- Beats that match the chosen arc, BitWalk-Rubric minus plain fine-tuned: +6.7% (95% interval +3.1% to +10.3%)
- Texts written from a wrong plan match that wrong plan in 28.8% of their beats.
- The critic picks the text that the builder's own rubric prefers in 55.5% of held-out pairs (chance 50%).
- The chosen arc differs from the arc of another prompt in 68% of its beats.

128 unseen prompts: 96 story prompts and 32 hand-written dilemmas. All training texts are stories. Builder Qwen/Qwen2.5-Coder-0.5B-Instruct; 600 steps x 16 on 2752 stories for both trained arms; critic: 512 training prompts x 4 texts; 64 arcs per prompt; seed 0; one text per prompt at temperature 0.7. Judge and beat labeller: Jan-v1-4B. 50% means no difference.
