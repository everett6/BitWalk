# Research log

What the experiments showed, including what did not work. Add to it; do not rewrite old entries when a later run looks better.

## 2026-12-30: BitWalk 2.0 before any real training

**Semantic codec, part 1 (still running)**

- **One `int64` code is not enough.** After the full 10,000 steps it wrote the right equation for 0.8% of 1,000 new equations and
  the right English for 0.3%. With another sentence's codes: 0.0%.
- The groups with 2 and 4 codes, free vectors, no other wording, and plain text are not finished. Nothing is claimed about them.

**Imagining steps, practice tasks only**

- **The planner has not beaten the greedy choice.** The latest version, solved of 24 tasks per world:

  | Way | Equations | Lists |
  |---|---:|---:|
  | Greedy: the likeliest operation | 24 | 24 |
  | Imagine one step | 21 | 21 |
  | Imagine up to 3 steps | 20 | 22 |

- **This is not a comparison of models.** The 8 tasks per seed were learned by heart, the model was tiny, and random codes stood in
  for the codec. Greedy already solves everything, so nothing could have beaten it. These tasks show only that the parts can learn,
  and the system must not be tuned until it wins on them.
- **Longer training confounds one improvement.** When the predictor began to learn from operations other than the written one,
  training also grew from 250 to 400 steps. Equations rose from 10 to 20 of 24 with one imagined step, and lists from 21 to 24.
  How much of that comes from the change itself was not measured.
- After the judge stopped learning from held-out states, lists fell from 24 to 21. That may be the smaller number of examples, or
  chance.

**Not shown yet**

- The predictor and the encoder have not shown together that they generalise. They have never run together: no world model has been
  trained on the real codec, and nothing in version 2 has run on the GPU.

**Leaks and flaws found by review, fixed before training**

- The judge learned to recognise the written operation instead of whether the goal can be reached.
- Equations with the same solution could be in both training and test.
- The judge learned from labels of held-out states. Later also closed: a label could be true only because of a route through a
  held-out list. None of 2,459 sampled labels was.

**What will count as evidence**

- New tasks, orders of operations never trained, longer tasks, and tasks where the greedy choice fails, on three seeds. The rule for
  "helps" is in `scripts/bench_world_model.py` and was fixed before the run. Training starts only if the codec passes its checks.
