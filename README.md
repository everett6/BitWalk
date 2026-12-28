# BitWalk

Packs a plan of up to 32 two-bit moves into one `int64`, embeds it with rotary superposition, and feeds it to a
language model as a single soft token.

![A planner or the model itself fills an int64; codec and bridge turn it into one soft token](results/figures/architecture.png)

## Setup

```bash
~/miniconda3/bin/python -m venv --system-site-packages .venv
.venv/bin/pip install matplotlib
.venv/bin/pip install --no-deps torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

The torchaudio line matters: base conda has 2.11 next to torch 2.10, which breaks `import transformers` models.
On a clean machine use `pip install -r requirements.txt` instead. Benchmarks that run generated code need Linux and
the `bwrap` program (package `bubblewrap`).

## Run

```bash
.venv/bin/python -m pytest -v
.venv/bin/python scripts/bench_theorem1_snr.py
.venv/bin/python scripts/bench_paper1_ablation.py   # ~8 min; add --allow_download if the model is not cached
```

## Results (RTX 5070)

**Theorem 1** (`results/theorem1_snr.md`). The original design (θ=50, random basis) recovers 46.8% of symbols and 0% of
full paths at D=256, T=32. Low θ makes neighbouring steps nearly identical, so cross-talk adds up instead of averaging
out. The default `mode="exact"` spaces frequencies evenly and uses basis vectors that are rotations of each other. It
recovers 100% of paths in every tested setting, and is lossless if `4T <= D`, or `4T <= 2D` with T dividing D. Use `mode="theta"` for the original.

**Walks that may stop** (`RoPEBitWalkCodec(halt=True)`, `results/variable_halt.md`). Symbol `11` becomes HALT, and all steps after it are zeroed. The exact codec had no cross-talk
to remove; the gain is a stronger signal per move. After noise of 0.06 per number, all moves are read back in:

| Codec | 4 moves | 16 moves | 28 moves |
|---|---:|---:|---:|
| 32 mandatory moves | 82.6% | 45.8% | 25.4% |
| HALT, unused steps zeroed | 100.0% | 91.0% | 35.1% |

On 512 unseen grid puzzles with shortest solutions of 4 to 28 moves, each search checks 2,560 walks:

| Arm | Goal reached | Stops on the goal | Average moves | Leaves the goal or crashes after reaching it |
|---|---:|---:|---:|---:|
| Fixed 32 moves | 64.6% | 0.2% | 32.0 | 99.7% |
| HALT + 0.01 penalty per step | 43.2% | 43.2% | 9.4 | 0.0% |
| Control: HALT, no penalty | 53.9% | 52.5% | 13.8 | 2.5% |
| Control: HALT + penalty, unused steps not zeroed | 43.2% | 43.2% | 7.3 | 0.0% |
| Control: plain shortest-path search | 100.0% | 100.0% | 15.8 | 0.0% |

HALT removes the wandering after the goal, but **reaches it less often**, and the step penalty makes that worse: on puzzles of 21-28 moves
it solves 4.4%, against 21.3% with fixed walks. Zeroing changes nothing here because the LLM already copies every plan that the search
solves. The same searches without the LLM solve exactly as many puzzles.

**Phase 1 ablation** (`results/paper1_ablation.md`). Qwen2.5-Coder-0.5B, 12-move plans, 512 unseen plans, one seed.

| Arm | Pass@1 | Prompt tokens |
|---|---:|---:|
| Base, no token | 0% | 24 |
| Zeroed token | 0% | 25 |
| Random token | 0% | 25 |
| True token | 100% | 25 |
| Clue as text | 100% | 36 |

The LLM reads the plan from the soft token without loss. The first three arms never see the plan, so their 0% is by
design. Text is equally accurate, equally fast here, and trained in far fewer steps (about 150 against about 1,000).
The measured gain is 11 fewer prompt tokens, not better reasoning.

**Planning without a given route** (`results/reasoning_vs_baseline.md`). 8x8 obstacle grids, 16 moves, 512 unseen
puzzles, one seed. Run it with `scripts/bench_reasoning_vs_baseline.py` (~45 min).

| Arm | Pass@1 | Output tokens | ms/puzzle, batch 1 |
|---|---:|---:|---:|
| Base, direct answer | 3.5% | 17 | 237 |
| Base + text chain-of-thought | 35.5% | 142 | 1858 |
| BitWalk: search + soft token | 97.3% | 17 | 273 |
| BitWalk, oracle plan | 99.6% | 17 | 262 |
| Control: same search, no LLM | 97.1% | 0 | 5 |
| Control: same search, plan as text | 96.7% | 17 | 226 |
| Control: direct + rule checker, best of 64 | 44.3% | 1088 | 458 |
| Control: plain BFS | 100% | 0 | 0.1 |

An LLM with this search tool is far more accurate than the same LLM without it, and 6.8x faster than chain-of-thought.
The controls show that the gain comes from the search and its rule checker: the soft token matches a text plan and does
not beat it. This is not evidence that the LLM reasons better.

**Public planning benchmark: PPNL** (`results/ppnl.md`). Trained on 6x6 grids only; share of reachable puzzles solved.

| Arm | 6x6, new maps | 5x5 | 7x7 | 6-11 obstacles |
|---|---:|---:|---:|---:|
| Direct answer | 88.0% | 87.2% | 69.1% | 63.7% |
| Text chain of thought | 91.9% | 91.6% | 89.8% | 70.5% |
| BitWalk: search + soft token | 99.3% | 99.2% | 97.5% | 94.9% |
| Control: same search, no LLM | 99.6% | 99.4% | 100.0% | 96.1% |
| Control: same search, plan as text | 99.6% | 99.4% | 100.0% | 96.1% |

**Sokoban: Boxoban test set** (`results/boxoban.md`, `results/pipeline.md`). 1,000 levels, 0.5B model.

| Arm | Solved | Plans copied exactly |
|---|---:|---:|
| Direct answer | 0.1% | |
| Text chain of thought | 0.2% | |
| Control: search, no LLM | 39.6% | |
| Control: same search, plan as text | 38.9% | 100.0% |
| BitWalk: search + soft token | 22.7% | 51.2% |

`scripts/pipeline.py` joins search, codec and LLM in one solver and trains the parts together. Its search leaves out plans of
32 moves, so its scores differ slightly from the table above.

| Joined solver | Search alone | Whole solver | Plans copied exactly |
|---|---:|---:|---:|
| Before | 38.1% | 24.3% | 58.3% |
| After training the LLM to read random routes | 39.1% | 33.6% | 85.7% |
| After that and reinforcement learning | 37.8% | 34.2% | 0.8% |

Reader training added 9.3 points; all training together added 9.9 (95% interval 7.8 to 12.1). Reinforcement learning of the
search made it worse on validation (40.0% to 29.0%), so the solver keeps the search from before. Reinforcement learning of
the LLM added almost nothing, and the LLM now writes extra moves after the plan. Moves after a solved level do not count, so
the reward did not stop this. The whole solver still scores below its own search: the LLM loses solutions, it adds none.

**Plans beyond 32 moves** (`results/hybrid_sketch_extension.md`, `results/hybrid_sketch_extension_long.md`). 128 unseen
Python tasks: drive a named robot through a 20x20 maze in 36-48 moves. A rough route is refined into checked segments, and
each segment becomes one soft token.

| Arm | Pass@1, 1,200 training steps | Pass@1, 8,000 steps | Context + output tokens |
|---|---:|---:|---:|
| Direct answer | 0.0% | 0.0% | 606 |
| Text chain of thought | 0.0% | 0.0% | 629 |
| One int64, 31 moves (cannot cover the route) | 0.0% | 0.0% | 108 |
| BitWalk-Extend: soft tokens only | 0.0% | 52.3% | 126 |
| BitWalk-Hybrid: soft tokens + text anchors | 0.0% | 57.0% | 130 |
| Control: same search, plan as text | 91.4% | 91.4% | 164 |

Soft tokens can carry these long plans after much more training, but text stays 34 points ahead (95% interval 26 to 43) with a
third of the training steps. The text anchors are not shown to help: +4.7 points, interval -5.5 to +15.6. The two arms that
plan for themselves always trained for 600 steps. Plain breadth-first search finds every route.

**A second route after the first is banned** (`results/novelty_discovery.md`). 128 unseen maps with several shortest routes.

| Arm | Novel and correct |
|---|---:|
| Base model, asked for a different approach | 0.8% |
| Model trained with text reasoning, sampled again | 67.2% |
| BitWalk without a ban | 75.8% |
| BitWalk + `SubtractiveMatrixGrader` | 93.0% |
| Control: BitWalk + plain "not the same route" check | 100.0% |

The grader helps, but a one-line check does better. A novel answer here is another route on a small map, not a new idea.

**Weight sliders from a hypernetwork** (`results/hypernet_and_context.md`). 32 sliders per weight matrix carry a 12-move plan almost as
well as the soft token: 96.9% against 100.0% on 128 plans, both with LoRA. Without LoRA they reach 18.0% and 14.1%. The
sliders need fewer trained numbers (0.89M against 1.18M), but more storage (25.5 MB against 4.5 MB), more training steps and
more time per answer (228 ms against 190 ms).

**Fixed-size memory for long texts** (`results/hypernet_and_context.md`). Rules at the start of the text are asked for at the
end. The recurrent arm keeps only 32 numbers between 512-token chunks. 128 texts per length; chance is 10%.

| Arm | 1 rule, 16,384 tokens | 4 rules, 16,384 tokens | Peak VRAM, 512 → 16,384 tokens |
|---|---:|---:|---:|
| Recurrent sliders, 32 numbers | 100.0% | 32.0% | 1,028 → 1,028 MB |
| Full KV cache | 100.0% | 100.0% | 1,034 → 1,774 MB |
| Control: no memory | 14.1% | 11.7% | 1,010 → 1,011 MB |

The memory stays constant, and one rule survives eight times the longest training text. With four rules the state holds about
one of them. The first version, trained on four rules from the start, stayed at chance
(`results/hypernet_and_context_no_schedule.md`); this one starts with one short rule and grows.

**Key-value node graph** (`bitwalk/kv_graph.py`, `results/kv_graph.md`). A learned gate keeps 8 key-value pairs of each 512-token
chunk, plus the first token. With edges, 2-bit relations between chunks are added to the stored keys and values. 16,384 tokens, 128 streams per number; chance
is 10%. "Start": all rules in the first chunk. "Spread": anywhere in the text.

| Memory | 1 rule, start / spread | 4 rules, start / spread | 8 rules, start / spread | Memory size | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Full KV cache, no training | 100.0% / 100.0% | 100.0% / 97.7% | 99.2% / 97.7% | 192 MB | 1,766 MB |
| Node graph, no edges | 100.0% / 100.0% | 99.2% / 100.0% | 85.9% / 99.2% | 3.4 MB | 1,049 MB |
| Node graph + BitWalk edges | 95.3% / 92.2% | 89.8% / 96.9% | 64.8% / 89.8% | 3.4 MB | 1,049 MB |
| Recurrent sliders, 32 numbers | 100.0% / 100.0% | 30.5% / 36.7% | 27.3% / 26.6% | under 0.01 MB | 1,034 MB |
| Control: same graph, random nodes | 16.4% / 9.4% | 17.2% / 10.9% | 10.2% / 8.6% | 3.4 MB | 1,055 MB |
| Control: no memory | 8.6% / 15.6% | 9.4% / 7.0% | 12.5% / 12.5% | 0 | 1,015 MB |

Picking nodes works: the graph keeps many rules where the sliders keep one, in 57 times less memory than the full cache. Its weak
spot is eight rules in one chunk, which must share eight nodes. **The BitWalk edges make it worse**, so use `edges=False`. The task asks for
single rules, so it gives edges little to do. The graph still grows with the text (0.1 MB per chunk), and peak VRAM includes the model
(992 MB). The graphs and sliders were trained on this kind of text; the full cache was not trained.

**Maths, writing and GPU kernels.** These have no rule checker to search with, so BitWalk guesses a plan of 31 step types
learned from training answers. "Fine-tuned" is the same model and data without BitWalk.

| Test | Normal | Fine-tuned | BitWalk | BitWalk, wrong plan |
|---|---:|---:|---:|---:|
| MATH-500, correct (`results/math.md`) | 8.6% | 8.6% | 6.8% | 8.8% |
| Writing, beats the normal model (`results/writing.md`) | | 78.3% | 72.0% | |
| Working GPU kernels, 200 unseen KernelBook modules (`results/kernels.md`) | 1.0% | 10.0% | 11.5% | 7.0% |
| Working GPU kernels, 100 KernelBench level 1 tasks | 0.0% | 0.0% | 0.0% | 0.0% |

On kernels BitWalk is level with fine-tuning (+1.5 points, 95% interval -3.0 to +6.0). It beats a wrong plan by 4.5 points
(0.5 to 8.5), but a plan taken from the answer key gives only 10.0%, so the plan itself is not shown to help. No arm solved a
KernelBench task. BitWalk did not improve maths. In writing it beats the untrained model, but so does plain fine-tuning, and
a plan made for another prompt does as well (about even in direct comparisons). The gain is from training, not from the plan.
The writing judge is a 4B model that picks the story matching the prompt 73.5% of the time.

**Story arcs chosen with a self-written rubric** (`bitwalk/rubric_planner.py`, `results/open_ended_rubric.md`). The builder writes three criteria for each prompt. A small critic,
trained on the builder's own grades, scores 64 arcs of up to 16 moves (anchor, escalate, shift, stop); arcs like known clichés lose
points; the best one becomes one soft token. 128 unseen prompts, judged blind in both orders by the 4B model:

| Comparison | First one wins | 95% interval | 96 stories | 32 dilemmas |
|---|---:|---:|---:|---:|
| BitWalk-Rubric vs normal model | 66.8% | 58.6 to 74.6 | 81.2% | 23.4% |
| BitWalk-Rubric vs plain fine-tuned | 48.8% | 40.2 to 57.4 | 52.1% | 39.1% |
| BitWalk-Rubric vs wrong plan | 53.1% | 44.5 to 61.7 | 51.0% | 59.4% |
| Plain fine-tuned vs normal model | 65.6% | 57.0 to 74.2 | 82.3% | 15.6% |

**The goal was to beat both plain fine-tuning and wrong plans, and it does not.** Both intervals include 50%. The model does follow its arc a little:
31.2% of beats match, against 26.6% for a wrong plan (+4.6 points, 0.6 to 8.6) and 24.4% for plain fine-tuning (+6.7, 3.1 to 10.3).
The rubric is the weak part: the critic agrees with the builder's own grades on only 55.5% of unseen pairs (chance is 50%). All
training texts are stories, and on the dilemmas every trained arm we compared with the normal model loses to it. The same 4B model labels the beats and judges.

**Long-horizon planning: Tower of Hanoi** (`results/long_horizon.md`). A small planner proposes 15 moves, one int64 carries
them to the LLM, the rules play them, and the loop plans again. The rules only tell legal from illegal, not whether a move
helps. Training uses 3 to 10 disks. Share of 16 starts solved per size:

| Arm | 8 disks (255 moves) | 9 (511) | 10 (1,023) | 11 (2,047) | 12 (4,095) | 14 (16,383) |
|---|---:|---:|---:|---:|---:|---:|
| LLM plans alone, one try | 75% | 50% | 19% | 0% | 0% | 0% |
| LLM plans alone, 8 tries and a vote | 88% | 81% | 19% | 12% | 6% | 0% |
| BitWalk: planner + soft token + LLM | 100% | 100% | 100% | 100% | 100% | 100% |
| Control: same planner, plan as text | 100% | 100% | 100% | 100% | 100% | 100% |
| Control: same planner, no LLM | 100% | 100% | 100% | 100% | 100% | 100% |

The loop runs over 16,000 moves without an error, always on the shortest route. The planner deserves the credit: it learned
from perfect solutions of this one puzzle, and it scores the same without the LLM. The LLM only copies the plan, so this is
not latent reasoning. A simple known rule also solves every size. In a first run the planner failed at 12 disks because it
had always seen empty slots in front of the disks (`results/long_horizon_no_spare_slots.md`); two spare slots fixed that.

**Tree search inside hidden thoughts** (`results/latent_tree_search.md`). Here nothing outside the LLM plans or checks. At each of
4 ticks the LLM draws 8 `int64` thoughts from its own hidden state, a learned value head scores them, thoughts like rejected
ones lose points, and the best 2 go on (`bitwalk/latent_tree.py`). Problems are made in the style of ProsQA (which of two classes?
guessing gives 50%) and of state tracking (sums that wrap at 10, guessing gives 10%). Training uses 2 to 4 steps.

| Arm | Deduction, 2-4 steps | Deduction, 5-6 | Tracking, 2-4 | Tracking, 5-6 | Tokens written | ms per problem |
|---|---:|---:|---:|---:|---:|---:|
| Direct answer | 54.7% | 49.2% | 10.4% | 10.2% | 1.0 | 23 |
| Text chain-of-thought | 100.0% | 100.0% | 93.8% | 9.8% | 7.7 | 86 |
| Vanilla Coconut | 99.7% | 89.8% | 9.4% | 8.6% | 1.0 | 64 |
| BitWalk-Coconut, one path | 99.7% | 84.8% | 9.9% | 9.0% | 1.0 | 65 |
| BitWalk-Tree, 8 thoughts, keep 2 | 100.0% | 87.9% | 10.4% | 9.4% | 1.0 | 67 |
| Control: constant pause tokens | 100.0% | 87.1% | 9.1% | 10.9% | 1.0 | 23 |

The tree does not help. Constant pause tokens, which carry no thought, score the same and are about three times faster. Giving the LLM the
thoughts of another question, or picking branches at random, does not lower the score either, so it ignores what the
thoughts say. The jump over the direct answer comes from the training schedule, which takes written steps away one by one.
Written thinking is best on both tasks, and no hidden-thought arm learned to track sums.

A second test (`results/latent_reasoning.md`) follows a chain through a shuffled map, with one thought per step. Mean over 1 to
12 steps: written 100.0%, free vectors 72.3%, the same schedule with no thinking at all 71.2%, pause tokens 70.3%, BitWalk
thoughts 70.1%, direct answer 48.1%. Again the hidden thoughts add nothing.

**Training that forces the model to use its thoughts** (`--must_use`). Two things change. Once thinking starts, the question
is hidden from every later token, so only the thoughts can carry it; the map stays visible. And a written step is only taken
away once the current stage is learned (loss below 0.1). Same chain test, 3,000 steps, a quarter of the learning rate:

| Arm (`results/latent_reasoning_must_use.md`, `..._seed1.md`) | Mean, 1-12 steps | 16 steps, never trained | With another question's thoughts |
|---|---:|---:|---:|
| Hidden thoughts, free vectors | 100.0% / 100.0% | 100% / 100% | 6.0% / 4.9% |
| Hidden thoughts, one BitWalk `int64` each | 100.0% / 100.0% | 100% / 100% | 6.0% / 4.9% |
| No thinking, written steps taken away | 41.2% / 40.8% | 0% / 0% | |

Two seeds, 256 unseen maps per length; guessing gives 5%. The model now uses its thoughts: with another question's thoughts
it falls to guessing. Both kinds of thought beat the best no-thinking score of any run (71.2%, above). An `int64` thought
does as well as a free vector of 256 numbers, not better. Limits: this is one simple made-up task, the script gives the model one
thought per step, and written thinking also scores 100%. Hiding the question is not what
makes the difference: with the question left visible (`--show_question`, one seed) the scores are the same, 100.0%, 100% and 6.0%
(`results/latent_reasoning_question_visible.md`). What is left is the staged schedule, the noise-free choices and the lower rate; these
were not separated.

Three failures came first. With a fixed schedule and noisy `int64` choices every hidden-thought arm stayed at guessing
(`results/latent_reasoning_must_use_first_try.md`). At the full learning rate the `int64` arm passed 11 of 12 stages, then
collapsed to 6.0% (`results/latent_reasoning_must_use_full_rate.md`). The lower rate was chosen by training loss alone. The
`int64` choices are now made without noise, unlike in the two older tests above.

The tree test with this training fails (`results/latent_tree_search_must_use.md`): BitWalk-Tree gets 4.7% on 2-4 step deduction, one
`int64` path 3.1%, free vectors 97.7% and pause tokens 98.7%. In 3,000 steps the `int64` arms took away only one written step
of deduction, and no arm learned even the written steps of tracking.

**The tree in two stages** (`results/tree_decoupled_must_use.md`). First a single `int64` path is trained for 12,000 steps, then it is
frozen and only the value head is trained. 256 unseen problems per task and length:

| Arm | Deduction, 2-4 steps | Deduction, 5-6, never trained | Tracking, 2-4 | Tracking, 5-6 |
|---|---:|---:|---:|---:|
| Stage 1: one path | 99.2% | 82.4% | 0.0% | 0.0% |
| Stage 2: tree, value head picks 2 of 8 | 99.3% | 82.4% | 0.0% | 0.0% |
| Control: tree, 2 of 8 at random | 99.0% | 82.0% | 0.0% | 0.0% |
| Control: one path, another question's thoughts | 4.9% | 4.9% | 0.0% | 0.0% |

Longer training fixes the single path: it solves deduction and depends on its own thoughts. The tree adds nothing (+0.1 and +0.0
points over both tasks), and random branches do as well as the value head. The two paths always differ, but on 5-6 steps a right one
exists for only 0.9 points more of the problems, so there is almost nothing to pick. Tracking never passed the first stage, so
0% there means that the training failed, not that search was tested.

![The main benchmarks: the model alone, BitWalk and the strongest simple control](results/figures/fig5_all_results.png)

**Overall.** Search with a rule checker makes a small model far better at puzzles. The soft token carries the plan to
the model, but nothing here shows it beats writing the plan as text. Hidden `int64` thoughts can carry a chain of simple steps when
training forces the model to use them. That is shown on two made-up tasks (following a chain, and deduction). On a third, tracking sums, it failed.
Story arcs scored with a self-written rubric do not beat plain fine-tuning.

### Reproduce

The data is not included. PPNL, Boxoban with its A* solutions, WritingPrompts, KernelBench and KernelBook go in `data/`;
MATH is read from the Hugging Face cache. Each script's header names its source.

```bash
.venv/bin/python scripts/bench_ppnl.py
.venv/bin/python scripts/bench_boxoban_search.py && .venv/bin/python scripts/bench_boxoban.py
.venv/bin/python scripts/pipeline.py          # needs the two Boxoban runs above
.venv/bin/python scripts/bench_math.py
.venv/bin/python scripts/bench_writing.py --judge path/to/a/local/chat/model
.venv/bin/python scripts/bench_kernels.py     # runs generated code in a bubblewrap sandbox
.venv/bin/python scripts/bench_hybrid_sketch_extension.py --read_steps 8000 --out results/hybrid_sketch_extension_long
.venv/bin/python scripts/bench_novelty_discovery.py    # needs the PPNL run above
.venv/bin/python scripts/bench_hypernet_and_context.py
.venv/bin/python scripts/bench_long_horizon.py    # ~70 min
.venv/bin/python scripts/bench_latent_tree_search.py    # ~65 min
.venv/bin/python scripts/bench_latent_reasoning.py    # ~55 min
.venv/bin/python scripts/bench_latent_reasoning.py --must_use --steps 3000 --rate 0.25 --out results/latent_reasoning_must_use    # ~40 min
.venv/bin/python scripts/bench_latent_reasoning.py --must_use --show_question --steps 3000 --rate 0.25 --out results/latent_reasoning_question_visible    # ~40 min
.venv/bin/python scripts/bench_latent_tree_search.py --must_use --steps 3000 --rate 0.25 --out results/latent_tree_search_must_use    # ~40 min
.venv/bin/python scripts/bench_tree_decoupled.py    # two-stage tree
.venv/bin/python scripts/bench_kv_graph.py    # ~72 min
.venv/bin/python scripts/bench_variable_halt.py    # ~50 min
.venv/bin/python scripts/bench_open_ended_rubric.py --judge path/to/a/local/chat/model
.venv/bin/python scripts/make_figures.py      # draws results/figures/ from the saved results
```

## Not shown yet

The swarm and engram modules have unit tests on small inputs only; nothing here measures them inside a real LLM. All
results are on a 0.5B model and, except the forced hidden thoughts (two seeds), one seed. The kernel judge runs generated code in the same process as its checks, so code
written to cheat could fake a pass; no such case was looked for.

The paper with the theory, diagrams and all results is [paper/main.pdf](paper/main.pdf) (source: `paper/main.tex`).

## License

Proprietary - All Rights Reserved. See [LICENSE](LICENSE).
