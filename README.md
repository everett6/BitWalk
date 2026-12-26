# BitWalk

Packs a plan of up to 32 two-bit moves into one `int64`, embeds it with rotary superposition, and feeds it to a
language model as a single soft token.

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

**Overall.** Search with a rule checker makes a small model far better at puzzles. The soft token carries the plan to
the model, but nothing here shows it beats writing the plan as text, or that it makes the model reason better.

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
```

## Not shown yet

The hypernetwork, recurrent context, swarm and engram modules have unit tests on small inputs only. Nothing here
measures them inside a real LLM or on long contexts yet; the scripts for that, for plans beyond 32 moves and for finding a
second route are included, but their results are not published yet. All results are one seed on a 0.5B model.

## License

Proprietary - All Rights Reserved. See [LICENSE](LICENSE).
