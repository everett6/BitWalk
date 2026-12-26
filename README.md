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
On a clean machine use `pip install -r requirements.txt` instead.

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
recovers 100% of paths in every tested setting, and is lossless while `4T <= 2D`. Use `mode="theta"` for the original.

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

## Not shown yet

The hypernetwork, recurrent context, swarm, GRPO and engram modules have unit tests on small inputs only. Nothing here
measures them inside a real LLM, on long contexts, or on real code or kernel tasks.

## License

MIT, see [LICENSE](LICENSE).
