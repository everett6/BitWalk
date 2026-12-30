# Thinking in small layers of their own

## chain

| Pass@1 | 4 steps | 8 steps | 16 steps, never trained | 32 steps, never trained | 64 steps, never trained | Tokens written | ms per problem | ms per hidden step | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coconut_continuous_loop` | 100.0% | 100.0% | 100.0% | 100.0% | 99.6% | 2 | 53 | 0.39 | 1,503 |
| `bitwalk_core_1path` | 100.0% | 100.0% | 100.0% | 98.8% | 99.2% | 2 | 52 | 0.39 | 1,473 |
| Control: `coconut_continuous_loop`, another problem's thoughts | 2.7% | 1.2% | 3.1% | 3.9% | 2.3% | | | | |
| Control: `bitwalk_core_1path`, another problem's thoughts | 2.7% | 1.2% | 3.1% | 3.9% | 2.3% | | | | |

| Thoughts that still say the right step, 64-step problems | Step 4 | Step 8 | Step 16 | Step 32 | Step 64 |
|---|---:|---:|---:|---:|---:|
| `coconut_continuous_loop` | 99.6% | 99.6% | 99.6% | 99.6% | 99.6% |
| `bitwalk_core_1path` | 99.2% | 99.2% | 99.2% | 99.2% | 99.2% |

256 unseen problems per column. A guess is right about 5% of the time on chain, 10% on sums and 33% on traps. Time and memory: one problem at a time at the longest length, with the LLM's passes; memory includes the LLM.
Core: 8.0 million weights without the training-only heads, 2 registers of 64 bits, 4 layers, width 256; it reads the prompt's states from the one LLM pass at every step. Tree: 8 branches, keeps 4. The number of steps is given to every arm.
4000 steps x 32 per arm on the same problems; Qwen/Qwen2.5-Coder-0.5B-Instruct, frozen for the core arms, LoRA for the first two; seed 0; 8 minutes of training, without the head that scores paths.
