# Thinking in small layers of their own

## sums

| Pass@1 | 4 steps | 8 steps | 16 steps, never trained | 32 steps, never trained | 64 steps, never trained | Tokens written | ms per problem | ms per hidden step | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coconut_continuous_loop` | 100.0% | 100.0% | 100.0% | 100.0% | 99.6% | 3 | 63 | 0.41 | 1,519 |
| `bitwalk_core_1path` | 99.2% | 99.6% | 99.2% | 98.8% | 98.0% | 3 | 63 | 0.40 | 1,487 |
| Control: `coconut_continuous_loop`, another problem's thoughts | 14.1% | 10.9% | 10.9% | 11.7% | 13.7% | | | | |
| Control: `bitwalk_core_1path`, another problem's thoughts | 14.1% | 10.9% | 10.5% | 12.1% | 13.7% | | | | |

| Thoughts that still say the right step, 64-step problems | Step 4 | Step 8 | Step 16 | Step 32 | Step 64 |
|---|---:|---:|---:|---:|---:|
| `coconut_continuous_loop` | 99.6% | 99.6% | 99.6% | 99.6% | 99.6% |
| `bitwalk_core_1path` | 98.0% | 98.0% | 98.0% | 98.0% | 98.0% |

256 unseen problems per column. A guess is right about 5% of the time on chain, 10% on sums and 33% on traps. Time and memory: one problem at a time at the longest length, with the LLM's passes; memory includes the LLM.
Core: 8.0 million weights without the training-only heads, 2 registers of 64 bits, 4 layers, width 256; it reads the prompt's states from the one LLM pass at every step. Tree: 8 branches, keeps 4. The number of steps is given to every arm.
6000 steps x 32 per arm on the same problems; Qwen/Qwen2.5-Coder-0.5B-Instruct, frozen for the core arms, LoRA for the first two; seed 0; 17 minutes of training, without the head that scores paths.
