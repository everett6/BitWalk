# Fused kernels and CUDA Graph capture in the thinking core

| One operation, ms | PyTorch, forward | Fused, forward | PyTorch, forward + backward | Fused, forward + backward |
|---|---:|---:|---:|---:|
| Logits to int64 (`fused_ste_bitpack`) | 0.180 | 0.016 | 0.256 | 0.086 |
| Int64 to rotary vector (`fused_int64_rope_embed`) | 0.063 | 0.015 | 0.240 | 0.076 |

## 1 problem at a time

| ms per core step (reserved MB) | 16 steps, thinking | 32 steps, thinking | 64 steps, thinking | 16 steps, training | 32 steps, training | 64 steps, training |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch eager | 2.25 (56) | 2.26 (56) | 2.22 (56) | 5.18 (104) | 5.09 (106) | 5.07 (112) |
| Triton kernels | 2.05 (56) | 2.01 (56) | 2.00 (56) | 4.71 (106) | 4.69 (108) | 4.84 (112) |
| CUDA Graph | 0.46 (96) | 0.45 (96) | 0.45 (98) | 1.23 (288) | 1.21 (404) | 1.20 (638) |
| Triton + CUDA Graph | 0.41 (96) | 0.40 (96) | 0.40 (96) | 1.15 (286) | 1.15 (406) | 1.14 (638) |

## 8 problems at a time

| ms per core step (reserved MB) | 16 steps, thinking | 32 steps, thinking | 64 steps, thinking | 16 steps, training | 32 steps, training | 64 steps, training |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch eager | 2.25 (56) | 2.21 (56) | 2.22 (58) | 4.97 (122) | 4.94 (138) | 5.08 (168) |
| Triton kernels | 2.02 (56) | 2.01 (56) | 2.00 (58) | 4.71 (122) | 4.73 (138) | 4.79 (168) |
| CUDA Graph | 0.49 (94) | 0.48 (98) | 0.47 (100) | 1.32 (338) | 1.32 (462) | 1.28 (728) |
| Triton + CUDA Graph | 0.44 (94) | 0.43 (98) | 0.43 (100) | 1.23 (336) | 1.22 (468) | 1.21 (722) |

NVIDIA GeForce RTX 5070; core with 4 layers, width 256, 2 registers, BF16; prompt of 140 tokens; median of 5 runs after 3 to compile and record. Thinking: no gradients. Training: forward and backward through all steps, without the LLM and the optimizer. Single operations: 64 thoughts at once.
