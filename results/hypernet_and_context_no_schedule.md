# Weight sliders: plan channel and long-context memory

## Sliders against the soft token (12-move plans, unseen)

| Arm | Pass@1 | Steps to 95% (dev) | Channel parameters | LoRA parameters | Channel size (MB) | Peak training VRAM (MB) | Peak eval VRAM (MB) | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Soft token + LoRA | 100.0% | 900 | 1,181,568 | 1,081,344 | 4.5 | 3519 | 1138 | 190 |
| Weight sliders + LoRA | 96.9% | 1200 | 889,344 | 1,081,344 | 25.5 | 3470 | 1138 | 228 |
| Soft token only | 14.1% | not reached | 1,181,568 | 0 | 4.5 | 3287 | 1148 | 150 |
| Weight sliders only | 18.0% | not reached | 889,344 | 0 | 25.5 | 3259 | 1139 | 187 |

128 test plans, 1500 steps x batch 16, seed 0.

## Rules from the first chunk, asked at the end

| Arm | Context tokens | Rule retention | Peak VRAM (MB) | Read + query (ms) | Query after reading (ms) |
|---|---:|---:|---:|---:|---:|
| Recurrent sliders, 32 numbers | 512 | 8.6% | 1028 | 33 | 17 |
| Recurrent sliders, 32 numbers | 2,048 | 9.4% | 1028 | 87 | 18 |
| Recurrent sliders, 32 numbers | 8,192 | 8.6% | 1028 | 297 | 17 |
| Recurrent sliders, 32 numbers | 16,384 | 11.7% | 1028 | 489 | 15 |
| Full KV cache, trained | 512 | 100.0% | 1034 | 26 | 13 |
| Full KV cache, trained | 2,048 | 100.0% | 1106 | 60 | 19 |
| Full KV cache, trained | 8,192 | 100.0% | 1392 | 215 | 19 |
| Full KV cache, trained | 16,384 | 100.0% | 1774 | 542 | 33 |
| Full KV cache, no training | 512 | 100.0% | 1034 | 27 | 14 |
| Full KV cache, no training | 2,048 | 100.0% | 1106 | 51 | 14 |
| Full KV cache, no training | 8,192 | 100.0% | 1392 | 201 | 17 |
| Full KV cache, no training | 16,384 | 99.2% | 1774 | 510 | 32 |
| Control: no memory | 512 | 11.7% | 1010 | 15 | 15 |
| Control: no memory | 2,048 | 7.8% | 1010 | 17 | 17 |
| Control: no memory | 8,192 | 10.2% | 1010 | 15 | 15 |
| Control: no memory | 16,384 | 12.5% | 1011 | 16 | 16 |

Chance is 10%. The model alone takes 1010 MB of the VRAM. 128 streams per length, 1500 steps x at most 4096 tokens, training streams of at most 2,048 tokens, seed 0.
