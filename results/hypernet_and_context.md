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

| Arm | Context tokens | Retention, 4 rules | Retention, 1 rule | Peak VRAM (MB) | Read + query (ms) | Query after reading (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Recurrent sliders, 32 numbers | 512 | 32.8% | 100.0% | 1028 | 26 | 13 |
| Recurrent sliders, 32 numbers | 2,048 | 32.8% | 100.0% | 1028 | 66 | 12 |
| Recurrent sliders, 32 numbers | 8,192 | 41.4% | 100.0% | 1028 | 231 | 13 |
| Recurrent sliders, 32 numbers | 16,384 | 32.0% | 100.0% | 1028 | 453 | 13 |
| Full KV cache, trained | 512 | 100.0% | 100.0% | 1034 | 25 | 12 |
| Full KV cache, trained | 2,048 | 100.0% | 100.0% | 1110 | 51 | 12 |
| Full KV cache, trained | 8,192 | 100.0% | 100.0% | 1393 | 212 | 17 |
| Full KV cache, trained | 16,384 | 100.0% | 100.0% | 1774 | 539 | 32 |
| Full KV cache, no training | 512 | 100.0% | 100.0% | 1034 | 21 | 10 |
| Full KV cache, no training | 2,048 | 100.0% | 100.0% | 1110 | 46 | 10 |
| Full KV cache, no training | 8,192 | 100.0% | 100.0% | 1393 | 199 | 16 |
| Full KV cache, no training | 16,384 | 100.0% | 100.0% | 1774 | 507 | 31 |
| Control: no memory | 512 | 14.1% | 3.1% | 1010 | 11 | 11 |
| Control: no memory | 2,048 | 9.4% | 9.4% | 1010 | 11 | 11 |
| Control: no memory | 8,192 | 10.2% | 11.7% | 1010 | 11 | 11 |
| Control: no memory | 16,384 | 11.7% | 14.1% | 1011 | 11 | 11 |

Chance is 10%. The model alone takes 993 MB of the VRAM. 128 streams per length, 6000 steps x at most 4096 tokens, training streams grow from one rule in 64 tokens to four rules in 2,048, seed 0.
