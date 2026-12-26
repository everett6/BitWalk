| Arm | Pass@1 | Moves correct | KL vs true token | Latency (ms) | Peak eval VRAM (GB) | Prompt tokens |
|---|---:|---:|---:|---:|---:|---:|
| 1 base, no token | 0.0% | 0.0% | 8.91 | 223 | 1.14 | 24 |
| 2 zeroed token | 0.0% | 29.5% | 8.18 | 144 | 1.13 | 25 |
| 3 random int64 token | 0.0% | 27.6% | 9.35 | 145 | 1.13 | 25 |
| 4 true int64 token | 100.0% | 100.0% | 0.00 | 145 | 1.13 | 25 |
| 5 clue as text | 100.0% | 100.0% | 0.00 | 145 | 1.14 | 36 |

Peak training VRAM: latent 6.68 GB, text 3.49 GB
