# Key-value node graph: rules kept over 16,384 tokens

| Memory | Place of the rules | 1 rule | 4 rules | 8 rules | Memory size (MB) | Peak VRAM (MB) | Read (ms) | Query (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full KV cache, no training | rules in the first chunk | 100.0% | 100.0% | 99.2% | 192.00 | 1766 | 477 | 31 |
| Full KV cache, no training | rules spread over the stream | 100.0% | 97.7% | 97.7% | 192.00 | 1766 | 477 | 31 |
| KV node graph, no edges | rules in the first chunk | 100.0% | 99.2% | 85.9% | 3.38 | 1049 | 381 | 13 |
| KV node graph, no edges | rules spread over the stream | 100.0% | 100.0% | 99.2% | 3.38 | 1049 | 381 | 13 |
| KV node graph + BitWalk edges | rules in the first chunk | 95.3% | 89.8% | 64.8% | 3.38 | 1049 | 388 | 13 |
| KV node graph + BitWalk edges | rules spread over the stream | 92.2% | 96.9% | 89.8% | 3.38 | 1049 | 388 | 13 |
| Control: same graph, random nodes | rules in the first chunk | 16.4% | 17.2% | 10.2% | 3.38 | 1055 | 401 | 14 |
| Control: same graph, random nodes | rules spread over the stream | 9.4% | 10.9% | 8.6% | 3.38 | 1055 | 401 | 14 |
| Recurrent sliders, 32 numbers | rules in the first chunk | 100.0% | 30.5% | 27.3% | 0.00 | 1034 | 450 | 13 |
| Recurrent sliders, 32 numbers | rules spread over the stream | 100.0% | 36.7% | 26.6% | 0.00 | 1034 | 450 | 13 |
| Control: no memory | rules in the first chunk | 8.6% | 9.4% | 12.5% | 0.00 | 1015 | 0 | 11 |
| Control: no memory | rules spread over the stream | 15.6% | 7.0% | 12.5% | 0.00 | 1015 | 0 | 11 |

Chance is 10%. 128 streams per cell, one question each. Peak VRAM is for one stream and includes the model (992 MB). Training: 6000 steps for the sliders, 3000 for each graph, at most 4096 tokens per step, up to 8 rules and streams of at most 4,096 tokens, both places mixed; seed 0. A chunk border can cut through a spread rule.
