# The swarm bus and the N-gram memory inside a real LLM

| Two agents, 16 private facts each | Right answers | Right requests (first packet) | Right replies (second packet) | Facts per agent at the end of training |
|---|---:|---:|---:|---:|
| Swarm, two rounds of int64 packets | 100.0% | 100.0% | 100.0% | 16 |
| Control: packets of another pair | 1.2% | 100.0% | 5.5% | 16 |
| One agent that sees all 32 facts (upper bound) | 100.0% | - | - | 16 |

| 5,000 made-up API signatures | Whole signature right, new wording | Whole signature right, training wording | Trained numbers on the GPU | Table in CPU memory (MB) |
|---|---:|---:|---:|---:|
| LLM alone | 0.0% | 0.0% | 0 | 0 |
| LoRA fine-tuning | 3.9% | 38.3% | 1,081,344 | 0 |
| LoRA fine-tuning, 10 x the learning rate | 3.1% | 93.0% | 1,081,344 | 0 |
| Engram table, frozen LLM | 89.1% | 100.0% | 303,104 | 64 |
| Control: engram with its rows shuffled | 0.0% | 0.0% | 303,104 | 64 |

128 pairs of agents (two questions each, numbers 10 to 99, so guessing gives 1%) and 128 random signatures out of 5,000. Each trained signature arm: 4000 steps x 64 over all 5,000; the LLM itself stays frozen in the engram arm. Recall of stored facts is measured, not new ones: nobody can know a made-up signature that was never stored. Swarm: 8000 steps x 16 pairs, a quarter of that for the upper bound. Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 60 minutes. The engram table learns at rate 0.2, picked from 0.01, 0.05 and 0.2 by training loss in short trials. The swarm's scheme (ask for a letter, reply with the number) is taught with the right packets as targets; at the test the agents write their own.
