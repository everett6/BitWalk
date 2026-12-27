# Plans beyond 32 moves in Python tasks

| Arm | Pass@1 | Names and constant right | Plan copied exactly | Context + output tokens | ms per task, batch 1 |
|---|---:|---:|---:|---:|---:|
| Base, direct answer | 0.0% | 99.2% |  | 616 | 1527 |
| Base + text chain of thought | 0.0% | 100.0% |  | 633 | 1881 |
| Control: symbolic search alone, no LLM | 0.0% | 0.0% | 100.0% | 0 | 371 |
| Flat one-shot BitWalk, 1 int64 | 0.0% | 100.0% | 4.7% | 108 | 778 |
| BitWalk-Extend, soft tokens only | 0.0% | 100.0% | 0.0% | 127 | 1445 |
| BitWalk-Hybrid, soft tokens + text anchors | 0.0% | 100.0% | 0.0% | 130 | 1428 |
| Control: same search, plan as text | 91.4% | 100.0% | 100.0% | 164 | 1408 |

The architect finds a verified plan for 88.3% of the tasks, on average 1.13 times the shortest length, with 15.7 segments banned and redrawn per sketch. The search is random and draws new routes for each arm, so the share of tasks with a plan differs by a few points.
Two rows are 0% by construction: a search without an LLM writes no Python, and 31 moves cannot cover a route of 36 or more. Plain breadth-first search over the whole maze also finds every route.
128 unseen tasks; 600 steps x 16 for the two arms that see the map, 1200 x 16 for the latent readers, 400 x 16 for the text reader; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 30 minutes.
