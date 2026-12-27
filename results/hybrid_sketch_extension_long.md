# Plans beyond 32 moves in Python tasks

| Arm | Pass@1 | Names and constant right | Plan copied exactly | Context + output tokens | ms per task, batch 1 |
|---|---:|---:|---:|---:|---:|
| Base, direct answer | 0.0% | 100.0% |  | 606 | 2543 |
| Base + text chain of thought | 0.0% | 100.0% |  | 629 | 3169 |
| Control: symbolic search alone, no LLM | 0.0% | 0.0% | 100.0% | 0 | 1077 |
| Flat one-shot BitWalk, 1 int64 | 0.0% | 100.0% | 96.9% | 108 | 1301 |
| BitWalk-Extend, soft tokens only | 52.3% | 100.0% | 57.0% | 126 | 2496 |
| BitWalk-Hybrid, soft tokens + text anchors | 57.0% | 100.0% | 64.6% | 130 | 1537 |
| Control: same search, plan as text | 91.4% | 100.0% | 100.0% | 164 | 1764 |

The architect finds a verified plan for 88.3% of the tasks, on average 1.13 times the shortest length, with 15.7 segments banned and redrawn per sketch. The search is random and draws new routes for each arm, so the share of tasks with a plan differs by a few points.
Two rows are 0% by construction: a search without an LLM writes no Python, and 31 moves cannot cover a route of 36 or more. Plain breadth-first search over the whole maze also finds every route.
128 unseen tasks; 600 steps x 16 for the two arms that see the map, 8000 x 16 for the latent readers, 2666 x 16 for the text reader; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 113 minutes.
The times were taken under a 2-core CPU limit; `hybrid_sketch_extension.md` has the times without it.
