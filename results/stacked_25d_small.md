# 2.5D stacked thoughts: rooms first, then moves

| Arm | Pass@1 | 36-40 moves | 41-44 moves | 45-48 moves | Pass@1, any length from 4 moves | Mean share of the route before the first error | Tokens written | ms per maze |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat chain, 2 moves per thought | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.1% | 70 | 1020 |
| Flat chain, 2 moves and the cell reached | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.0% | 65 | 959 |

| Are the int64 thoughts right? | Macro thought | Micro thoughts | Micro thoughts, any length | All micro thoughts of a maze | Answer copies its own thoughts |
|---|---:|---:|---:|---:|---:|
| Flat chain, 2 moves per thought | - | 9.4% | 6.6% | 0.0% | 0.0% |
| Flat chain, 2 moves and the cell reached | - | 10.2% | 7.8% | 0.0% | 0.0% |

128 unseen 16x16 mazes (16 rooms, each one winding corridor, joined by doors) with exactly one route of 36 to 48 moves through 5 to 9 rooms. A pass needs every move right. A breadth-first search solves all of them. Each arm trained on the same mazes with the true routes as targets: 12000 steps x 8; Qwen/Qwen2.5-Coder-0.5B-Instruct; seed 0; 86 minutes. The written answer of the thinking arms cannot see the map or the question; the micro plane cannot see the question. Half of the training mazes have routes of any length from 4 moves on; for the other half the lower limit rises to 36 over the first 60%. The any-length column is a second set of unseen mazes. The text arm writes every cell it crosses. The flat chain sees map and question while it thinks, and the text arm sees both all the time. A follow-up, made after the chain with 8 moves per thought had failed on the same test mazes.
