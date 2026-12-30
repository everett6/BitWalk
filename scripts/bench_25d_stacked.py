"""Do two planes of hidden thoughts (rooms, then moves inside each room) beat one flat chain on long mazes?

A 16x16 maze of 16 rooms, each filled by one winding corridor and joined by doors; one route of 36 to 48 moves through 5 to 9 rooms. All arms are LoRA-trained on the same mazes for the
same number of steps and learn from the true route: the text arm writes it down, the thinking arms get it as the target of
each int64. At test time nothing outside the LLM plans or checks.

The written answer of both thinking arms sees only the int64 thoughts, never the map or the question. The micro plane sees the
map, but not the question. The flat chain keeps seeing the question while it thinks, because it has no upper plane to carry it.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import finished_arms, fit, load_lm, out_path, save, timed  # noqa: E402

from bitwalk.stacked_25d import Stacked25DReasoner, macro_symbols, micro_symbols, number  # noqa: E402

SIZE, ROOM = 16, 4
STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right
WORDS = ("U", "D", "L", "R")
ROOMS = "ABCDEFGHIJKLMNOP"
FLAT, SMALL = 8, 2  # moves per thought of the flat chain, and with --small
SHORTEST, LONGEST = 36, 48


def tree(rng: random.Random) -> list[tuple[int, int, int]]:
    """Random depth-first tree of the 16 rooms: (room y, room x, direction) for each door."""
    at = [(rng.randrange(4), rng.randrange(4))]
    seen, doors = set(at), []
    while at:
        y, x = at[-1]
        free = [(y + dy, x + dx, d) for d, (dy, dx) in enumerate(STEPS) if 0 <= y + dy < 4 and 0 <= x + dx < 4 and (y + dy, x + dx) not in seen]
        if not free:
            at.pop()
            continue
        ny, nx, d = rng.choice(free)
        doors.append((y, x, d))
        seen.add((ny, nx))
        at.append((ny, nx))
    return doors


def corridor(rng: random.Random) -> list[int]:
    """Order in which one winding corridor visits all 16 cells of a room."""

    def go(path: list[int]) -> list[int] | None:
        if len(path) == ROOM * ROOM:
            return path
        y, x = divmod(path[-1], ROOM)
        for dy, dx in rng.sample(STEPS, 4):
            cell = (y + dy) * ROOM + x + dx
            if 0 <= y + dy < ROOM and 0 <= x + dx < ROOM and cell not in path and (found := go([*path, cell])):
                return found
        return None

    while not (found := go([rng.randrange(ROOM * ROOM)])):
        pass
    return found


class Maze(NamedTuple):
    corridors: list[list[int]]  # per room, its cells in corridor order
    doors: list[dict[int, int]]  # per room, direction -> cell of the room that the door is in
    start: int  # cell of the whole maze, 0..255
    goal: int
    legs: list[tuple[int, list[int]]]  # the only route as (room, moves until the next room)


def maze(rng: random.Random, shortest: int = SHORTEST, rooms: int = 5) -> Maze:
    """``shortest`` moves and ``rooms`` are lower limits, which training lowers at first."""
    while True:
        corridors, doors = [corridor(rng) for _ in range(16)], [{} for _ in range(16)]
        near = [[] for _ in range(SIZE * SIZE)]  # (next cell, direction)

        def join(y: int, x: int, d: int) -> None:
            a, b = y * SIZE + x, (y + STEPS[d][0]) * SIZE + x + STEPS[d][1]
            near[a].append((b, d))
            near[b].append((a, d ^ 1))

        for room, path in enumerate(corridors):
            for a, b in zip(path, path[1:]):
                d = STEPS.index((b // ROOM - a // ROOM, b % ROOM - a % ROOM))
                join(room // 4 * ROOM + a // ROOM, room % 4 * ROOM + a % ROOM, d)
        for y, x, d in tree(rng):
            along, edge = rng.randrange(ROOM), (0, ROOM - 1, 0, ROOM - 1)[d]
            cy, cx = (edge, along) if d < 2 else (along, edge)
            join(y * ROOM + cy, x * ROOM + cx, d)
            doors[y * 4 + x][d] = cy * ROOM + cx
            doors[(y + STEPS[d][0]) * 4 + x + STEPS[d][1]][d ^ 1] = (cy + STEPS[d][0]) % ROOM * ROOM + (cx + STEPS[d][1]) % ROOM
        start = rng.randrange(SIZE * SIZE)
        came, reach = {start: (start, 0)}, [start]
        for cell in reach:
            for new, d in near[cell]:
                if new not in came:
                    came[new] = cell, d
                    reach.append(new)
        for goal in rng.sample(reach, 48):
            legs, cell = [], goal
            while cell != start:
                cell, d = came[cell]
                room = cell // SIZE // ROOM * 4 + cell % SIZE // ROOM
                if not legs or legs[0][0] != room:
                    legs.insert(0, (room, []))
                legs[0][1].insert(0, d)
            end = goal // SIZE // ROOM * 4 + goal % SIZE // ROOM
            # The last room needs at least one move of its own.
            if shortest <= sum(len(m) for _, m in legs) <= LONGEST and rooms <= len(legs) <= 9 and legs[-1][0] == end:
                return Maze(corridors, doors, start, goal, legs)


def hops(legs: list[tuple[int, list[int]]]) -> list[int]:
    """Room-to-room directions: the move that leaves a room is the door it takes."""
    return [moves[-1] for _, moves in legs[:-1]]


def cells_of(m: Maze) -> list[int]:
    """The cell (in its room) that each move of the route starts from."""
    y, x = divmod(m.start, SIZE)
    found = []
    for _, moves in m.legs:
        for d in moves:
            found.append(y % ROOM * ROOM + x % ROOM)
            y, x = y + STEPS[d][0], x + STEPS[d][1]
    return found


def flat_legs(legs: list[tuple[int, list[int]]], size: int = FLAT) -> list[list[int]]:
    route = [d for _, moves in legs for d in moves]
    return [route[i : i + size] for i in range(0, len(route), size)]


def ends(start: int, parts: list[list[int]]) -> list[int]:
    """The cell of the whole maze that each part of the route reaches."""
    found = []
    for moves in parts:
        start += sum(STEPS[d][0] * SIZE + STEPS[d][1] for d in moves)
        found.append(start)
    return found


def report(record: dict) -> str:
    a, lines = record["args"], [
        "| Arm | Pass@1 | 36-40 moves | 41-44 moves | 45-48 moves | Pass@1, any length from 4 moves | Mean share of the route before the first error | Tokens written | ms per maze |",
        "|---|" + "---:|" * 8,
    ]  # fmt: skip
    for name, r in record["results"].items():
        bands = [[p for p, n in zip(r["pass"], record["lengths"]) if lo <= n <= hi] for lo, hi in ((36, 40), (41, 44), (45, 48))]
        cells = [sum(b) / max(len(b), 1) for b in bands]
        lines.append(f"| {name} | {sum(r['pass']) / len(r['pass']):.1%} | " + " | ".join(f"{c:.1%}" for c in cells) + f" | {r['any']:.1%} | {r['prefix']:.1%} | {r['tokens']:.0f} | {r['ms']:.0f} |")  # fmt: skip
    lines += ["", "| Are the int64 thoughts right? | Macro thought | Micro thoughts | Micro thoughts, any length | All micro thoughts of a maze | Answer copies its own thoughts |", "|---|" + "---:|" * 5]
    for name, r in record["results"].items():
        if "micro" in r:
            macro = f"{r['macro']:.1%}" if r["macro"] is not None else "-"
            lines.append(f"| {name} | {macro} | {r['micro']:.1%} | {r['any_micro']:.1%} | {r['chain']:.1%} | {r['copied']:.1%} |")
    minutes = sum(x[-1]["seconds"] for x in record["train_log"].values()) / 60
    lines += [
        "",
        f"{a['n_eval']} unseen 16x16 mazes (16 rooms, each one winding corridor, joined by doors) with exactly one route of 36 to 48 moves through 5 to 9 rooms. A pass needs every move right. A "
        "breadth-first search solves all of them. Each arm trained on the same mazes with the true routes as targets: "
        f"{a['steps']} steps x {a['batch']}; {a['model_id']}; seed {a['seed']}; {minutes:.0f} minutes. The written answer of the "
        "thinking arms cannot see the map or the question; the micro plane cannot see the question. Half of the training mazes have routes of any length from 4 moves on; for the other half the lower limit rises to 36 over the first 60%. The any-length column is a second set of unseen mazes. The text arm writes every cell it crosses. The flat chain sees map "
        "and question while it thinks, and the text arm sees both all the time.",
    ]
    if a.get("small"):
        lines[-1] += " A follow-up, made after the chain with 8 moves per thought had failed on the same test mazes."
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--n_eval", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--small", action="store_true", help=f"only the flat chain with {SMALL} moves per thought, without and with the cell it reaches")
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/stacked_25d", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)
    arms = {
        "Base + text chain of thought": "text",
        "Flat 1D BitWalk, one plane": "flat",
        "2.5D stacked BitWalk, macro + micro planes": "stacked",
    }
    if args.small:
        arms = {f"Flat chain, {SMALL} moves per thought": "flat_small", f"Flat chain, {SMALL} moves and the cell reached": "flat_cell"}
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, list(arms.values()), args.allow_download)
    core = model.get_base_model()
    weight, eos = core.get_input_embeddings().weight, tok.eos_token_id
    ids = lambda text: tok(text, add_special_tokens=False).input_ids  # noqa: E731
    letter, word, cell_name = ([ids(f" {x}")[0] for x in xs] for xs in (ROOMS, WORDS, map(chr, range(97, 113))))
    assert all(len(ids(f" {x}")) == 1 for x in (*ROOMS, *WORDS, *map(chr, range(97, 113))))
    head, room_word, ask, start_word, goal_word, plan, answer = map(ids, ("Maze:", "\nRoom", "\nAnswer:", "\nStart:", "\nGoal:", "\nPlan:", ";"))
    none = ids(" -")[0]
    question = len(start_word) + len(goal_word) + 4 + len(plan)

    def place(cell: int) -> list[int]:
        """Room and cell in the room, one token each."""
        y, x = divmod(cell, SIZE)
        return [letter[y // ROOM * 4 + x // ROOM], cell_name[y % ROOM * ROOM + x % ROOM]]

    def prompt_of(m: Maze) -> list[int]:
        row = list(head)
        for room, path in enumerate(m.corridors):
            row += [*room_word, letter[room], *(cell_name[c] for c in path)]
            row += [cell_name[m.doors[room][d]] if d in m.doors[room] else none for d in range(4)]
        return [*row, *start_word, *place(m.start), *goal_word, *place(m.goal), *plan]

    def tail_of(arm: str, m: Maze) -> list[int]:
        """The answer; the text arm first writes the rooms it will cross and then its walk, cell by cell."""
        parts, route = shape(arm, m.legs), []
        if arm == "text":
            at = iter(cells_of(m))
            route = [letter[room] for room, _ in m.legs]
            for room, moves in m.legs:
                route += [letter[room], *(t for d in moves for t in (cell_name[next(at)], word[d]))]
        return [*route, *ask, *(t for moves in parts for t in (*(word[m] for m in moves), *answer)), eos]

    def shape(arm: str, legs: list) -> list[list[int]]:
        return flat_legs(legs, SMALL if args.small else FLAT) if arm.startswith("flat") else [m for _, m in legs]

    def train(arm: str) -> tuple[Stacked25DReasoner | None, list[dict]]:
        torch.manual_seed(args.seed)
        rng = random.Random(f"train {args.seed}")  # every arm sees the same mazes
        thinker = None if arm == "text" else Stacked25DReasoner(weight, arm.startswith("flat"), cells=arm == "flat_cell")
        waiting: dict[int, list] = {}  # a batch needs the same number of thoughts in every row
        model.set_adapter(arm)
        model.train()

        def loss(step: int) -> Tensor:
            while True:
                # Half of the mazes have any length; for the other half the lower limit rises slowly to the real one.
                hard = min(1.0, step / (0.6 * args.steps)) if rng.random() < 0.5 else 0.0
                item = maze(rng, 4 + round((SHORTEST - 4) * hard), 2 + round(3 * hard))
                group = waiting.setdefault(len(shape(arm, item.legs)), [])
                group.append(item)
                if len(group) == args.batch:
                    break
            rows, group[:] = list(group), []
            prompt = torch.tensor([prompt_of(m) for m in rows], device="cuda")
            tails = [tail_of(arm, m) for m in rows]
            longest = max(map(len, tails))
            tail = torch.tensor([t + [-100] * (longest - len(t)) for t in tails], device="cuda")
            fed = tail[:, :-1].masked_fill(tail[:, :-1] < 0, eos)
            if thinker is None:
                out = core.model(input_ids=torch.cat([prompt, fed], 1), use_cache=False).last_hidden_state[:, prompt.shape[1] - 1 :]
                return F.cross_entropy(core.lm_head(out).float().flatten(0, 1), tail.flatten())
            parts = [shape(arm, m.legs) for m in rows]
            cells = [ends(m.start, ps) if arm == "flat_cell" else [0] * len(ps) for m, ps in zip(rows, parts)]
            micro = torch.tensor([[micro_symbols(p, i == len(ps) - 1, c) for i, (p, c) in enumerate(zip(ps, cs))] for ps, cs in zip(parts, cells)], device="cuda")
            macro = torch.tensor([macro_symbols(hops(m.legs), m.start, m.goal) for m in rows], device="cuda") if arm == "stacked" else None
            loss, cache = thinker.learn(core, prompt, question, macro, micro)
            written = core.model(input_ids=fed, past_key_values=cache, use_cache=True).last_hidden_state[:, len(ask) - 1 :]
            return loss + F.cross_entropy(core.lm_head(written).float().flatten(0, 1), tail[:, len(ask) :].flatten())

        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4}]
        if thinker is not None:
            groups.append({"params": list(thinker.parameters()), "lr": 1e-3})
        return thinker, fit(arm, loss, groups, args.steps)

    tests = [maze(random.Random(f"final {args.seed} {i}")) for i in range(args.n_eval)]
    any_length = [maze(random.Random(f"any {args.seed} {i}"), 4, 2) for i in range(args.n_eval)]

    @torch.no_grad()
    def evaluate(arm: str, thinker: Stacked25DReasoner | None, tests: list[Maze], swapped: bool = False) -> dict:
        """``swapped``: every maze gets the macro thought that the model made for the maze before it."""
        model.eval()
        r = {"pass": [], "prefix": 0.0, "tokens": 0.0, "ms": 0.0}
        good = {"macro": [], "micro": [], "chain": [], "copied": []}

        def write(prompt: Tensor, macro: Tensor | None) -> tuple[list[int], tuple | None]:
            """Greedy text after the prompt or after the thoughts."""
            made, cache, new, thought = [], None, prompt, None
            if thinker is not None:
                thought = thinker.think(core, prompt, question, macro)
                cache, new = thought[2], torch.tensor([ask], device="cuda")
            for _ in range(4 * LONGEST if thinker is None else LONGEST + 40):
                out = core.model(input_ids=new, past_key_values=cache, use_cache=True)
                cache, new = out.past_key_values, core.lm_head(out.last_hidden_state[:, -1:]).argmax(-1)
                made.append(int(new))
                if made[-1] == eos:
                    break
            return made, thought

        prompts = [torch.tensor([prompt_of(m)], device="cuda") for m in tests]
        macros = [thinker.think(core, p, question)[0] for p in prompts] if swapped else [None] * len(tests)
        for i, (_, _, start, goal, legs) in enumerate(tests):
            (made, thought), ms = timed(write, prompts[i], macros[i - 1])
            if thinker is None and ask[-1] in made:
                made = made[made.index(ask[-1]) + 1 :]
            route = [d for _, moves in legs for d in moves]
            walk = [word.index(t) for t in made if t in word]
            right = next((k for k, (a, b) in enumerate(zip(route, walk)) if a != b), min(len(route), len(walk)))
            r["pass"].append(walk == route)
            r["prefix"] += right / len(route) / len(tests)
            r["tokens"] += len(made) / len(tests)
            r["ms"] += ms / len(tests)
            if thought is not None:
                own, micro, _ = thought
                symbols = thinker.codec.unpack_int64(micro).tolist()
                parts = [s[: number(s[16:18]) + 1] for s in symbols]
                truth = shape(arm, legs)
                same = [a == b for a, b in zip(parts, truth)] + [False] * abs(len(parts) - len(truth))
                good["micro"] += same
                good["chain"].append(all(same))
                good["copied"].append(walk == [d for p in parts for d in p])
                if own is not None:
                    good["macro"].append(thinker.codec.unpack_int64(own)[0].tolist() == macro_symbols(hops(legs), start, goal))
        return r | ({k: sum(v) / len(v) if v else None for k, v in good.items()} if thinker else {})

    def both(*of, **how) -> dict:
        easy = evaluate(*of, any_length, **how)
        return evaluate(*of, tests, **how) | {"any": sum(easy["pass"]) / len(any_length), "any_micro": easy.get("micro")}

    results, logs = finished_arms(dest, vars(args))
    record = {"args": vars(args), "results": results, "train_log": logs, "lengths": [sum(len(m) for _, m in t.legs) for t in tests]}
    for name, arm in arms.items():
        if name in results:
            continue
        torch.cuda.empty_cache()
        thinker, logs[name] = train(arm)
        results[name] = both(arm, thinker)
        if arm == "stacked":
            results["Control: 2.5D stacked, macro thought of another maze"] = both(arm, thinker, swapped=True)
        print(f"  {name}: { {k: v for k, v in results[name].items() if k != 'pass'} } pass {sum(results[name]['pass'])}", flush=True)
        save(dest, record)
    save(dest, record, "# 2.5D stacked thoughts: rooms first, then moves\n\n" + report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    begin = time.time()
    main()
    print(f"Total {time.time() - begin:.0f}s")
