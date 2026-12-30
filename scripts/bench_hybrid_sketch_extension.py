"""Python functions that need a 36-48 move plan: how far do plan extension and text anchors take a small LLM?

Task: write a function with given names that drives a named robot from S to G through a 20x20 maze. The code runs in a
sandbox against a simulated robot, so names, constant and every move have to be right. BitWalk plans with
SketchBridgeArchitect (segments found by bounded breadth-first search and checked by the maze rules). The LLM only
writes the code; readers of a plan get no map, since the plan is already verified against it.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import answer_loss, collate, decode, encode, fit, keep_weights, load_lm, out_path, save, timed  # noqa: E402

from bitwalk import HybridTokenLatentRunner, SketchBridgeArchitect  # noqa: E402
from bitwalk.programs import sandbox  # noqa: E402

SIDE, SEGMENT, LIMIT = 20, 15, 60  # maze side, moves per plane, most moves an answer may use
TRIES = 64  # fresh sketches per task; many short tries beat few long ones on training mazes
WORDS = ("up", "down", "left", "right")
DELTA = ((-1, 0), (1, 0), (0, -1), (0, 1))
ROBOTS = "truck probe cart loader robot boat plane train carrier tank".split()  # one token each, so anchors stay short
VERBS = "steer guide drive route send move pilot bring".split()
PLACES = "dock yard gate depot tower bridge lab harbor".split()
TAIL = "\nCode:\n"

RUNNER = """
import json, sys, builtins, resource
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (2**28, 2**28))
job = json.load(sys.stdin)
names = "range len max min abs sum list int zip enumerate getattr".split()
calls = []
Robot = type("Robot", (), {w: lambda self, speed, w=w: calls.append([w, speed]) for w in job["words"]})
scope = {"__builtins__": {n: getattr(builtins, n) for n in names}}
exec(job["code"], scope)
scope[job["function"]](**{job["robot"]: Robot()})
print(json.dumps(calls))
"""


class Task:
    """One maze and one naming; ``shortest`` is only used to pick mazes and to train the arms."""

    def __init__(self, rng: random.Random, short: int = 36, long: int = 48):
        while True:
            self.walls = {(r, c) for r in range(SIDE) for c in range(SIDE) if rng.random() < 0.35}
            self.start = (rng.randrange(SIDE), rng.randrange(SIDE))
            self.walls.discard(self.start)
            routes = self.search(self.start, LIMIT)
            far = [cell for cell, moves in routes.items() if short <= len(moves) <= long]
            if far:
                break
        self.goal = rng.choice(sorted(far))
        self.shortest = routes[self.goal]
        self.robot = f"{rng.choice(ROBOTS)}{rng.randrange(10)}"
        self.function = f"{rng.choice(VERBS)}_{self.robot}_to_{rng.choice(PLACES)}"
        self.speed = rng.randrange(10, 100)

    def search(self, start: tuple[int, int], depth: int) -> dict[tuple[int, int], list[int]]:
        """Shortest moves to every cell within ``depth``."""
        routes, queue = {start: []}, deque([start])
        while queue:
            r, c = queue.popleft()
            if len(routes[r, c]) == depth:
                break
            for m, (dr, dc) in enumerate(DELTA):
                cell = (r + dr, c + dc)
                if cell not in routes and cell not in self.walls and 0 <= cell[0] < SIDE and 0 <= cell[1] < SIDE:
                    routes[cell] = [*routes[r, c], m]
                    queue.append(cell)
        return routes

    def replay(self, start: tuple[int, int], moves: list[int]) -> tuple[int, int] | None:
        """Where legal moves end, or None if one is illegal. Shares no code with the search."""
        r, c = start
        for m in moves:
            r, c = r + DELTA[m][0], c + DELTA[m][1]
            if (r, c) in self.walls or not (0 <= r < SIDE and 0 <= c < SIDE):
                return None
        return r, c

    def prompt(self, with_map: bool) -> str:
        text = (
            f"Write a Python function {self.function}({self.robot}) that drives {self.robot} from S to G. Call its methods "
            f"up, down, left and right with speed {self.speed}, once per cell, at most {LIMIT} calls."
        )
        if not with_map:
            return text
        mark = lambda p: "S" if p == self.start else "G" if p == self.goal else "#" if p in self.walls else "."  # noqa: E731
        rows = [f"{r}: " + " ".join(mark((r, c)) for c in range(SIDE)) for r in range(SIDE)]
        return f"{text} # is a wall.\n" + "\n".join(rows)

    def anchor(self) -> str:
        return f"{self.robot} {self.speed}"

    def code(self, moves: list[int]) -> str:
        return (
            f'def {self.function}({self.robot}):\n    for m in "{" ".join(WORDS[m] for m in moves)}".split():\n'
            f"        getattr({self.robot}, m)({self.speed})"
        )

    def thoughts(self, moves: list[int]) -> str:
        """Text reasoning: the cell after every four moves."""
        cells = [self.replay(self.start, moves[:i]) for i in range(0, len(moves), 4)] + [self.goal]
        return "\nCells: " + " ".join(f"{r},{c}" for r, c in cells) + TAIL + self.code(moves)

    def passes(self, code: str) -> bool:
        """The sandbox only records the robot's calls; whether they solve the maze is decided here."""
        calls = sandbox(RUNNER, {"code": code, "words": WORDS, "function": self.function, "robot": self.robot})
        try:
            moves = [WORDS.index(word) for word, speed in calls if speed == self.speed]
        except (TypeError, ValueError):
            return False
        return len(moves) == len(calls) <= LIMIT and self.replay(self.start, moves) == self.goal


def cell_table(cells: list[tuple[int, int]]) -> torch.Tensor:
    """State embeddings whose cosine falls steadily with distance."""
    x = torch.tensor(cells) * math.pi / SIDE
    return torch.cat([x.cos(), x.sin()], 1) / math.sqrt(2)


def plan(task: Task, tries: int = TRIES) -> tuple[list[int] | None, dict]:
    """The shortest verified plan of a few sketches, using only the maze rules."""
    cells = [(r, c) for r in range(SIDE) for c in range(SIDE) if (r, c) not in task.walls]
    table, reach, best = cell_table(cells), {}, None
    stats = {"banned": 0, "segments": 0}

    def refine(a: int, b: int) -> list[int] | None:
        if a not in reach:
            reach[a] = task.search(cells[a], SEGMENT)
        return reach[a].get(cells[b])

    verify = lambda a, moves, b: task.replay(cells[a], moves) == cells[b]  # noqa: E731
    architect = SketchBridgeArchitect(refine, verify, attempts=25, noise=0.6)
    for _ in range(tries):
        found = architect.solve(table[cells.index(task.start)], table[cells.index(task.goal)], table)
        stats["banned"] += len(architect.anti)
        if found and (best is None or len(sum(found, [])) < len(best)):
            best, stats["segments"] = sum(found, []), len(found)
    return (best if best and len(best) <= LIMIT else None), stats


def flat_plan(task: Task) -> list[int]:
    """The best a single int64 can do: 31 moves towards the goal and an end mark."""
    routes = task.search(task.start, 31)
    near = min(routes, key=lambda cell: abs(cell[0] - task.goal[0]) + abs(cell[1] - task.goal[1]))
    return routes[near]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--n_eval", type=int, default=128)
    parser.add_argument("--solve_steps", type=int, default=600, help="training steps for the arms that must plan themselves")
    parser.add_argument("--read_steps", type=int, default=1200, help="training steps for the arms that are given a plan")
    parser.add_argument("--n_single", type=int, default=16, help="tasks timed one at a time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/hybrid_sketch_extension", help="output path without extension")
    args = parser.parse_args()
    begin = time.time()
    torch.manual_seed(args.seed)
    dest = out_path(args.out)
    saved = ROOT / "checkpoints" / dest.name
    keep_weights(saved / "runners.pt")
    test_rng, rng = random.Random(f"test {args.seed}"), random.Random(f"train {args.seed}")
    test = [Task(test_rng) for _ in range(args.n_eval)]
    known = {(frozenset(t.walls), t.start) for t in test}

    def fresh(n: int) -> list[Task]:
        """New training mazes. Mixed lengths, so that readers cannot assume when a plan ends."""
        tasks = [Task(rng, *rng.choice([(8, 24), (24, 40), (36, 48), (44, 60)])) for _ in range(n)]
        return [t for t in tasks if (frozenset(t.walls), t.start) not in known]

    solvers, readers = ("direct", "cot"), ("text", "flat", "extend", "hybrid")
    tok, model = load_lm(args.model_id, [*solvers, *readers], args.allow_download)
    eos = tok.eos_token_id
    assert all(3 <= len(x) <= 5 for x in encode(tok, [t.anchor() for t in test])), "anchors must be 3-5 tokens"
    runners = {
        "flat": HybridTokenLatentRunner(model, tok, size=32, sketch=False),
        "extend": HybridTokenLatentRunner(model, tok, size=SEGMENT + 1),
        "hybrid": HybridTokenLatentRunner(model, tok, size=SEGMENT + 1),
    }

    def inputs(arm: str, tasks: list[Task], plans: list[list[int]] | None) -> list[list[int]]:
        if arm in solvers:
            tail = TAIL if arm == "direct" else ""
            return encode(tok, [t.prompt(True) + tail for t in tasks])
        if arm == "text":
            routes = [" ".join(WORDS[m] for m in p) for p in plans]
            return encode(tok, [f"{t.prompt(False)}\nPlan: {p}{TAIL}" for t, p in zip(tasks, routes)])
        return encode(tok, [t.prompt(False) + TAIL for t in tasks])

    def anchors(arm: str, tasks: list[Task]) -> list[list[int]]:
        return encode(tok, [t.anchor() for t in tasks]) if arm == "hybrid" else [[]] * len(tasks)

    logs = {}
    for arm in (*solvers, *readers):
        model.set_adapter(arm)
        model.train()
        size = 4 if arm in solvers else 16  # worked answers are long; gradients add up over four batches

        def loss(_: int, arm: str = arm, size: int = size) -> torch.Tensor:
            tasks = fresh(size)
            plans = [t.shortest[:31] if arm == "flat" else t.shortest for t in tasks]
            answers = [t.thoughts(p) if arm == "cot" else t.code(p) for t, p in zip(tasks, plans)]
            targets = [a + [eos] for a in encode(tok, answers)]
            ids = inputs(arm, tasks, plans)
            if arm in runners:
                return runners[arm].loss(ids, plans, anchors(arm, tasks), targets)
            return answer_loss(model, *collate(ids, targets, eos))

        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4}]
        if arm in runners:
            groups.append({"params": [p for p in runners[arm].parameters() if p.requires_grad], "lr": 1e-3})
        steps = args.solve_steps if arm in solvers else args.read_steps // 3 if arm == "text" else args.read_steps
        logs[arm] = fit(arm, loss, groups, steps, 4 if arm in solvers else 1)
        torch.cuda.empty_cache()
    model.eval()
    model.save_pretrained(saved)
    torch.save({k: r.state_dict() for k, r in runners.items()}, saved / "runners.pt")

    def answer(arm: str, tasks: list[Task]) -> list[tuple[str, int, list[int] | None]]:
        """Code, tokens the LLM read and wrote, and the plan it was given; planning time is included."""
        if arm in solvers:
            ids = inputs(arm, tasks, None)
            texts, counts = decode(tok, model, ids, 256)
            return [(x.rsplit(TAIL, 1)[-1], len(i) + n, None) for x, i, n in zip(texts, ids, counts)]
        plans = [flat_plan(t) if arm == "flat" else plan(t)[0] for t in tasks]
        if arm == "search":
            return [(" ".join(WORDS[m] for m in p or []), 0, p) for p in plans]
        given = [p or [] for p in plans]
        ids = inputs(arm, tasks, given)
        if arm == "text":
            texts, counts = decode(tok, model, ids, 256)
            return [(x, len(i) + n, p) for x, i, n, p in zip(texts, ids, counts, plans)]
        names, runner = anchors(arm, tasks), runners[arm]
        out = runner.generate(ids, given, names, 256)
        with torch.no_grad():
            soft = [sum(map(len, runner.soft_tokens(p))) for p in given]
        return [
            (tok.decode(o), len(i) + len(a) + s + len(o) + 1, p) for o, i, a, s, p in zip(out, ids, names, soft, plans)
        ]

    arms = {
        "Base, direct answer": "direct",
        "Base + text chain of thought": "cot",
        "Control: symbolic search alone, no LLM": "search",
        "Flat one-shot BitWalk, 1 int64": "flat",
        "BitWalk-Extend, soft tokens only": "extend",
        "BitWalk-Hybrid, soft tokens + text anchors": "hybrid",
        "Control: same search, plan as text": "text",
    }
    results = {}
    for name, arm in arms.items():
        if arm != "search":
            model.set_adapter(arm)
        timed(answer, arm, test[:1])
        single = [timed(answer, arm, [t])[1] for t in test[: args.n_single]]
        rows = [r for i in range(0, len(test), 32) for r in answer(arm, test[i : i + 32])]
        with ThreadPoolExecutor(4) as threads:
            passed = list(threads.map(lambda job: job[0].passes(job[1][0]), zip(test, rows)))
        planned = [(t, r) for t, r in zip(test, rows) if r[2]]
        results[name] = {
            "pass": sum(passed) / len(test),
            "names": sum(bool(re.search(rf"def {t.function}\({t.robot}\)", r[0])) and f"({t.speed})" in r[0]
                         for t, r in zip(test, rows)) / len(test),
            "copied": sum(" ".join(WORDS[m] for m in r[2]) in r[0] for _, r in planned) / len(planned) if planned else None,
            "tokens": sum(r[1] for r in rows) / len(rows),
            "ms": sorted(single)[len(single) // 2],
            "passed": passed,
            "sample": rows[0][0],
        }  # fmt: skip
        print(f"  {name}: { {k: v for k, v in results[name].items() if k != 'passed'} }", flush=True)
        save(dest, {"args": vars(args), "results": results, "train_log": logs})

    torch.manual_seed(args.seed)
    planned = [plan(t) for t in test]
    found = [(t, p) for t, (p, _) in zip(test, planned) if p]
    longer = sum(len(p) / len(t.shortest) for t, p in found) / max(1, len(found))
    banned = sum(s["banned"] for _, s in planned) / len(test) / TRIES
    lines = [
        "| Arm | Pass@1 | Names and constant right | Plan copied exactly | Context + output tokens | ms per task, batch 1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        copied = "" if r["copied"] is None else f"{r['copied']:.1%}"
        lines.append(f"| {name} | {r['pass']:.1%} | {r['names']:.1%} | {copied} | {r['tokens']:.0f} | {r['ms']:.0f} |")
    lines += [
        "",
        f"The architect finds a verified plan for {len(found) / len(test):.1%} of the tasks, on average {longer:.2f} times the "
        f"shortest length, with {banned:.1f} segments banned and redrawn per sketch. "
        "The search is random and draws new routes for each arm, so the share of tasks with a plan differs by a few points.",
        "Two rows are 0% by construction: a search without an LLM writes no Python, and 31 moves cannot cover a route of 36 or "
        "more. Plain breadth-first search over the whole maze also finds every route.",
        f"{len(test)} unseen tasks; {args.solve_steps} steps x 16 for the two arms that see the map, {args.read_steps} x 16 for "
        f"the latent readers, {args.read_steps // 3} x 16 for the text reader; {args.model_id}; seed {args.seed}; "
        f"{(time.time() - begin) / 60:.0f} minutes.",
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "results": results, "planned": len(found) / len(test), "train_log": logs}
    save(dest, record, "# Plans beyond 32 moves in Python tasks\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
