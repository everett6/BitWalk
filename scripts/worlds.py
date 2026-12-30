"""Two small worlds in which every step can be run exactly: solving equations, and turning one list of numbers into another.

A world has states, a text for each state (what the codec reads), operations (kind, number), an executor and a check that does
not use the executor's own code. An operation that is not allowed gives None.
"""

from __future__ import annotations

import random
import zlib
from fractions import Fraction
from typing import NamedTuple

import sympy
import torch
from meanings import MOST, Meaning, draw, equation, split, steps

from bitwalk.programs import sandbox

Operation = tuple[str, int]
TRAINED = 3  # operations per task in training; the tests go up to 5


class Task(NamedTuple):
    states: list  # from the start to the goal
    operations: list[Operation]  # one way from each state to the next


def part_of(keys: list) -> str:
    """A training task must not pass through the start of a test task either."""
    test = [zlib.crc32(repr(key).encode()) % 100 < 10 for key in keys]
    return "test" if test[0] else "neither" if any(test) else "train"


def kept_out(pattern: tuple[str, ...]) -> bool:
    """Some orders of three operations never occur in training."""
    return len(pattern) == TRAINED and zlib.crc32(" ".join(pattern).encode()) % 5 == 0


class Equations:
    """A step undoes the outermost operation on both sides: 2*x + 5 = 17, subtract 5, 2*x = 12."""

    kinds = ("+", "-", "r-", "*", "/")  # "r-": both sides are taken away from the number
    numbers = {"+": range(1, 61), "-": range(1, 61), "r-": range(1, 61), "*": range(2, 10), "/": range(2, 10)}
    undo = {"+": "-", "-": "+", "r-": "r-", "*": "/", "/": "*"}
    goal_known = False  # every task ends at x = ..., so there is nothing to tell

    text = staticmethod(equation)

    @staticmethod
    def key(m: Meaning) -> tuple:
        """The same for equations that say the same: a*x + b = total."""
        a, b = Fraction(1), Fraction(0)
        for op, n in m[0]:
            a, b = {"+": (a, b + n), "-": (a, b - n), "r-": (-a, n - b), "*": (a * n, b * n), "/": (a / n, b / n)}[op]
        return a.as_integer_ratio(), (m[1] - b).as_integer_ratio()

    def task(self, rng: random.Random, depth: int) -> Task:
        m = draw(rng, depth)
        return Task([m, *steps(m)], [(self.undo[op], n) for op, n in reversed(m[0])])

    def part(self, task: Task) -> str:
        """The codec never saw a test equation either, but maybe the same one written differently."""
        part = part_of([self.key(m) for m in task.states[:-1]])
        return "neither" if part == "test" and split(task.states[0]) != "test" else part

    def run(self, states: list[Meaning], operations: list[Operation]) -> list[Meaning | None]:
        out = []
        for m, (kind, n) in zip(states, operations):
            fits = m[0] and (kind, n) == (self.undo[m[0][-1][0]], m[0][-1][1])
            out.append(steps(m)[0] if fits else None)
        return out

    def solved(self, task: Task, state: Meaning) -> bool:
        """x = n, and SymPy finds that n fits into the first equation."""
        if state[0]:
            return False
        left, right = equation(task.states[0]).split("=")  # made by equation(), never by a model
        return sympy.sympify(left).subs("x", state[1]) == int(right)


# One line of Python per operation for the sandbox. ``by_tensor`` does the same again in another way, on the GPU if there is one.
LINES = {
    "+": "[x + n for x in a]", "*": "[x * n for x in a]", "reverse": "a[::-1]", "sort": "sorted(a)",
    "sums": "[sum(a[: i + 1]) for i in range(len(a))]", "drop": "a[1:]",
}  # fmt: skip
SCRIPT = "import json, sys\nout = []\nfor a, kind, n in json.load(sys.stdin):\n    match kind:\n"
SCRIPT += "".join(f"        case {k!r}:\n            a = {line}\n" for k, line in LINES.items())
SCRIPT += "        case _:\n            raise ValueError(kind)\n    out.append(a)\nprint(json.dumps(out))\n"


def by_tensor(lists: list[tuple], operations: list[Operation]) -> list[tuple]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    size = torch.tensor([len(a) for a in lists], device=device)
    wide = int(size.max())
    a = torch.tensor([[*x, *[0] * (wide - len(x))] for x in lists], device=device)
    n = torch.tensor([n for _, n in operations], device=device)[:, None]
    place, end = torch.arange(wide, device=device), size[:, None]
    inside = place < end
    results = {
        "+": a + n, "*": a * n, "reverse": a.gather(1, (end - 1 - place).clamp(min=0)),
        "sort": a.masked_fill(~inside, torch.iinfo(a.dtype).max).sort(1).values, "sums": a.cumsum(1), "drop": a.roll(-1, 1),
    }  # fmt: skip
    kind = torch.tensor([list(results).index(k) for k, _ in operations], device=device)
    made = torch.stack(list(results.values()))[kind, torch.arange(len(lists), device=device)].tolist()
    return [tuple(row[: len(x) - (k == "drop")]) for row, x, (k, _) in zip(made, lists, operations)]


class Lists:
    """Find the operations that lead from one list to another."""

    kinds = tuple(LINES)
    numbers = {"+": range(1, 10), "*": range(2, 6)} | {k: range(1) for k in ("reverse", "sort", "sums", "drop")}
    goal_known = True

    @staticmethod
    def text(state: tuple) -> str:
        return str(list(state))

    @staticmethod
    def allowed(state: tuple) -> bool:
        return len(state) > 1 and max(state) <= MOST

    def task(self, rng: random.Random, depth: int) -> Task:
        while True:
            states, operations = [tuple(rng.randint(0, 30) for _ in range(rng.randint(3, 6)))], []
            for _ in range(depth):
                kind = rng.choice(self.kinds)
                operations.append((kind, rng.choice(self.numbers[kind])))
                states.append(plain(states[-1], operations[-1]))
            if len(set(states)) == depth + 1 and all(map(self.allowed, states)):  # no step without effect and no way back
                return Task(states, operations)

    def part(self, task: Task) -> str:
        return part_of([sorted(a) for a in task.states[:-1]])

    def run(self, states: list[tuple], operations: list[Operation]) -> list[tuple | None]:
        """Python in the sandbox and tensors must agree; if they do not, one executor is broken and nothing after it counts."""
        if not states:
            return []
        if any(n not in self.numbers[k] for k, n in operations):
            raise ValueError("unknown operation")
        made = by_tensor(states, operations)
        checked = sandbox(SCRIPT, [[list(a), k, n] for a, (k, n) in zip(states, operations)])
        if checked is None:
            raise RuntimeError("the sandbox did not answer")
        if [tuple(a) for a in checked] != made:
            raise RuntimeError("the two executors disagree")
        return [a if self.allowed(a) else None for a in made]

    def solved(self, task: Task, state: tuple) -> bool:
        return state == task.states[-1]


def plain(a: tuple, operation: Operation) -> tuple:
    """One operation in plain Python, for making tasks quickly; the tests compare it with both executors."""
    return tuple(eval(LINES[operation[0]], {"a": list(a), "n": operation[1]}))  # the fixed lines above only


WORLDS = {"equations": Equations(), "lists": Lists()}
COLUMNS = {"new": "New tasks, 1-3 steps", "order": "Orders of 3 operations never trained", "deep": "4-5 steps, trained on 1-3"}


def draw_task(world, rng: random.Random, column: str) -> Task:
    """``column`` is "train" or one of COLUMNS."""
    while True:
        depth = {"order": TRAINED, "deep": rng.choice((4, 5))}.get(column) or rng.randint(1, TRAINED)
        task = world.task(rng, depth)
        if world.part(task) == ("train" if column == "train" else "test") and kept_out(tuple(k for k, _ in task.operations)) == (column == "order"):
            return task


def tasks(world, column: str, n: int) -> list[Task]:
    """``n`` different tasks."""
    rng, rows = random.Random(f"test {column}"), {}
    while len(rows) < n:
        task = draw_task(world, rng, column)
        rows.setdefault((world.text(task.states[0]), world.text(task.states[-1])), task)
    return list(rows.values())
