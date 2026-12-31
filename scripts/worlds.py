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
from meanings import MOST, Meaning, apply, draw, equation, split

from bitwalk.programs import sandbox

Operation = tuple[str, int]
TRAINED = 3  # operations per task in training; the tests go up to 5


class Task(NamedTuple):
    states: list  # from the start to the goal
    operations: list[Operation]  # one way from each state to the next; others may be as good
    budget: int  # most steps allowed


def in_test(key: object) -> bool:
    return zlib.crc32(repr(key).encode()) % 100 < 20


def kept_out(pattern: tuple[str, ...]) -> bool:
    """Some orders of three operations never occur in training."""
    return len(pattern) == TRAINED and zlib.crc32(" ".join(pattern).encode()) % 5 == 0


def push(ops: tuple, kind: str, n: int) -> tuple | None:
    """``ops`` and one more operation, joined with the last one where they are of the same sort: + 5 and - 3 make + 2.

    None if the result cannot be written with numbers the codec knows: 1 to 60 to add, 2 to 9 to multiply.
    """
    last = ops[-1] if ops else ("", 0)
    if kind in "*/":
        size = Fraction(n) if kind == "*" else Fraction(1, n)
        if last[0] in ("*", "/"):
            size, ops = size * (last[1] if last[0] == "*" else Fraction(1, last[1])), ops[:-1]
        if size == 1:
            return ops
        kind, n = ("*", size.numerator) if size.denominator == 1 else ("/", size.denominator)
        return (*ops, (kind, n)) if n <= 9 and 1 in (size.numerator, size.denominator) else None
    sign, add = {"+": (1, n), "-": (1, -n), "r-": (-1, n)}[kind]
    if last[0] in ("+", "-", "r-"):
        before, c = {"+": (1, last[1]), "-": (1, -last[1]), "r-": (-1, last[1])}[last[0]]
        sign, add, ops = sign * before, sign * c + add, ops[:-1]
    if sign == 1 and add == 0:
        return ops
    kind = "r-" if sign < 0 else "+" if add > 0 else "-"
    return (*ops, (kind, abs(add))) if 0 < abs(add) <= 60 and (sign > 0 or add > 0) else None


def turn(ops: tuple, kind: str) -> tuple | None:
    """expand: 3*(x + 5) becomes 3*x + 15; factor: the way back. None where that is not possible.

    shortcut: also None where terms would cancel, as in 2*(x + 3) - 6. So no step removes more than one operation, and the
    fewest steps to the solution are exactly the operations left. With cancelling, that would need a search.
    """
    if len(ops) < 2 or (ops[-1][0] in "*/") != (kind == "expand") or (ops[-2][0] in "*/") == (kind == "expand"):
        return None
    (add, c), (times, n) = (ops[-2], ops[-1]) if kind == "expand" else (ops[-1], ops[-2])
    c = Fraction(c) * n if (times == "*") == (kind == "expand") else Fraction(c, n)
    if c.denominator > 1 or c > 60:
        return None
    first, second = ((times, n), (add, int(c))) if kind == "expand" else ((add, int(c)), (times, n))
    rest = push(ops[:-2], *first)
    if rest is None or len(rest) < len(ops[:-2]) or (rest and (rest[-1][0] in "*/") != (first[0] in "*/")):
        return None
    return push(rest, *second)


class Equations:
    """Every step keeps the solution: the same is done to both sides, or one side is expanded or factored.

    Like terms are joined at once, so simplifying is no operation of its own. One spare step leaves room for other ways than
    undoing the outermost operation each time.
    """

    kinds = ("+", "-", "r-", "*", "/", "expand", "factor")  # "r-": both sides are taken away from the number
    numbers = {k: range(1, 61) for k in ("+", "-", "r-")} | {k: range(2, 10) for k in "*/"} | {k: range(1) for k in ("expand", "factor")}
    undo = {"+": "-", "-": "+", "r-": "r-", "*": "/", "/": "*"}
    goal_known = False  # every task ends at x = ..., so there is nothing to tell
    spare = 1

    text = staticmethod(equation)

    @staticmethod
    def key(m: Meaning) -> Fraction:
        """The solution. All equations with it say the same about x, and so does every step on the way to it."""
        a, b = Fraction(1), Fraction(0)
        for op, n in m[0]:
            a, b = {"+": (a, b + n), "-": (a, b - n), "r-": (-a, n - b), "*": (a * n, b * n), "/": (a / n, b / n)}[op]
        return (m[1] - b) / a

    @staticmethod
    def patterns(task: Task) -> list[tuple[str, ...]]:
        return [tuple(k for k, _ in m[0]) for m in task.states]

    @staticmethod
    def hidden(m: Meaning, reserved: frozenset) -> bool:
        """Must not be shown in training. A step never changes the solution, so only the order of operations can be a test's."""
        return kept_out(tuple(k for k, _ in m[0]))

    def after(self, m: Meaning, operation: Operation) -> Meaning | None:
        """None if a number, or a value inside the equation at its solution, leaves the range the codec was trained on."""
        (ops, total), (kind, n) = m, operation
        if kind in ("expand", "factor"):
            made = turn(ops, kind)
        elif kind == "/" and total % n:
            return None
        else:
            made, total = push(ops, kind, n), apply(kind, total, n)
        if made is None or len(made) > 5 or not 0 < total <= MOST:
            return None
        value = int(self.key(m))
        for op, k in made:
            if op == "/" and value % k:
                return None
            value = apply(op, value, k)
            if not 0 < value <= MOST:
                return None
        return made, total

    def reachable(self, task: Task, m: Meaning, left: int, reserved: frozenset | None) -> bool:
        """Exact, see ``turn``; a test compares it with a full search.

        Never relies on a held-out state in training: from a permitted state of at most TRAINED operations, undoing them one by
        one is a shortest way, and it passes only through shorter orders, which are never kept out.
        """
        return len(m[0]) <= left

    def task(self, rng: random.Random, depth: int, test: bool | None = None) -> Task:
        """Half of the steps undo the outermost operation, the others are any that still leave enough steps.

        A test equation (``test``) is one that the codec never saw, though it saw others with the same solution.
        """
        while True:
            start = draw(rng, depth)
            if test is None or (not test or split(start) == "test") and in_test(self.key(start)) == test:
                break
        task = Task([start], [], depth + self.spare)
        while task.states[-1][0]:
            m, left = task.states[-1], task.budget - len(task.operations) - 1
            op, n = m[0][-1]
            operation = self.undo[op], n
            if rng.random() < 0.5:
                for _ in range(20):
                    kind = rng.choice(self.kinds)
                    other = kind, rng.choice(self.numbers[kind])
                    if (made := self.after(m, other)) and self.reachable(task, made, left, None):
                        operation = other
                        break
            task.operations.append(operation)
            task.states.append(self.after(m, operation))
        return task

    def run(self, states: list[Meaning], operations: list[Operation]) -> list[Meaning | None]:
        return list(map(self.after, states, operations))

    def solved(self, task: Task, state: Meaning) -> bool:
        """x = n, and SymPy finds that n fits into the first equation. How it got there does not matter."""
        if state[0]:
            return False
        left, right = equation(task.states[0]).split("=")  # made by equation(), never by a model
        return sympy.sympify(left).subs("x", state[1]) == int(right)


# One line of Python per operation for the sandbox. ``by_tensor`` does the same again in another way, on the GPU if there is one.
LINES = {
    "+": "[x + n for x in a]", "*": "[x * n for x in a]", "reverse": "a[::-1]", "sort": "sorted(a)",
    "sums": "[sum(a[: i + 1]) for i in range(len(a))]", "drop": "a[1:]",
}  # fmt: skip
PLAIN = {k: eval(f"lambda a, n: {line}") for k, line in LINES.items()}  # for making and judging tasks quickly; the tests compare it with both executors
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
    every = [(k, n) for k, r in numbers.items() for n in r]
    goal_known = True
    spare = 0  # there are several ways to most goals anyway, since many operations can change places

    @staticmethod
    def text(state: tuple) -> str:
        return str(list(state))

    @staticmethod
    def allowed(state: tuple) -> bool:
        return len(state) > 1 and max(state) <= MOST

    @staticmethod
    def key(state: tuple) -> tuple:
        return tuple(sorted(state))

    @staticmethod
    def patterns(task: Task) -> list[tuple[str, ...]]:
        return [tuple(k for k, _ in task.operations)]

    def hidden(self, state: tuple, reserved: frozenset) -> bool:
        return in_test(self.key(state)) or self.key(state) in reserved

    def after(self, state: tuple, operation: Operation) -> tuple | None:
        made = tuple(PLAIN[operation[0]](state, operation[1]))
        return made if self.allowed(made) else None

    def reachable(self, task: Task, state: tuple, left: int, reserved: frozenset | None) -> bool:
        """Breadth-first search over everything that ``left`` steps can do.

        In training only through permitted states: a goal that can be reached through held-out ones alone counts as unreachable.
        ``reserved`` None searches everywhere.
        """
        shown = lambda s: reserved is None or not self.hidden(s, reserved)  # noqa: E731
        if not shown(state):
            return False
        goal, seen, edge = task.states[-1], {state}, {state}
        for _ in range(left):
            if goal in seen:
                return True
            # No operation makes a list longer.
            edge = {b for a in edge for o in self.every if (b := self.after(a, o)) and len(b) >= len(goal) and b not in seen and shown(b)}
            seen |= edge
        return goal in seen

    def task(self, rng: random.Random, depth: int, test: bool | None = None) -> Task:
        while True:
            states, operations = [tuple(rng.randint(0, 30) for _ in range(rng.randint(3, 6)))], []
            if test is not None and in_test(self.key(states[0])) != test:
                continue
            while len(operations) < depth and states[-1]:
                kind = rng.choice(self.kinds)
                operations.append((kind, rng.choice(self.numbers[kind])))
                states.append(self.after(states[-1], operations[-1]))
            if states[-1] and len(set(states)) == depth + 1:  # no step without effect and no way back
                return Task(states, operations, depth)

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


WORLDS = {"equations": Equations(), "lists": Lists()}
COLUMNS = {"new": "New tasks of size 1-3", "order": "Size 3, orders never trained", "deep": "Size 4-5, trained on 1-3"}


def draw_task(world, rng: random.Random, column: str, reserved: frozenset = frozenset()) -> Task:
    """``column`` is "train" or one of COLUMNS. A training task has no state, first and last included, that is a test task's start
    or in ``reserved``. For equations that means that no solution of a test task ever occurs in training."""
    while True:
        depth = {"order": TRAINED, "deep": rng.choice((4, 5))}.get(column) or rng.randint(1, TRAINED)
        task = world.task(rng, depth, column != "train")
        if column == "train":
            keys = [world.key(s) for s in task.states]
            if not any(map(in_test, keys)) and reserved.isdisjoint(keys) and not any(map(kept_out, world.patterns(task))):
                return task
        elif kept_out(world.patterns(task)[0]) == (column == "order"):
            return task


def tasks(world, column: str, n: int) -> list[Task]:
    """``n`` different tasks."""
    rng, rows = random.Random(f"test {column}"), {}
    while len(rows) < n:
        task = draw_task(world, rng, column)
        rows.setdefault((world.text(task.states[0]), world.text(task.states[-1])), task)
    return list(rows.values())


def reserve(world, rows: list[Task]) -> frozenset:
    """Every state on the way of every test task."""
    return frozenset(world.key(s) for t in rows for s in t.states)
