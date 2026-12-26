"""Procedural stateful list programs: spec text, reference code, plan moves, and a sandboxed test runner."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
from torch import Tensor

LOOP, BRANCH, POP, OP = range(4)
STEPS = 16

CONDITIONS = (
    ("the value is even", "x % 2 == 0"),
    ("the value is odd", "x % 2 == 1"),
    ("the value is divisible by 3", "x % 3 == 0"),
    ("the value is above {k}", "x > {k}"),
    ("the value is below {k}", "x < {k}"),
    ("the total is above {k}", "s > {k}"),
    ("the total is below {k}", "s < {k}"),
    ("the total is even", "s % 2 == 0"),
)
STATE_OPS = (
    ("add {k} to the total", "s += {k}"),
    ("subtract {k} from the total", "s -= {k}"),
    ("append the total to the output", "out.append(s)"),
    ("double the total", "s *= 2"),
    ("reset the total to {k}", "s = {k}"),
)
VALUE_OPS = (
    ("add the value to the total", "s += x"),
    ("subtract the value from the total", "s -= x"),
    ("append the value to the output", "out.append(x)"),
    ("append {k} times the value to the output", "out.append(x * {k})"),
    ("append the value plus the total to the output", "out.append(x + s)"),
    ("raise the total to the value if the value is larger", "s = max(s, x)"),
)


@dataclass
class Problem:
    """One task. ``moves`` is the reference control flow, ``outline`` the steps in order; ``tests`` are hidden (input, output) pairs."""

    spec: str
    code: str
    moves: list[int]
    outline: list[str]
    examples: list
    tests: list


def _fill(rng: random.Random, options: tuple) -> tuple[str, str]:
    text, code = rng.choice(options)
    k = rng.randint(2, 9)
    return text.format(k=k), code.format(k=k)


def _body(rng: random.Random) -> list[tuple[int, int, str, str]]:
    """Program lines in order: (depth, move, wording, code)."""
    lines = []

    def branch(depth: int) -> None:
        text, test = _fill(rng, CONDITIONS)
        lines.append((depth, BRANCH, f"check if {text}", f"if {test}:"))
        lines.extend((depth + 1, OP, *_fill(rng, STATE_OPS + VALUE_OPS)) for _ in range(rng.randint(1, 2)))
        if depth == 1 and rng.random() < 0.5:
            branch(2)

    for _ in range(rng.randint(1, 3)):
        lines.append((0, LOOP, "go through the input values", "for x in a:"))
        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.6:
                branch(1)
            else:
                lines.append((1, OP, *_fill(rng, STATE_OPS + VALUE_OPS)))
        if rng.random() < 0.5:
            lines.append((0, OP, *_fill(rng, STATE_OPS)))
    return lines


def _program(rng: random.Random) -> tuple[str, str, list[int], list[str]]:
    """Spec, code, moves and outline. The spec lists the steps in random order, each with its place."""
    lines = _body(rng)
    labels = rng.sample("ABCDEFGHIJKLMNOP", len(lines)) if len(lines) <= STEPS else ["A"] * len(lines)
    moves, notes, last = [], [], {}  # last: depth -> label of the latest step there
    for i, (depth, move, text, _) in enumerate(lines):
        if i:
            moves += [POP] * (lines[i - 1][0] + (lines[i - 1][1] != OP) - depth)
        moves.append(move)
        if depth in last:
            place = f"right after {last[depth]}"
        else:
            place = f"first step inside {last[depth - 1]}" if depth else "first step"
        notes.append(f"{labels[i]} ({place}): {text}.")
        last = {d: x for d, x in last.items() if d < depth} | {depth: labels[i]}
    moves += [POP] * lines[-1][0]
    outline = [f"{x}: {line[3]}" for x, line in zip(labels, lines)]
    rng.shuffle(notes)
    spec = "\n".join(["Keep a total s = 0 and an empty output list. The steps, listed in no particular order:", *notes])
    spec += "\nAt the end, return the output list with the total added."
    body = "\n".join("    " * (d + 1) + c for d, _, _, c in lines)
    return spec, f"def f(a):\n    s = 0\n    out = []\n{body}\n    return out + [s]", moves, outline


def make_problem(rng: random.Random, n_tests: int = 12) -> Problem:
    """A random program with 8-16 moves, three visible examples and ``n_tests`` hidden tests."""
    while True:
        spec, code, moves, outline = _program(rng)
        if not 8 <= len(moves) <= STEPS:
            continue
        scope: dict = {}
        exec(code, scope)  # our own generated reference, not model output
        inputs = [[rng.randint(-5, 15) for _ in range(rng.randint(3, 5))] for _ in range(3)]
        hidden = [[]] + [[rng.randint(-9, 20) for _ in range(rng.randint(1, 9))] for _ in range(n_tests - 1)]
        pairs = [[a, scope["f"](a)] for a in inputs + hidden]
        if len(str(pairs[:3])) <= 250:  # keeps prompts short
            return Problem(spec, code, moves, outline, pairs[:3], pairs[3:])


def pad_moves(moves: list[int]) -> list[int]:
    """Fills up to 16 steps with POP_SCOPE; a pop at the root means the program has ended."""
    return moves + [POP] * (STEPS - len(moves))


def trim_moves(symbols: list[int]) -> list[int]:
    """Cuts the padding: everything from the first pop at the root."""
    depth = 0
    for i, s in enumerate(symbols):
        if s == POP and depth == 0:
            return symbols[:i]
        depth += (s in (LOOP, BRANCH)) - (s == POP)
    return symbols


def valid_plan(symbols: Tensor) -> Tensor:
    """(..., 16) -> (...) bool: blocks are non-empty and closed, and nothing follows the end."""
    opens, pops = (symbols == LOOP) | (symbols == BRANCH), symbols == POP
    ended = torch.zeros_like(symbols[..., 0], dtype=torch.bool)
    depth, ok = torch.zeros_like(symbols[..., 0]), ~ended
    for t in range(STEPS):
        at_root = depth == 0
        ok = ok & ~(ended & ~pops[..., t])
        if t:
            ok = ok & ~(opens[..., t - 1] & pops[..., t])
        ended = ended | (at_root & pops[..., t])
        depth = depth + opens[..., t].long() - (pops[..., t] & ~at_root).long()
    return ok & (depth == 0)


_RUNNER = """
import builtins, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (2**28, 2**28))
job = json.load(sys.stdin)
names = "range len max min abs sum sorted reversed enumerate zip list int bool".split()
scope = {"__builtins__": {n: getattr(builtins, n) for n in names}}
exec(job["code"], scope)
answers = [scope["f"](a) for a in job["inputs"]]
assert all(type(a) is list for a in answers)
print(json.dumps(answers))
"""
# Only system programs and libraries are visible: other folders hold sockets that lead out of the sandbox.
_SANDBOX = (
    "bwrap --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin "
    "--tmpfs /tmp --dev /dev --unshare-all --new-session --die-with-parent --clearenv"
).split()


def sandbox(script: str, payload: dict):
    """The JSON value ``script`` prints when given the payload on stdin, or None if it fails.

    Untrusted code can print anything, so check the value out here and keep expected answers out of the payload.
    """
    command = [*_SANDBOX, "/usr/bin/python3", "-I", "-S", "-c", script]
    try:
        done = subprocess.run(command, input=json.dumps(payload), capture_output=True, text=True, timeout=5)
        if done.returncode and done.stderr.startswith("bwrap: "):
            raise RuntimeError(f"sandbox failed to start: {done.stderr.strip()}")
        return None if done.returncode else json.loads(done.stdout)
    except (subprocess.TimeoutExpired, ValueError, RecursionError):
        return None


def run_tests(codes: list[str], problems: list[Problem]) -> list[bool]:
    """Runs untrusted code on the hidden tests with no network, no home directory and hard CPU/RAM limits."""
    if sys.platform != "linux":
        raise RuntimeError("the sandbox needs Linux and bubblewrap")
    with ThreadPoolExecutor(4) as pool:
        jobs = [{"code": c, "inputs": [a for a, _ in p.tests]} for c, p in zip(codes, problems)]
        answers = pool.map(lambda job: sandbox(_RUNNER, job), jobs)
        return [got == [want for _, want in p.tests] for got, p in zip(answers, problems)]
