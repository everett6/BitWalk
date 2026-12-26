"""Checks the program generator, plan grammar and sandbox."""

import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bitwalk.programs import BRANCH, LOOP, OP, POP, make_problem, pad_moves, run_tests, sandbox, trim_moves, valid_plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_hybrid_sketch_extension import Task  # noqa: E402


@pytest.fixture(scope="module")
def problems():
    rng = random.Random(0)
    return [make_problem(rng) for _ in range(300)]


def test_plans_match_the_code_and_survive_padding(problems):
    for p in problems:
        lines = p.code.splitlines()[3:-1]
        kinds = [LOOP if "for " in x else BRANCH if x.strip().startswith("if ") else OP for x in lines]
        assert [m for m in p.moves if m != POP] == kinds
        assert 8 <= len(p.moves) <= 16
        assert trim_moves(pad_moves(p.moves)) == p.moves
    assert valid_plan(torch.tensor([pad_moves(p.moves) for p in problems])).all()


def test_plan_grammar_rejects_broken_plans():
    empty_loop, unclosed, resumes = [LOOP, POP], [LOOP] + [OP] * 15, [OP, POP, OP]
    assert not valid_plan(torch.tensor([pad_moves(m) for m in (empty_loop, unclosed, resumes)])).any()


@pytest.mark.skipif(not shutil.which("bwrap"), reason="needs bubblewrap")
def test_sandbox_passes_references_and_contains_bad_code(problems):
    assert all(run_tests([p.code for p in problems[:40]], problems[:40]))
    bad = [
        "ENTER_LOOP COMMIT_OP POP_SCOPE",
        "def f(a):\n    while True: pass",
        "def f(a):\n    import os\n    return os.listdir('/')",
        "def f(a):\n    return [0] * 10**10",
        "print('PASS')\ndef f(a): return None",
        "def f(a):\n    return a",
    ]
    assert not any(run_tests(bad, problems[: len(bad)]))


@pytest.mark.skipif(not shutil.which("bwrap"), reason="needs bubblewrap")
def test_code_that_reaches_the_system_can_neither_fake_a_pass_nor_see_the_computer():
    posix = "p = [c for c in ().__class__.__base__.__subclasses__() if c.__name__ == 'BuiltinImporter'][0].load_module('posix')\n"
    impossible = SimpleNamespace(tests=[[[1], [999]]])
    fakes = [f"{posix}p.write(1, b'{x}')\np._exit(0)" for x in ("PASS", "true", "[[1]]")]
    assert run_tests([f"{posix}p.write(1, b'[[999]]')\np._exit(0)", *fakes], [impossible] * 4) == [True, False, False, False]
    assert sandbox("import json, os; print(json.dumps(sorted(os.listdir('/'))))", {}) == "bin dev lib lib64 tmp usr".split()


@pytest.mark.skipif(not shutil.which("bwrap"), reason="needs bubblewrap")
def test_maze_judge_accepts_only_a_full_legal_drive():
    task = Task(random.Random(0))
    good = task.code(task.shortest)
    assert task.passes(good)
    bad = [task.code(task.shortest[:-1]), good.replace(f"({task.speed})", "(1)"), good + "\n        break", "", good * 2 + "\n1/0"]
    walls = [m for m in range(4) if task.replay(task.start, [m]) is None]
    assert walls or task.replay(task.start, [0] * 20) is None
    assert not any(map(task.passes, [*bad, task.code([0] * 20 + task.shortest)]))
