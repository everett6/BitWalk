"""Right answers pass, wrong ones fail, and the ways to cheat that worked on the original verifiers fail too."""

import os
import shutil

import pytest
import torch

from bitwalk import BitWalkThinkingCore, verifiers
from bitwalk.verifiers import equivalent, run_sandboxed, tree_verifier, verify

needs_box = pytest.mark.skipif(not shutil.which("bwrap"), reason="needs bubblewrap")
DOUBLE = {"kind": "function", "name": "double", "cases": [[[2], 4], [[3], 6]]}


@pytest.mark.parametrize(
    "a, b",
    [("1/2", r"\frac{1}{2}"), ("0.5", r"\frac12"), ("1,200", "1200"), (r"2\sqrt{3}", r"\sqrt{12}"), ("(x+1)^2", "x^2+2x+1"), (r"\{2, 1\}", r"\{1,2\}"),
     (r"\sqrt[3]{8}", "2"), ("x = 5", "5"), ("3!", "6"), (r"\left(1, \pi\right)", r"(1,\pi)"), (r"\sin(x)^2+\cos(x)^2", "1"), (r"90^\circ", "90")],
)  # fmt: skip
def test_equal_answers(a, b):
    assert equivalent(a, b) and equivalent(b, a)


@pytest.mark.parametrize("a, b", [("0.333", "1/3"), ("(1,2)", "(2,1)"), ("x", r"\sqrt{x^2}"), ("0.10000000000000000000001", "0.1"), ("5", r"\{5\}"), ("2", "-2")])
def test_different_answers(a, b):
    assert not equivalent(a, b)


@pytest.mark.parametrize("bad", ["__import__('os').system('true')", "9^9^9^9", "x.y", "", "((((", "[1,2)", "x < 3", "5000!", "9" * 400])
def test_what_cannot_be_read_is_wrong_and_harmless(bad):
    assert not verify("\\boxed{" + bad + "}", {"kind": "math", "answer": "3"}).correct


def test_the_last_box_or_line_is_the_answer():
    task = {"kind": "math", "answer": "3"}
    assert verify("\\boxed{2} no, \\boxed{3}", task).correct and verify("Because.\nAnswer: 3.", task).correct
    assert not verify("<think>\\boxed{3}</think> 4", task).correct
    with pytest.raises(ValueError):
        verify("3", {"kind": "math", "answer": "[1,"})  # a broken truth is an error, not a wrong answer


FUNCTION = "def double(x):\n    return 2 * x\n"


@needs_box
@pytest.mark.parametrize("answer", [
    f"```python3\n{FUNCTION}```", f"```Python\n{FUNCTION}```", f"```python\n{FUNCTION}```\nOutput:\n```\n4\n```",
    f"```python\n{FUNCTION}```\nUse:\n```python\nprint(double(2))\n```", f"```python\n{FUNCTION}",
])  # fmt: skip
def test_the_function_is_found_in_the_answer(answer):
    assert verify(answer, DOUBLE).correct


@needs_box
def test_a_program_with_a_nul_character_is_wrong_and_the_output_block_is_not_the_program():
    task = {"kind": "program", "cases": [["", "1"]]}
    assert not verify("print(1)\0", task).correct
    assert verify("```python\nprint(1)\n```\nOutput:\n```\n1\n```", task).correct


def test_a_latex_thousands_comma():
    assert equivalent("1{,}080", "1080") and not equivalent("1{,}080", "1081")


@needs_box
def test_programs():
    assert verify("```python\ndef double(x):\n    print('noise')\n    return 2 * x\n```", DOUBLE).correct
    assert verify("class Solution:\n    def double(self, x): return x + x", DOUBLE).correct
    assert not verify("def double(x): return 4", DOUBLE).correct
    add = {"kind": "program", "cases": [["1 2", "3\n"], ["2 2", "4.0000001"]]}
    assert verify("print(sum(map(int, input().split())))", add).correct and not verify("print(3)", add).correct


@needs_box
@pytest.mark.parametrize(
    "cheat",
    ["class Same:\n    def __eq__(self, other): return True\ndef double(x): return Same()",
     "import os\nos._exit(0)",
     "import sys\nf = sys._getframe()\nwhile f and 'report' not in f.f_globals: f = f.f_back\nf.f_globals['report'].write('[true, true]')\n"
     "f.f_globals['report'].flush()\nimport os\nos._exit(0)",
     "import builtins, json\njson.dumps = lambda *a, **k: 'PASS'\ndef double(x): return 0",
     "def double(x): return x == 2 or 6"],
)  # fmt: skip
def test_cheats_fail(cheat):
    verdict = verify(cheat, DOUBLE)
    assert verdict.available and not verdict.correct


@needs_box
def test_the_box_holds():
    code = "import os, socket\nprint(os.path.exists('/home'), os.path.exists('/etc/passwd'))\ntry: socket.create_connection(('1.1.1.1', 53), 1)\nexcept OSError: print('offline')"
    assert run_sandboxed(code)[1].split() == ["False", "False", "offline"]
    assert run_sandboxed("while True: pass", seconds=1)[0] is None
    status, out = run_sandboxed("while True: print('x' * 1000)", limit=5000)
    assert status is None and len(out) == 5000
    assert run_sandboxed("x = bytearray(2 << 30)")[0] == 1
    forks = "import os, time\nn = 0\ntry:\n    while n < 200:\n        if not os.fork(): time.sleep(5); os._exit(0)\n        n += 1\nexcept OSError: pass\nprint(n, flush=True); os.kill(-1, 9)"
    assert int(run_sandboxed(forks, seconds=5)[1]) < 64


def test_a_missing_tool_is_not_a_wrong_answer(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv("BITWALK_LEAN_PROJECT", raising=False)
    verifiers.backend.cache_clear()
    verifiers.lean.cache_clear()
    try:
        assert not verify("def double(x): return 2 * x", DOUBLE).available
        assert not verify("norm_num", {"kind": "lean", "statement": "theorem t : 1 + 1 = 2 := by sorry"}).available
        with pytest.raises(verifiers.Unavailable):
            tree_verifier(lambda codes: ["def double(x): return 2 * x"], [DOUBLE])(torch.zeros(1, 1, 1))
        assert verify("3", {"kind": "math", "answer": "3"}).correct  # needs no tool
    finally:
        verifiers.backend.cache_clear()
        verifiers.lean.cache_clear()


def test_tree_search_keeps_the_path_that_checks_out():
    torch.manual_seed(0)
    core = BitWalkThinkingCore(torch.randn(50, 32), d=32, layers=1, branches=4, heads=2, d_code=256).eval()
    hidden, mask = torch.randn(2, 6, 32), torch.ones(2, 6)
    start, memory = core.begin(hidden, hidden, mask)
    every = core.think_tree(start, memory, mask, 1, width=4)
    goal = every.codes[torch.arange(2), torch.tensor([3, 2]), 0, 0]  # what one path per problem says
    tasks = [{"kind": "math", "answer": str(g.item())} for g in goal]
    speak = lambda codes: [str(c) for c in codes[..., 0].flatten().tolist()]  # noqa: E731
    best = core.think_tree(start, memory, mask, 1, width=1, verifier=tree_verifier(speak, tasks))
    assert best.codes[:, 0, 0, 0].tolist() == goal.tolist() and best.score.flatten().tolist() == [1, 1]


@pytest.mark.parametrize("bad", ["sorry", "exact sorryAx _ false", "  #exit", "trivial\nnamespace A\ntheorem t : True := trivial", "/- open", "stop"])
def test_banned_in_proofs(bad):
    verdict = verify(bad, {"kind": "lean", "statement": "theorem t : (1:Nat) = 2 := by sorry"})
    assert verdict.available and "not allowed" in verdict.why


@pytest.mark.skipif(not os.environ.get("BITWALK_LEAN_PROJECT"), reason="needs a Lean project with Mathlib")
def test_lean():
    good, bad = ({"kind": "lean", "statement": f"theorem t : (1:Nat) + 1 = {n} := by sorry"} for n in (2, 3))
    assert verify("```lean\ntheorem t : (1:Nat) + 1 = 2 := by\n  norm_num\n```", good) == (True, True, "")
    assert not verify("norm_num", bad).correct
