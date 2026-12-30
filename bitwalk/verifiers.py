"""Exact rewards for answers that a model wrote: programs, maths and Lean 4 proofs. Adapted from my graph-of-states project.

Model text never runs in this process, and what is expected never enters the sandbox: a program that shares a process with
its tests can find the answer there, or hand back an object that equals everything.
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import sympy
import torch
from torch import Tensor


class Verdict(NamedTuple):
    available: bool  # False: the tool is missing here, so nothing is known about the answer
    correct: bool
    why: str


class Unavailable(RuntimeError):
    pass


# ---------------------------------------------------------------- sandbox

# Only system programs and libraries are visible: other folders hold sockets that lead out of the sandbox.
_BWRAP = (
    "bwrap --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin "
    "--size 67108864 --tmpfs /tmp --dev /dev --remount-ro /dev --unshare-all --new-session --die-with-parent --clearenv --chdir /tmp"
).split()
_LIMITS = "prlimit --as=1073741824 --cpu=12 --fsize=16777216 --core=0 --nproc=64".split()
_DOCKER = (
    "docker run --rm --pull=never -i --network=none --memory=1g --memory-swap=1g --cpus=1 --pids-limit=64 --read-only "
    "--cap-drop=ALL --security-opt=no-new-privileges --user=65534:65534 --tmpfs=/tmp:rw,noexec,nosuid,size=64m"
).split()
_IMAGE = os.environ.get("BITWALK_VERIFIER_IMAGE", "python:3.12-slim")


@lru_cache(maxsize=1)
def backend() -> str | None:
    """Bubblewrap first, because it starts in 20 ms. Tried once for real: being installed does not mean being allowed."""
    for name, test in (("bwrap", [*_BWRAP, *_LIMITS, "/usr/bin/python3", "-c", ""]), ("docker", ["docker", "image", "inspect", _IMAGE])):
        if shutil.which(name) and not subprocess.run(test, capture_output=True, stdin=subprocess.DEVNULL, timeout=20).returncode:
            return name
    return None


def run_sandboxed(code: str, stdin: str = "", seconds: float = 15, limit: int = 4 << 20) -> tuple[int | None, str]:
    """Exit code (None if stopped) and output of a Python program without network, home folder or anything writable."""
    kind, name = backend(), f"bitwalk-{uuid.uuid4().hex}"
    if kind is None:
        raise Unavailable("needs bubblewrap, or Docker with the image " + _IMAGE)
    python = ["-I", "-S", "-c", code]
    command = [*_BWRAP, *_LIMITS, "/usr/bin/python3", *python] if kind == "bwrap" else [*_DOCKER, "--name", name, _IMAGE, "python", *python]
    with tempfile.TemporaryFile() as given:  # a pipe could block both sides
        given.write(stdin.encode())
        given.seek(0)
        try:
            box = subprocess.Popen(command, stdin=given, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except (OSError, ValueError) as e:  # too long for a command line, or it holds a NUL character
            return None, str(e)
        stopped = threading.Event()

        def stop() -> None:
            stopped.set()
            if kind == "docker":
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
            box.kill()

        watchdog = threading.Timer(seconds, stop)
        watchdog.start()
        try:
            with box:
                out = box.stdout.read(limit + 1)  # never more than this in our memory
                if len(out) > limit:
                    stop()
                status = box.wait()
        finally:
            watchdog.cancel()
    return None if stopped.is_set() else status, out[:limit].decode(errors="replace")


# ---------------------------------------------------------------- programs

_CALLS = """
import json, os, sys
job, report = json.load(sys.stdin), os.fdopen(os.dup(1), "w")
os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
scope = {"__name__": "candidate"}
exec(job["code"], scope)
f = getattr(scope["Solution"](), job["name"]) if "Solution" in scope else scope[job["name"]]
report.write(json.dumps([f(*args) for args in job["inputs"]], allow_nan=False))
report.flush()
"""


def code_of(text: str, name: str | None = None) -> str:
    """The last code block that defines ``name``; without one the last Python block, else the last block, else the text."""
    blocks = re.findall(r"```([^\n`]*)\n(.*?)(?:```|\Z)", text, re.S)  # an answer can be cut off inside a block
    python = [code for tag, code in blocks if tag.strip().lower().startswith("py")]
    defines = [code for _, code in blocks if name and re.search(rf"\b(?:def\s+{re.escape(name)}\b|{re.escape(name)}\s*=[^=])", code)]
    return (defines or python or [code for _, code in blocks] or [text])[-1]


def same_value(got, want) -> bool:
    """Equal JSON values; True is not 1, and numbers with a fraction may differ by 1e-6."""
    if isinstance(got, list) and isinstance(want, list):
        return len(got) == len(want) and all(map(same_value, got, want))
    if isinstance(got, dict) and isinstance(want, dict):
        return got.keys() == want.keys() and all(same_value(got[k], want[k]) for k in got)
    if type(got) in (int, float) and type(want) in (int, float) and float in (type(got), type(want)):
        return math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-6)
    return type(got) is type(want) and got == want


def same_output(got: str, want: str) -> bool:
    """The same words; numbers may differ by 1e-6."""

    def near(a: str, b: str) -> bool:
        try:
            return a == b or math.isfinite(float(a)) and math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
        except ValueError:
            return False

    a, b = got.split(), want.split()
    return len(a) == len(b) and all(map(near, a, b))


def check_function(code: str, name: str, cases: list) -> Verdict:
    """``name(*args)``, or the method of a class Solution, on [[args, expected], ...]."""
    if not cases:
        raise ValueError("no test cases")
    status, out = run_sandboxed(_CALLS, json.dumps({"code": code, "name": name, "inputs": [args for args, _ in cases]}))
    try:
        got = json.loads(out)
    except (ValueError, RecursionError):
        got = None
    if status != 0 or type(got) is not list or len(got) != len(cases):
        return Verdict(True, False, "too slow or too much output" if status is None else "crashed")
    wrong = next((i for i, (g, (_, want)) in enumerate(zip(got, cases)) if not same_value(g, want)), None)
    return Verdict(True, wrong is None, "" if wrong is None else f"case {wrong} is wrong")


def check_program(code: str, cases: list[tuple[str, str]]) -> Verdict:
    """A whole program on [[stdin, expected stdout], ...]."""
    if not cases:
        raise ValueError("no test cases")
    for i, (given, want) in enumerate(cases):
        status, out = run_sandboxed(code, given)
        if status != 0:
            return Verdict(True, False, f"case {i}: " + ("too slow or too much output" if status is None else "crashed"))
        if not same_output(out, want):
            return Verdict(True, False, f"case {i} is wrong")
    return Verdict(True, True, "")


# ---------------------------------------------------------------- maths


class Unsupported(ValueError):
    """Not a form this can compare: intervals, matrices, inequalities, words."""


def _factorial(x: sympy.Expr) -> sympy.Expr:
    if not (x.is_Integer and 0 <= x <= 1000):
        raise Unsupported("factorial")
    return sympy.factorial(x)


_FUNCTIONS = {n: getattr(sympy, n) for n in "sqrt sin cos tan log exp".split()} | {"ln": sympy.log, "factorial": _factorial}
_CONSTANTS = {"pi": sympy.pi, "oo": sympy.oo, "i": sympy.I}
_LATEX = {r"\pi": " pi ", r"\infty": " oo ", r"\cdot": "*", r"\times": "*", r"\div": "/"} | {
    rf"\{n}": f" {n} " for n in ("ln", "log", "sin", "cos", "tan", "exp")
}
_TOKEN = re.compile(r"\s*(\d+\.\d*|\.\d+|\d+|[A-Za-z]+|\*\*|[-+*/(),<>])")


def _group(text: str, at: int) -> tuple[str, int]:
    """What stands in the braces that open at ``at`` (or the one character there), and where it ends."""
    while text[at : at + 1] == " ":
        at += 1
    if at >= len(text):
        raise Unsupported("missing argument")
    if text[at] != "{":
        return text[at], at + 1
    depth = 0
    for i in range(at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if not depth:
            return text[at + 1 : i], i + 1
    raise Unsupported("unbalanced braces")


def boxed(text: str) -> str | None:
    """What the last \\boxed{...} holds."""
    starts = [m.end() - 1 for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    try:
        return _group(text, starts[-1])[0] if starts else None
    except Unsupported:
        return None


def _expand(text: str) -> str:
    r"""\frac and \sqrt, however nested, as plain maths."""
    out, at = "", 0
    while found := re.compile(r"\\[dt]?frac|\\sqrt\s*(?:\[([^]]*)\])?").search(text, at):
        out += text[at : found.start()]
        first, at = _group(text, found.end())
        if "frac" in found[0]:
            second, at = _group(text, at)
            out += f"(({_expand(first)})/({_expand(second)}))"
        else:
            out += f"(({_expand(first)})**(1/({_expand(found[1])})))" if found[1] else f" sqrt({_expand(first)})"
    return out + text[at:]


def _plain(text: str) -> str:
    text = text.strip().strip("$").strip().replace("{,}", ",")
    if len(text) > 512:
        raise Unsupported("too long")
    if "<" in text or ">" in text:
        raise Unsupported("inequality")
    text = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{\s*([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\left|\\right|\\[,!;:]|\\displaystyle|\^\{?\\circ\}?|°|\\%|%|\\\$", "", text)
    text = _expand(text.replace(r"\{", "<").replace(r"\}", ">"))
    for word, plain in _LATEX.items():
        text = re.sub(re.escape(word) + r"(?![A-Za-z])", plain, text)
    if "\\" in text:
        raise Unsupported("LaTeX command")
    text = text.replace("{", "(").replace("}", ")").replace("^", "**")
    if re.fullmatch(r"\s*-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*", text):
        text = text.replace(",", "")  # 1,000 is one number
    text = re.sub(r"(\d+)\s*!", r" factorial(\1) ", text)
    equation = re.fullmatch(r"\s*[A-Za-z]\s*=(.*)", text, re.S)
    return equation[1] if equation else text


def _tokens(text: str) -> list[str]:
    """With the products that maths leaves out: 2x, ab, 3(x + 1)."""
    found, at = [], 0
    text = text.strip()
    while at < len(text):
        match = _TOKEN.match(text, at)
        if not match:
            raise Unsupported(f"character {text[at]!r}")
        at, token = match.end(), match[1]
        found.extend(token if token.isalpha() and token not in _FUNCTIONS and token not in _CONSTANTS else [token])
    out: list[str] = []
    for token in found:
        ends = out and (out[-1][-1].isalnum() or out[-1][-1] in ").") and out[-1] not in _FUNCTIONS
        if ends and (token[0].isalnum() or token[0] in "(."):
            out.append("*")
        out.append(token)
    return out


def _parse(text: str) -> tuple[str, list[sympy.Expr]]:
    """("one" | "tuple" | "set", values). Only these node types become SymPy objects; nothing is evaluated as Python."""
    tokens, kind, left = _tokens(_plain(text)), "one", 256
    if tokens[:1] == ["<"] and tokens[-1] == ">":
        kind, tokens = "set", tokens[1:-1]
    if not tokens or "<" in tokens or ">" in tokens:
        raise Unsupported("empty answer or nested set")
    source = "".join(tokens)

    def build(node: ast.AST) -> sympy.Expr:
        nonlocal left
        left -= 1
        if left < 0:
            raise Unsupported("too large")
        match node:
            case ast.Constant():
                digits = ast.get_source_segment(source, node)  # node.value has only 16 digits
                if len(digits) > 100:
                    raise Unsupported("too long")
                return sympy.Rational(digits)
            case ast.Name():
                return _CONSTANTS.get(node.id) or sympy.Symbol(node.id)
            case ast.UnaryOp(op=ast.USub() | ast.UAdd()):
                return build(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
            case ast.Call(func=ast.Name(id=name), args=[one], keywords=[]) if name in _FUNCTIONS:
                return _FUNCTIONS[name](build(one))
            case ast.BinOp():
                a, b = build(node.left), build(node.right)
                match node.op:
                    case ast.Add():
                        return a + b
                    case ast.Sub():
                        return a - b
                    case ast.Mult():
                        return a * b
                    case ast.Div() if b != 0:
                        return a / b
                    case ast.Pow() if b.is_number and abs(sympy.N(b)) <= (4096 if a.is_number and b.is_Integer else 64):
                        if a.is_Rational and max(a.p.bit_length(), a.q.bit_length()) * abs(sympy.N(b)) > 16384:
                            raise Unsupported("too large")
                        return a**b
        raise Unsupported("expression")

    tree = ast.parse(source, mode="eval").body
    if isinstance(tree, ast.Tuple):
        return "tuple" if kind == "one" else kind, [build(x) for x in tree.elts]
    return kind, [build(tree)]


def _equal(a: sympy.Expr, b: sympy.Expr) -> bool:
    gap = a - b
    if gap.has(sympy.nan, sympy.zoo):
        return a == b
    symbols = sorted(gap.free_symbols, key=str)
    if not symbols:
        return a == b or bool(abs(sympy.N(gap, 60)) < sympy.Rational(1, 10**40))
    # At eight points before the slow proof: nearly every wrong answer ends here.
    rng = random.Random(0)
    for _ in range(8):
        value = sympy.N(gap.subs({s: sympy.Rational(rng.randint(-97, 97), rng.randint(1, 13)) for s in symbols}), 60)
        if not value.is_number or not abs(value) < sympy.Rational(1, 10**30):
            return False
    return True


def _late(*_) -> None:
    raise TimeoutError("maths took too long")


def equivalent(answer: str, truth: str) -> bool:
    """Whether two answers are the same number, expression, tuple or set. Raises Unsupported if it cannot tell."""
    alarm = threading.current_thread() is threading.main_thread()  # shortcut: no time limit in other threads, only the size limits
    if alarm:
        before = signal.signal(signal.SIGALRM, _late)
        signal.setitimer(signal.ITIMER_REAL, 2)
    try:
        (kind, a), (other, b) = _parse(answer), _parse(truth)
        if kind != other or len(a) != len(b):
            return False
        if kind != "set":
            return all(map(_equal, a, b))
        for x in a:
            match = next((y for y in b if _equal(x, y)), None)
            if match is None:
                return False
            b.remove(match)
        return True
    except (SyntaxError, TypeError, OverflowError, RecursionError, MemoryError) as e:
        raise Unsupported(str(e)) from e
    finally:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, before)


def check_math(text: str, truth: str) -> Verdict:
    """The last \\boxed{...}, or else the last line, against ``truth``."""
    equivalent(truth, truth)  # a truth that cannot be read is our mistake, not the model's
    lines = text.strip().splitlines() or [""]
    answer = boxed(text) or re.sub(r"^\s*(?:final answer|answer)\s*:\s*", "", lines[-1], flags=re.I).rstrip(". ")
    try:
        right = equivalent(answer, truth)
    except (Unsupported, TimeoutError) as e:
        return Verdict(True, False, f"cannot be read: {e}")
    return Verdict(True, right, "" if right else "wrong value")


# ---------------------------------------------------------------- Lean

_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
# A proof is tactics only. A new command could define other things under the target's name, or stop Lean before the check.
_BANNED = re.compile(
    r"\b(?:sorry|sorryAx|admit|stop|axiom|unsafe|implemented_by|extern|opaque|native_decide|run_cmd|run_tac|by_elab|elab|elab_rules|macro"
    r"|macro_rules|syntax|initialize|builtin_initialize|decl_name%)|#\s*\w|/-|\bdebug\."
    r"|^\s*(?:@\[|(?:private|protected|noncomputable|partial|local|scoped|attribute|instance|namespace|section|end|open|universe|variable"
    r"|theorem|lemma|def|abbrev|example|notation|infix\w*|prefix|postfix|structure|inductive|class|export|mutual)\b)",
    re.M,
)


@lru_cache(maxsize=1)
def lean() -> tuple[Path, Path, Path, str]:
    """Lean, elan's folder, a built Mathlib project (BITWALK_LEAN_PROJECT) and its search path."""
    elan = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan")).resolve()
    if not (project := os.environ.get("BITWALK_LEAN_PROJECT")) or not (root := Path(project).resolve()).joinpath("lean-toolchain").exists():
        raise Unavailable("needs BITWALK_LEAN_PROJECT, the folder of a built Lean project with Mathlib")
    program = elan / "toolchains" / (root / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---") / "bin/lean"
    if not program.exists() or not shutil.which("bwrap"):
        raise Unavailable(f"needs bubblewrap and {program}")
    found = subprocess.run([elan / "bin/lake", "env", "printenv", "LEAN_PATH"], cwd=root, capture_output=True, text=True, timeout=120)
    if found.returncode:
        raise Unavailable("lake cannot read the Lean project")
    tools = program, elan, root, found.stdout.strip()
    # The first load of Mathlib from disk can take minutes. That must not count as a slow proof.
    try:
        ready = _run_lean(tools, "import Mathlib\n", 900).returncode == 0
    except subprocess.TimeoutExpired:
        ready = False
    if not ready:
        raise Unavailable("Lean cannot load Mathlib")
    return tools


def _run_lean(tools: tuple[Path, Path, Path, str], source: str, seconds: float) -> subprocess.CompletedProcess:
    program, elan, project, path = tools
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder, "Check.lean")
        file.write_text(source)
        binds = [x for p in (elan, project) for x in ("--ro-bind", str(p), str(p))]
        command = [*_BWRAP, "--proc", "/proc", *binds, "--ro-bind", str(file), "/work/Check.lean", "--setenv", "LEAN_PATH", path]
        command += ["--setenv", "HOME", "/tmp", str(program), "-M", "8192", "/work/Check.lean"]
        return subprocess.run(command, capture_output=True, text=True, timeout=seconds)


def check_proof(statement: str, text: str, seconds: float = 120) -> Verdict:
    """The tactics in ``text`` prove ``statement`` ("theorem name ... : ... := by sorry") from Mathlib's usual axioms."""
    blocks = re.findall(r"```(?:lean4?)?\s*\n(.*?)```", text, re.S | re.I)
    proof = blocks[-1] if blocks else text
    if again := re.search(r"\b(?:theorem|lemma)\s.*?:=\s*by\b", proof, re.S):  # the model may repeat the statement
        proof = proof[again.end() :]
    if banned := _BANNED.search(proof):
        return Verdict(True, False, f"not allowed in a proof: {banned[0].strip()}")
    tools = lean()
    head = re.sub(r"^\s*import .*$", "", re.sub(r":=\s*(?:by)?\s*(?:sorry)?\s*$", "", statement), flags=re.M)
    name = f"target_{uuid.uuid4().hex}"  # secret, so a proof cannot print a clean report about itself
    head, found = re.subn(r"^(\s*)(?:theorem|lemma)\s+[^\s(\[{:]+", rf"\1theorem {name}", head, flags=re.M)
    if found != 1:
        raise ValueError("expected exactly one theorem")
    lines = proof.strip("\n").splitlines()
    margin = min((len(x) - len(x.lstrip()) for x in lines if x.strip()), default=0)
    body = "\n".join("  " + x[margin:] for x in lines)
    source = f"import Mathlib\nopen BigOperators Real Nat Topology Rat\n\n{head} := by\n{body}\n\n#print axioms {name}\n"
    try:
        done = _run_lean(tools, source, seconds)
    except subprocess.TimeoutExpired:
        return Verdict(True, False, "too slow")
    if done.returncode or ": error" in done.stdout:
        error = re.search(r"error.*", done.stdout + done.stderr, re.S)
        return Verdict(True, False, error[0][:500] if error else "Lean failed")
    # The report on the axioms is the last thing in the file, so it is also the last thing Lean says.
    report = re.search(rf"'{name}' (?:does not depend on any axioms|depends on axioms: \[([^]]*)\])\s*\Z", done.stdout)
    if not report:
        return Verdict(True, False, "no report on the axioms")
    extra = {x.strip() for x in (report[1] or "").split(",") if x.strip()} - _AXIOMS
    return Verdict(True, not extra, f"uses {sorted(extra)}" if extra else "")


# ---------------------------------------------------------------- one door for all


def verify(text: str, task: dict) -> Verdict:
    """``task`` is {"kind": "math", "answer"}, {"kind": "function", "name", "cases"}, {"kind": "program", "cases"} or
    {"kind": "lean", "statement"}. A missing tool gives ``available=False``, never a wrong mark."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    try:
        match task["kind"]:
            case "math":
                return check_math(text, task["answer"])
            case "function":
                return check_function(code_of(text, task["name"]), task["name"], task["cases"])
            case "program":
                return check_program(code_of(text), task["cases"])
            case "lean":
                return check_proof(task["statement"], text)
    except Unavailable as e:
        return Verdict(False, False, str(e))
    raise ValueError(f"unknown kind {task['kind']!r}")


def tree_verifier(speak: Callable[[Tensor], list[str]], tasks: list[dict]) -> Callable[[Tensor], Tensor]:
    """For ``BitWalkThinkingCore.think_tree(verifier=...)``. ``speak`` writes thoughts (n, N, R) as n * N texts, one task per problem.

    It looks at the true answers: good for training the value head and as an upper limit, never as a test score.
    """

    def score(codes: Tensor) -> Tensor:
        n, paths = codes.shape[:2]
        texts, known = speak(codes), {}
        for i, text in enumerate(texts):
            if (key := (i // paths, text)) not in known:
                known[key] = verify(text, tasks[key[0]])
                if not known[key].available:
                    raise Unavailable(known[key].why)  # zero would teach that right answers are wrong
        marks = [float(known[i // paths, text].correct) for i, text in enumerate(texts)]
        return torch.tensor(marks, device=codes.device).view(n, paths)

    return score
