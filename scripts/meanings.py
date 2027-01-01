"""Equations with one unknown, many English wordings of each, and an exact way back from the English to the equation.

A meaning is a chain of operations on x and the total, such as ((("*", 2), ("+", 5)), 17) for 2*x + 5 = 17. Additions and
multiplications take turns. Inside a product a sum gets a wording with a clear end ("the sum of ... and five"), so every
sentence has exactly one meaning.
"""

from __future__ import annotations

import random
import re
import zlib
from fractions import Fraction
from functools import cache

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
PARTS = {2: "half", 3: "a third", 4: "a quarter", 5: "a fifth", 6: "a sixth", 7: "a seventh", 8: "an eighth", 9: "a ninth"}
MOST = 999
DEMO = "2*x + 5 = 17"  # shown in the report, so never trained on

Meaning = tuple[tuple[tuple[str, int], ...], int]

# (wordings for training, wordings only for the test). "r-" is a number minus the rest; "2*" and "3*" are extra words for these
# two numbers. The "sum" wordings stand inside products.
OPEN = {
    "+": (["{e} plus {n}", "{n} added to {e}", "{e} increased by {n}"], ["{n} more than {e}"]),
    "-": (["{e} minus {n}", "{n} less than {e}", "{e} decreased by {n}"], ["{n} subtracted from {e}"]),
    "r-": (["{n} minus {e}", "{n} reduced by {e}"], ["{n} take away {e}"]),
}
CLOSED = {
    "+": (["the sum of {e} and {n}", "the total of {e} and {n}"], ["the combined value of {e} and {n}"]),
    "-": (["the difference between {e} and {n}", "the result of {e} minus {n}"], ["what remains of {e} without {n}"]),
    "r-": (["the difference between {n} and {e}", "the result of {n} minus {e}"], ["what remains of {n} without {e}"]),
}
TIMES = {
    "*": (["{n} times {e}", "the product of {n} and {e}"], ["{n} multiplied by {e}"]),
    "2*": (["twice {e}", "double {e}"], []),
    "3*": (["triple {e}"], []),
    "/": (["{part} of {e}", "the quotient of {e} and {n}"], ["one part in {n} of {e}"]),
}
EQUALS = (["{e} equals {n}", "{e} is {n}", "{e} gives {n}", "if you take {e}, you get {n}"], ["{e} comes to {n}"])
UNKNOWN = (["a number", "x", "some number"], ["an unknown value"])


def in_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (f"-{ONES[n % 10]}" if n % 10 else "")
    return f"{ONES[n // 100]} hundred" + (f" {in_words(n % 100)}" if n % 100 else "")


NUMBERS = {in_words(n): n for n in range(MOST + 1)} | {str(n): n for n in range(MOST + 1)}


def apply(op: str, value: int, n: int) -> int:
    return {"+": value + n, "-": value - n, "r-": n - value, "*": value * n, "/": value // n}[op]


def draw(rng: random.Random, depth: int) -> Meaning:
    while True:
        value, ops, add = rng.randint(1, 30), [], rng.random() < 0.5
        for _ in range(depth):
            op, n = (rng.choice(("+", "-", "r-")), rng.randint(1, 60)) if add else (rng.choice("*/"), rng.randint(2, 9))
            if op == "/" and value % n:
                break
            value, add = apply(op, value, n), not add
            if not 0 < value <= MOST:
                break
            ops.append((op, n))
        if len(ops) == depth:
            return tuple(ops), value


def left_side(ops: tuple) -> str:
    text = "x"
    for op, n in ops:
        inner = f"({text})" if op in "*/" and " " in text else text
        text = {"+": f"{text} + {n}", "-": f"{text} - {n}", "r-": f"{n} - {text}", "*": f"{n}*{inner}", "/": f"{inner}/{n}"}[op]
    return text


def equation(meaning: Meaning) -> str:
    return f"{left_side(meaning[0])} = {meaning[1]}"


def steps(meaning: Meaning) -> list[Meaning]:
    """The solution: every step takes the outermost operation away, down to x = ..."""
    (ops, total), out = meaning, []
    while ops:
        (*ops, (op, n)) = ops
        total = {"+": total - n, "-": total + n, "r-": n - total, "*": total // n, "/": total * n}[op]
        out.append((tuple(ops), total))
    return out


def split(meaning: Meaning) -> str:
    """The same equation always lands in the same part."""
    text = equation(meaning)
    part = zlib.crc32(text.encode()) % 100
    return "test" if part < 5 or text == DEMO else "valid" if part < 10 else "train"


def say(rng: random.Random, meaning: Meaning, unseen: bool = False) -> str:
    """One wording, with ``unseen`` only from those kept for the test."""
    ops, total = meaning
    number = in_words if rng.random() < 0.5 else str
    pick = lambda pair: rng.choice(pair[unseen])  # noqa: E731
    text = pick(UNKNOWN)
    for i, (op, n) in enumerate(ops):
        if op in "*/":
            table, special = TIMES, f"{n}*" if op == "*" else ""
            words = pick(TIMES[special] if not unseen and special in TIMES and rng.random() < 0.5 else TIMES[op])
        else:
            table = CLOSED if i + 1 < len(ops) or rng.random() < 0.3 else OPEN
            words = pick(table[op])
        text = words.format(e=text, n=number(n), part=PARTS.get(n))
    text = pick(EQUALS).format(e=text, n=number(total))
    return text[0].upper() + text[1:] + "."


NUMBER = "(?P<n>" + "|".join(sorted(map(re.escape, NUMBERS), key=len, reverse=True)) + ")"
PART = "(?P<part>" + "|".join(PARTS.values()) + ")"


def patterns(table: dict) -> list[tuple[str, re.Pattern]]:
    fill = lambda w: re.escape(w).replace(r"\{e\}", "(?P<e>.+)").replace(r"\{n\}", NUMBER).replace(r"\{part\}", PART)  # noqa: E731
    return [(op, re.compile(fill(w))) for op, pair in table.items() for w in (*pair[0], *pair[1])]


READ = {"open": patterns(OPEN), "closed": patterns(CLOSED), "times": patterns(TIMES), "equals": patterns({"=": EQUALS})}


@cache
def readings(text: str, kinds: tuple[str, ...]) -> frozenset:
    """All chains of operations that ``text`` can mean."""
    found = {()} if text in (*UNKNOWN[0], *UNKNOWN[1]) else set()
    for kind in kinds:
        inner = ("closed",) if kind == "times" else ("times",)
        for op, pattern in READ[kind]:
            if m := pattern.fullmatch(text):
                got = m.groupdict()
                n = NUMBERS[got["n"]] if got.get("n") else next(k for k, v in PARTS.items() if v == got["part"]) if got.get("part") else int(op[0])
                found |= {(*rest, (op[-1] if op in TIMES else op, n)) for rest in readings(got["e"], inner)}
    return frozenset(found)


def parse(sentence: str) -> Meaning | None:
    """The meaning of an English sentence, or None if it has none or more than one."""
    text, found = sentence.strip().removesuffix("."), set()
    for text in {text, text[:1].lower() + text[1:]}:
        for _, pattern in READ["equals"]:
            if m := pattern.fullmatch(text):
                found |= {(ops, NUMBERS[m["n"]]) for ops in readings(m["e"], ("open", "closed", "times"))}
    return found.pop() if len(found) == 1 else None


def solution(text: str) -> Fraction | None:
    """x from an equation that a model wrote, or None if it is not a linear one."""
    if not re.fullmatch(r"[\dx+\-*/() ]{1,120}=[\d ]{1,12}", text) or "**" in text or "//" in text:
        return None
    left, right = text.split("=")
    code = re.sub(r"\d+", lambda m: f"F({m[0]})", left)
    try:
        at = [Fraction(eval(code, {"__builtins__": {}, "F": Fraction, "x": Fraction(x)})) for x in (0, 1, 2)]  # digits and + - * / ( ) x only
        total = Fraction(int(right))
        slope = at[1] - at[0]
        return (total - at[0]) / slope if slope and at[2] - at[1] == slope else None
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError):
        return None
