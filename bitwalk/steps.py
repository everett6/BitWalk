"""Plans for ordinary text: every step of a written solution becomes one of four step types, so a plan is a walk."""

from __future__ import annotations

import re

STEPS = 31  # the 32nd slot marks the end of the plan


def split_steps(text: str) -> list[str]:
    """Sentences and lines; a long tail is merged into the last step."""
    parts = [s.strip() for s in re.split(r"(?<=[.!?$])\s+(?=[A-Z\\$])|\n+", text) if s.strip()]
    return parts[: STEPS - 1] + [" ".join(parts[STEPS - 1 :])] if len(parts) > STEPS else parts


def split_lines(code: str) -> list[str]:
    """Code lines in at most 31 consecutive groups of nearly equal size."""
    lines = [s for s in code.splitlines() if s.strip()]
    n = min(STEPS, len(lines))
    return ["\n".join(lines[i * len(lines) // n : (i + 1) * len(lines) // n]) for i in range(n)]


def boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, or None."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, begin = 0, start + len("\\boxed")
    for i in range(begin, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[begin + 1 : i]
    return None


def normalise(answer: str) -> str:
    """Spelling-level clean-up of a LaTeX answer.

    shortcut: x+1 and 1+x count as different, use a symbolic checker if arms ever differ by such answers
    """
    s = re.sub(r"\\(?:text|mbox|mathrm|textbf)\{([^{}]*)\}", r"\1", answer)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\left|\\right|\\[!,;: ]|\\\$|\$|\^\{?\\circ\}?|\\%|%|\s", "", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s).rstrip(".")
    s = re.sub(r"^[a-zA-Z]=", "", s)
    s = re.sub(r"^(-?)\\frac\{(-?\d+)\}\{(\d+)\}$", r"\1\2/\3", s)
    if re.fullmatch(r"-?\d*\.\d+|-?\d+\.0*", s):
        s = f"{float(s):.15g}"
    return s
