"""The problems and the schedule of scripts/bench_latent_tree_search.py."""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_latent_tree_search import deduction, taken_away, tracking  # noqa: E402


def reachable(facts: dict[str, list[str]], start: str) -> dict[str, int]:
    depth, todo = {start: 0}, [start]
    for a in todo:
        for b in facts.get(a, []):
            depth[b] = depth[a] + 1
            todo.append(b)
    return depth


def test_deduction_has_one_right_option_and_an_equal_decoy():
    for seed in range(200):
        hops = 2 + seed % 5
        text, steps, answer = deduction(random.Random(seed), hops)
        facts: dict[str, list[str]] = {}
        for a, b in re.findall(r"Every (\w) is a (\w)", text):
            facts.setdefault(a, []).append(b)
        start, *options = re.search(r"Tom is a (\w)\. Is Tom a (\w) or a (\w)\?", text).groups()
        depth = reachable(facts, start)
        assert [o for o in options if o in depth] == [answer] and depth[answer] == hops == len(steps) and steps[-1] == answer
        assert all(b in facts[a] for a, b in zip([start, *steps], steps))
        assert not facts.keys() & set(options)  # both options are leaves, so neither stands out


def test_tracking_matches_a_solver():
    for seed in range(200):
        hops = 2 + seed % 5
        text, steps, answer = tracking(random.Random(seed), hops)
        known = {a: int(v) for a, v in re.findall(r" (\w) =(\d);", text)}
        rules = re.findall(r" (\w) = (\w) \+(\d);", text)
        for _ in rules:
            known |= {b: (known[a] + int(c)) % 10 for b, a, c in rules if a in known}
        assert len(known) == 12 and known[re.search(r"What is (\w)\?", text)[1]] == int(answer) == int(steps[-1])
        assert len(steps) == hops


def test_written_steps_leave_one_by_one():
    gone = [taken_away(p / 1000, 4) for p in range(1000)]
    assert gone[99] == 0 and gone[100] == 1 and gone[599] == gone[-1] == 4
    assert all(b - a in (0, 1) for a, b in zip(gone, gone[1:]))
