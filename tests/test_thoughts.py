"""The problems shared by bench_emergent_language.py and bench_thinking_core.py."""

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from thoughts import PLACES, chain, patch, repair, same, sums, traps  # noqa: E402


@pytest.mark.parametrize("hops", [1, 12, 64])
@pytest.mark.parametrize("places", [4, PLACES])
def test_chain_and_sums_can_be_followed_from_the_text_alone(hops, places):
    for seed in range(20):
        row = chain(random.Random(seed), hops, places)
        road, at = dict(re.findall(r" (\w) (\w),", row.facts)), re.search(r"Start: (\w)", row.question)[1]
        for step in row.steps:
            assert step == f"\nFrom {at} we go to {road[at]}."
            at = road[at]
        assert row.answer.strip() == at and len(road) == places
        row = sums(random.Random(seed), hops, places)
        road = {a: (b, int(n)) for b, a, n in re.findall(r"(\w) = (\w) \+(\d);", row.facts)}
        at, value = re.search(r"Start: (\w) = (\d)", row.question).groups()
        value = int(value)
        for _ in range(hops):
            at, add = road[at]
            value = (value + add) % 10
        assert int(row.answer) == value and len(row.steps) == hops


@pytest.mark.parametrize("hops", [2, 6])
def test_only_one_first_road_leads_to_the_goal_and_there_are_dead_ends(hops):
    for seed in range(50):
        row = traps(random.Random(seed), hops)
        roads = re.findall(r" (\w) (\w),", row.facts)
        start, goal = re.search(r"Start: (\w)\nGoal: (\w)", row.question).groups()
        reach = lambda x, n: {x} if not n else {z for a, b in roads if a == x for z in reach(b, n - 1)}  # noqa: B023, E731
        first = [b for a, b in roads if a == start]
        assert [b for b in first if goal in reach(b, hops - 1)] == [row.answer.strip()]
        assert len(first) == 3 and len({b for _, b in roads}) == len(roads) and len(row.steps) == hops


def test_repairs_fix_what_the_failing_call_shows():
    for seed in range(50):
        row = repair(random.Random(seed), 3)
        problem, broken = row.program
        assert broken != problem.code and patch(broken, row.answer.strip()) == problem.code
        assert patch(broken, "no line") == patch(broken, "99 x") == broken


def test_answers_are_compared_after_the_word_answer():
    row = chain(random.Random(0), 2)
    assert same(row.steps[0] + "\nAnswer:" + row.answer, row) and not same(row.steps[0], row)
