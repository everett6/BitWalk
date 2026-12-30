"""The audit finds planted copies, and draws the problems that the benchmark draws."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import split_audit  # noqa: E402
from split_audit import drawn, overlaps, roads, exam, words  # noqa: E402
from thoughts import chain, sums  # noqa: E402


def test_finds_copies_and_near_copies_only():
    text = "Tom has three red apples and gives two of them to his sister Ann before lunch"
    test = [words(text), words("Who wrote the opera about the sea?"), words(text.replace("lunch", "dinner")), words("Hi")]
    train = [words("A train leaves the station at noon."), words(text.upper() + "!")]
    assert [(round(a, 2), i, j) for a, i, j in overlaps(train, test, 0.8)] == [(1.0, 1, 0), (0.87, 1, 2)]


def test_order_of_roads_does_not_hide_a_copy():
    for make in (chain, sums):
        facts = make(random.Random(1), 4).facts
        head, body = facts.split(":")
        mark = facts[-1]
        turned = head + ":" + "".join(x + mark for x in reversed(body.split(mark)[:-1]))
        assert turned != facts and roads(turned) == roads(facts) and len(roads(facts)) == 20
        assert overlaps([roads(turned)], [roads(facts)], 0.8)[0][0] == 1


def test_draws_the_same_problems_as_the_benchmark(monkeypatch):
    rng = random.Random("train 0 5")
    for task, make in (("chain", chain), ("sums", sums)):
        facts = list(drawn(task, 10, 4, 0))
        assert len(facts) == 10 * 4 * 2 + 1000 * 4
        for hops in (2, 8):  # any number of steps gives these facts
            rng = random.Random("train 0 5")
            assert [make(rng, hops, split_audit.bench.places(0.5)).facts for _ in range(4)] == facts[20:24]
    rng = random.Random("test 0 chain 8")
    assert exam("chain", 3, 0)[3:6] == [chain(rng, 8).facts for _ in range(3)]
