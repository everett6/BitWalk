import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_semantic_codec as bench  # noqa: E402
from meanings import DEMO, draw, equation, parse, say, solution, split, steps  # noqa: E402

from bitwalk import SemanticCodec  # noqa: E402

TWO_X = ((("*", 2), ("+", 5)), 17)


def test_every_sentence_has_exactly_its_own_meaning():
    rng = random.Random(1)
    for i in range(1500):
        m = draw(rng, 1 + i % 6)
        assert parse(say(rng, m, unseen=i % 2 == 1)) == m


def test_the_two_example_sentences_and_what_is_not_a_meaning():
    assert parse("Twice a number plus five equals seventeen.") == parse("Five added to two times a number is seventeen.") == TWO_X
    assert equation(TWO_X) == DEMO and split(TWO_X) == "test"
    assert [equation(m) for m in steps(TWO_X)] == ["2*x = 12", "x = 6"]
    assert parse("Twice a number plus five.") is parse("") is parse("Hello equals five.") is None


def test_the_steps_end_at_the_solution_of_the_equation():
    rng = random.Random(2)
    for i in range(300):
        m = draw(rng, 1 + i % 6)
        *_, last = steps(m)
        assert last[0] == () and all(solution(equation(s)) == last[1] for s in (m, *steps(m)))


@pytest.mark.parametrize("text", ["", "x", "x = ", "5 = 5", "x*x = 4", "9**9**9 = x", "x/0 = 1", "2 x = 4", "__import__('os') = 1", "((x = 1"])
def test_broken_equations_have_no_solution(text):
    assert solution(text) is None


def test_training_never_sees_test_equations_or_test_wordings():
    held = [m for name in ("valid", "new", "wording", "deep") for m, _, _ in bench.column(name, 40)]
    assert not any(split(m) == "train" for m in held)
    rng = random.Random(3)
    text = " ".join(say(rng, bench.meaning(rng, "train")).lower() for _ in range(3000))
    for phrase in ("more than", "subtracted from", "take away", "combined value", "what remains", "multiplied by", "one part in", "comes to", "unknown value"):
        assert phrase not in text
    assert all(a != b and parse(a) == parse(b) == m for m, a, b in bench.column("wording", 40))


def codec(**kw) -> SemanticCodec:
    torch.manual_seed(0)
    return SemanticCodec(torch.randn(50, 32), registers=3, d=64, words=torch.randn(40, 32), **kw)


@pytest.mark.parametrize("snap", [True, False])
def test_shapes_and_gradients(snap):
    c, x = codec(snap=snap), torch.randn(5, 9, 32)
    state = c.encode(x, x, torch.ones(5, 9))
    assert state.codes.shape == (5, 1, 3) and state.codes.dtype == torch.int64 and state.v.shape == (5, 1, 3, 256)
    c.decode(state.v[:, 0]).square().sum().backward()
    assert c.read.start[1].weight.grad.abs().sum() > 0 and c.layers[0].mlp[1].weight.grad.abs().sum() > 0


def test_stored_codes_give_the_same_vectors_and_padding_changes_nothing():
    c, x = codec().eval(), torch.randn(5, 9, 32)
    state = c.encode(x, x, torch.ones(5, 9))
    assert torch.allclose(c.vectors(state.codes), state.v, atol=1e-5)
    wide, mask = torch.cat([torch.randn(5, 4, 32), x], 1), torch.cat([torch.zeros(5, 4), torch.ones(5, 9)], 1)
    assert torch.allclose(c.encode(wide, wide, mask).logits, state.logits, atol=1e-3)


def test_the_stop_rule_takes_the_fewest_codes_that_pass():
    result = lambda maths, english: {"valid": {"maths": [True] * maths + [False] * (10 - maths), "english": [True] * english + [False] * (10 - english)}}  # noqa: E731
    assert bench.chosen({"1 int64": result(9, 8), "2 int64": result(9, 9), "4 int64": result(10, 10)}) == "2 int64"
    assert bench.chosen({"1 int64": result(8, 9), "4 int64": result(0, 10), "4 free vectors": result(10, 10)}) is None
