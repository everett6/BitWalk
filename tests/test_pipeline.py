"""The reward side of scripts/pipeline.py: who gets credit, and what counts as solved."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pipeline import advantages, won  # noqa: E402

LEVEL = "#" * 10 + "#@$.######" + "#" * 80


def test_advantages_compare_only_within_a_level():
    gain = advantages(torch.tensor([[1.0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]]))
    assert gain[0, 0] > 0 and (gain[0, 1:] < 0).all()
    assert gain[1:].abs().max() == 0  # nothing to learn when every try scores the same
    assert gain.sum(1).abs().max() < 1e-5


def test_only_plans_that_solve_the_level_are_won():
    right, left = 3, 2
    assert won([LEVEL] * 4, [[right], [left], None, []]) == [True, False, False, False]
    assert won([LEVEL], [[left, right]]) == [True]  # a blocked move does nothing, as in the game
