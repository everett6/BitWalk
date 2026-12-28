"""The turtle puzzles of the HALT benchmark: planner and rule checker must agree, although they share no code path."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_variable_halt as b  # noqa: E402

PUZZLES = b.generate(50, "cpu", torch.Generator().manual_seed(0))  # slow, so made once


def test_shortest_walks_pass_the_checker_and_filler_does_not_stop():
    p = PUZZLES
    assert sorted(set(p.length.tolist())) == list(range(4, 29))
    walk = b.shortest_walks(p, fixed=False)
    out = b.judge(p, torch.where(walk < 0, b.HALT, walk)[:, None])
    assert out["ends"].all() and (out["solved_at"][:, 0] == p.length).all() and (out["moves"][:, 0] == p.length).all()
    out = b.judge(p, b.shortest_walks(p, fixed=True)[:, None])
    assert (out["solved_at"][:, 0] == p.length).all() and (out["moves"] == 32).all()


def test_an_early_or_late_stop_is_not_a_clean_end():
    p = PUZZLES
    walk = b.shortest_walks(p, fixed=False)
    early = torch.where(walk < 0, b.HALT, walk)
    early[torch.arange(50), p.length - 1] = b.HALT
    out = b.judge(p, early[:, None])
    assert not out["ends"].any() and (out["solved_at"] == b.FAR).all()
