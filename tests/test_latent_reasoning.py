"""The problems, the schedule and the int64 thoughts of scripts/bench_latent_reasoning.py."""

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_latent_reasoning import LETTERS, LONGEST, Thinker, problem, schedule  # noqa: E402


def test_the_walk_follows_the_map():
    pairs, walk = problem(random.Random(0), 16)
    step = dict(pairs)
    assert len(step) == len(set(step.values())) == len(LETTERS) and len(walk) == len(set(walk)) == 17
    assert all(step[a] == b for a, b in zip(walk, walk[1:]))


def test_written_steps_leave_one_by_one_and_are_gone_in_time():
    gone = [schedule(s, 1000, LONGEST) for s in range(1000)]
    assert gone[99] == 0 and gone[100] == 1 and gone[600] == LONGEST == gone[-1]
    assert all(b - a in (0, 1) for a, b in zip(gone, gone[1:]))
    assert max(schedule(s, 1000, 3) for s in range(1000)) == 3


def test_a_bitwalk_thought_is_one_exact_int64_and_still_learns():
    torch.manual_seed(0)
    thinker, hidden = Thinker(torch.randn(50, 16), "bitwalk"), torch.randn(5, 16)
    seen = []
    thinker.bridge.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    thinker(hidden).square().sum().backward()
    assert thinker.read.weight.grad.abs().sum() >= 0 and seen[0].requires_grad
    thinker.eval()(hidden)
    codec = thinker.codec
    assert torch.allclose(codec.encode(codec.decode(seen[1])), seen[1], atol=1e-5)
    assert codec.decode(seen[1]).equal(codec.pack_int64(thinker.read(hidden).unflatten(-1, (32, 4)).argmax(-1)))
