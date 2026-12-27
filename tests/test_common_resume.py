"""An interrupted benchmark continues only with the same arguments, and stages wait until the last one is learned."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import Stages, finished_arms, save  # noqa: E402


def test_resume_needs_the_same_arguments(tmp_path):
    dest, args = tmp_path / "run", {"steps": 3, "seed": 0}
    assert finished_arms(dest, args) == ({}, {})
    save(dest, {"args": args, "results": {"a": 1}, "train_log": {"a": []}})
    assert finished_arms(dest, args) == ({"a": 1}, {"a": []})
    assert finished_arms(dest, args | {"seed": 1}) == ({}, {})
    save(dest, {}, "done")
    assert finished_arms(dest, args) == ({}, {})  # a finished run starts afresh


def test_a_stage_ends_only_when_it_is_learned():
    stages = Stages(2)
    for step in range(100):
        stages.update(step, 1.0)
    assert stages.now == 0
    for step in range(100, 200):
        stages.update(step, 0.0)
    assert stages.now == 2 and stages.reached == [124 - 2, 124 - 2 + 25]  # the first 23 zeros leave a mean of 0.08
