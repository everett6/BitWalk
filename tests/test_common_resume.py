"""An interrupted benchmark continues only from a run with the same arguments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import finished_arms, save  # noqa: E402


def test_resume_needs_the_same_arguments(tmp_path):
    dest, args = tmp_path / "run", {"steps": 3, "seed": 0}
    assert finished_arms(dest, args) == ({}, {})
    save(dest, {"args": args, "results": {"a": 1}, "train_log": {"a": []}})
    assert finished_arms(dest, args) == ({"a": 1}, {"a": []})
    assert finished_arms(dest, args | {"seed": 1}) == ({}, {})
    save(dest, {}, "done")
    assert finished_arms(dest, args) == ({}, {})  # a finished run starts afresh
