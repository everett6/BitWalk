"""Checks the shared training loop and the saving of results."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import fit, out_path, save  # noqa: E402


@pytest.mark.parametrize("steps", [2, 19, 20, 21, 39, 40, 41])
def test_fit_runs_for_any_number_of_steps(steps):
    w = torch.nn.Parameter(torch.ones(1))
    fit("test", lambda _: (w**2).sum(), [{"params": [w], "lr": 0.1}], steps)
    assert w < 1


def test_unfinished_runs_keep_older_results_and_names_with_dots_stay_apart(tmp_path):
    a, b = out_path(tmp_path / "new" / "x_0.5"), out_path(tmp_path / "new" / "x_0.6")
    save(a, {"n": 1}, "one")
    save(b, {"n": 2}, "two")
    save(a, {"n": 3})
    read = lambda name: (tmp_path / "new" / name).read_text()  # noqa: E731
    assert (read("x_0.5.md"), read("x_0.6.md")) == ("one", "two") and "1" in read("x_0.5.json")
    assert "3" in read("x_0.5.partial.json")
    save(a, {"n": 3}, "three")
    assert sorted(p.name for p in (tmp_path / "new").iterdir()) == ["x_0.5.json", "x_0.5.md", "x_0.6.json", "x_0.6.md"]


def test_groups_warm_up_on_their_own():
    from common import fit

    a, b, seen = (*(torch.nn.Parameter(torch.ones(1)) for _ in range(2)), [])
    fit("t", lambda _: seen.append((a.item(), b.item())) or a.sum() + b.sum(), [{"params": [a], "lr": 0.1, "warmup": 20}, {"params": [b], "lr": 0.1}], 40)
    moved = [[x[i] - y[i] for x, y in zip(seen, seen[1:])] for i in range(2)]
    assert moved[0][0] < 0.02 and moved[1][3] > 0.09 and max(range(39), key=moved[0].__getitem__) in range(17, 23)
    assert moved[0][-1] < 0.01 and moved[1][-1] < 0.01
