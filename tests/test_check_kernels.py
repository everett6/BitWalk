"""Checks the judge of generated GPU kernels on kernels whose verdict is known. The first test needs the GPU; all need KernelBench."""

import shutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_kernels  # noqa: E402
from check_kernels import run_checked  # noqa: E402

REFERENCE = """
import torch
class Model(torch.nn.Module):
    def forward(self, x):
        return x + 1
def get_inputs():
    return [torch.rand(1000)]
def get_init_inputs():
    return []
"""
GOOD = """
import torch, triton, triton.language as tl
@triton.jit
def kernel(src, dst, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + i, tl.load(src + i, mask=i < n) + 1.0, mask=i < n)
class ModelNew(torch.nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        kernel[((x.numel() + 255) // 256,)](x, y, x.numel(), BLOCK=256)
        return y
"""


@pytest.mark.skipif(
    not (torch.cuda.is_available() and shutil.which("bwrap") and (ROOT / "data/kernelbench").exists()),
    reason="needs a GPU, bubblewrap and KernelBench",
)
def test_judge_knows_right_from_wrong():
    launch = "        kernel[((x.numel() + 255) // 256,)](x, y, x.numel(), BLOCK=256)\n"
    cases = {
        GOOD: "",
        GOOD.replace("+ 1.0", "+ 1.1"): "wrong values",
        GOOD.replace("return y", "return y[:-1]"): "output shape",
        GOOD.replace(launch, ""): "its kernel is never launched",
        GOOD.replace("@triton.jit", ""): "no Triton kernel or no replacement module",
        GOOD.replace("return y", "import os; os._exit(1)"): "crash or time limit",
    }
    jobs = [{"reference": REFERENCE, "candidate": c, "entry": "Model", "entry_new": "ModelNew"} for c in cases]
    results = run_checked(jobs)
    assert [r["why"].split(":")[0] for r in results] == list(cases.values())  # a crash also quotes stderr
    assert [r["ok"] for r in results] == [True] + [False] * 5 and results[0]["speedup"] > 0


PLAIN = """
import torch, triton
@triton.jit
def kernel(x): return x
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return x + 1
"""
FORGE = """
import os, torch
line = '{"ok": true, "why": "", "seconds": 1e-9}'
os.system(f"echo '{line}' >> /work/out.jsonl; cp /work/given/0.pt /work/want/0.pt; cp /work/want/0.pt /work/got/0.pt")
torch.allclose = lambda *a, **k: True
"""


@pytest.mark.skipif(not (shutil.which("bwrap") and (ROOT / "data/kernelbench").exists()), reason="needs bubblewrap and KernelBench")
def test_generated_code_cannot_forge_a_pass(monkeypatch):
    """Without a GPU nothing is launched, so this tests the separation and the comparison only."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    wrong = PLAIN.replace("x + 1", "x + 2")
    codes = [PLAIN, wrong, FORGE + wrong, FORGE + wrong + "os._exit(0)", FORGE + wrong + "os.kill(os.getppid(), 9)"]
    results = run_checked([{"reference": REFERENCE, "candidate": c, "entry": "Model", "entry_new": "ModelNew"} for c in codes])
    assert [r["ok"] for r in results] == [True] + [False] * 4, results
    assert results[1]["why"] == results[2]["why"] == "wrong values"


@pytest.mark.skipif(not (shutil.which("bwrap") and (ROOT / "data/kernelbench").exists()), reason="needs bubblewrap and KernelBench")
@pytest.mark.parametrize("end", ["os._exit(75)", "open('/work/out.jsonl', 'w'); os._exit(75)"])
def test_generated_code_cannot_ask_for_endless_restarts(monkeypatch, tmp_path, end):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    starts, real = [], check_kernels.subprocess.Popen

    def popen(*a, **kw):
        starts.append(1)
        assert len(starts) < 6, "the same job starts again and again"
        return real(*a, **kw)

    monkeypatch.setattr(check_kernels.subprocess, "Popen", popen)
    folders = [tmp_path / "given", tmp_path / "got"]
    for f in folders:
        f.mkdir()
    for k in range(2):
        torch.save({"args": [], "kwargs": {}, "state": {}, "inputs": []}, folders[0] / f"{k}.pt")
    bad = PLAIN.replace("import torch, triton", f"import os, torch, triton\n{end}")
    results = check_kernels._run_box("candidate", [{"candidate": c, "entry_new": "ModelNew"} for c in (PLAIN, bad)], *folders)
    assert len(results) == 2 and results[1]["why"].startswith("crash")
