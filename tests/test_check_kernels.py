"""Checks the judge of generated GPU kernels on kernels whose verdict is known. Needs the GPU and KernelBench."""

import shutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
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
