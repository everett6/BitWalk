"""Runs generated Triton kernels and compares them with the PyTorch original. Started by ``run_checked`` in a sandbox.

Reads jobs [{"reference", "candidate", "entry", "entry_new"}] from argv[1]; appends one JSON line per job to argv[2].
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESTART = 75  # exit code for "carry on in a new process"
MEMORY_MB = 2500  # per sandbox; Python with PyTorch and CUDA needs about 1,000


def memory_mb() -> int:
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 2**20


def stop_when_full() -> None:
    while memory_mb() < MEMORY_MB:
        time.sleep(0.02)
    os.write(2, b"used too much memory")
    os._exit(1)


def run_checked(jobs: list[dict]) -> list[dict]:
    """One result {"ok", "why", "speedup"} per job, in order, from two sandboxes at a time."""
    with ThreadPoolExecutor(2) as pool:
        halves = list(pool.map(_run_box, (jobs[::2], jobs[1::2])))
    return [halves[i % 2][i // 2] for i in range(len(jobs))]


def _run_box(jobs: list[dict], limit: int = 20) -> list[dict]:
    """A crash or a hang only costs the kernel that caused it."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs_file, out_file = Path(tmp, "jobs.json"), Path(tmp, "out.jsonl")
        jobs_file.write_text(json.dumps(jobs))
        out_file.touch()
        devices = [a for d in Path("/dev").glob("nvidia*") for a in ("--dev-bind", str(d), str(d))]
        # No network, no access to the home folder beyond this project and Python, nothing writable but /tmp.
        box = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr"]
        box += ["--ro-bind", "/etc", "/etc", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"]
        box += ["--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin", "--proc", "/proc", "--dev", "/dev", *devices, "--ro-bind", "/sys", "/sys"]
        box += ["--tmpfs", "/tmp", "--ro-bind", str(ROOT), str(ROOT), "--ro-bind", sys.base_prefix, sys.base_prefix]
        box += ["--bind", tmp, "/work", "--chdir", "/tmp", "--clearenv", "--setenv", "HOME", "/tmp"]
        box += ["--setenv", "PATH", "/usr/bin:/bin", "--setenv", "OMP_NUM_THREADS", "2"]
        command = [*box, sys.executable, "-W", "ignore", str(Path(__file__).resolve()), "/work/jobs.json", "/work/out.jsonl"]
        done = 0
        while done < len(jobs):
            child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            last, seen = time.time(), done
            while child.poll() is None:
                time.sleep(0.05)
                now = out_file.read_text().count("\n")
                if now > seen:
                    last, seen = time.time(), now
                # The first job also pays for starting Python, PyTorch and CUDA.
                if time.time() - last > limit + (40 if seen == done else 0):
                    child.kill()
            error = child.communicate()[1]
            done = out_file.read_text().count("\n")
            if done < len(jobs) and child.returncode != RESTART:
                why = "crash or time limit: " + error.strip()[-150:]
                with out_file.open("a") as f:
                    f.write(json.dumps({"ok": False, "why": why, "speedup": None}) + "\n")
                done += 1
        return [json.loads(line) for line in out_file.read_text().splitlines()]


def static_problem(code: str, entry_new: str) -> str | None:
    """KernelBench's own bypass checks, plus: no PyTorch operation may do the work."""
    # Loaded by path: the folder's profile.py would otherwise hide Python's own module of that name.
    file = ROOT / "data/kernelbench/src/kernelbench/kernel_static_checker.py"
    spec = importlib.util.spec_from_file_location("kernel_static_checker", file)
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    if "@triton.jit" not in code or not re.search(rf"class {re.escape(entry_new)}\b", code):
        return "no Triton kernel or no replacement module"
    try:
        compile(code, "candidate", "exec")
    except (SyntaxError, ValueError) as e:
        return f"syntax: {e}"
    for check in (rules.check_code_bypass, rules.check_torch_computation_ops):
        found, why = check(code)
        if found:
            return why
    return None


def main() -> None:
    import torch
    import triton.runtime.jit
    from torch._inductor.runtime import triton_heuristics

    torch.cuda.set_per_process_memory_fraction(0.35)
    threading.Thread(target=stop_when_full, daemon=True).start()
    # KernelBook was made with PyTorch 2.5; newer versions no longer have this helper.
    triton_heuristics.grid = lambda x, y=None: (
        lambda meta: (-(x // -meta.get("XBLOCK", 1)), 1 if y is None else -(y // -meta["YBLOCK"]), 1)
    )
    launches, run = [], triton.runtime.jit.JITFunction.run
    triton.runtime.jit.JITFunction.run = lambda self, *a, **k: (launches.append(1), run(self, *a, **k))[1]
    jobs, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])

    def load(code: str, name: str) -> dict:
        module = types.ModuleType(name)
        # Triton reads the source file of a kernel, so the code has to be in one.
        path = Path(f"/tmp/{name}.py")
        path.write_text(code)
        module.__file__ = str(path)
        sys.modules[name] = module
        exec(compile(code, str(path), "exec"), module.__dict__)
        return module.__dict__

    def cuda(x):
        return x.cuda() if isinstance(x, torch.Tensor) else x

    def flat(x) -> list:
        return [t for y in x for t in flat(y)] if isinstance(x, (tuple, list)) else [x]

    def seconds(model, inputs) -> float:
        times = []
        for _ in range(12):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            model(*inputs)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - begin)
        return sorted(times[2:])[5]

    def check(k: int, job: dict) -> dict:
        problem = static_problem(job["candidate"], job["entry_new"])
        if problem:
            return {"ok": False, "why": problem, "speedup": None}
        torch.manual_seed(0)
        reference = load(job["reference"], f"reference_{k}")
        given = reference["get_init_inputs"]()
        # KernelBook gives [positional, keywords]; KernelBench gives positional only.
        book = len(given) == 2 and isinstance(given[0], list) and isinstance(given[1], dict)
        args, kwargs = given if book else (given, {})
        torch.manual_seed(0)
        original = reference[job["entry"]](*args, **kwargs).cuda()
        module = load(job["candidate"], f"candidate_{k}")
        torch.manual_seed(0)
        new = module[job["entry_new"]](*args, **kwargs).cuda()
        new.load_state_dict(original.state_dict())
        with torch.no_grad():
            for seed in range(3):
                torch.manual_seed(seed)
                inputs = [cuda(x) for x in reference["get_inputs"]()]
                copies = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
                want = flat(original(*inputs))
                launches.clear()
                got = flat(new(*copies))
                if not launches:
                    return {"ok": False, "why": "its kernel is never launched", "speedup": None}
                if len(want) != len(got):
                    return {"ok": False, "why": "number of outputs", "speedup": None}
                for a, b in zip(want, got):
                    if a.shape != b.shape:
                        return {"ok": False, "why": "output shape", "speedup": None}
                    if not torch.allclose(a.float(), b.float(), rtol=1e-4, atol=1e-4, equal_nan=True):
                        return {"ok": False, "why": "wrong values", "speedup": None}
            return {"ok": True, "why": "", "speedup": seconds(original, inputs) / seconds(new, inputs)}

    for k in range(out.read_text().count("\n"), len(jobs)):
        fatal = False
        try:
            result = check(k, jobs[k])
        except BaseException as e:  # generated code may raise anything, SystemExit included
            result = {"ok": False, "why": f"{type(e).__name__}: {str(e)[:150]}", "speedup": None}
            fatal = "CUDA error" in str(e) or "device-side assert" in str(e)
        with out.open("a") as f:
            f.write(json.dumps(result) + "\n")
        # The GPU context is unusable after a CUDA error, and leftovers of earlier jobs must not fail later ones.
        if fatal or memory_mb() > MEMORY_MB * 0.7:
            os._exit(RESTART)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
