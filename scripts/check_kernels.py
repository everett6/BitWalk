"""Runs generated Triton kernels and compares them with the PyTorch original. Started by ``run_checked`` in sandboxes.

Generated code never shares a process or a folder with the right outputs. Three sandboxes follow each other:
"original" runs the PyTorch module and saves weights, inputs and right outputs; "candidate" sees weights and inputs only and
saves its outputs; "compare" decides. What a kernel says about itself (launched, seconds) is still its own word.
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
RULES = ROOT / "data/kernelbench/src/kernelbench/kernel_static_checker.py"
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
    """One result {"ok", "why", "speedup"} per job {"reference", "candidate", "entry", "entry_new"}, in order; two halves at a time."""
    with ThreadPoolExecutor(2) as pool:
        halves = list(pool.map(_judge, (jobs[::2], jobs[1::2])))
    return [halves[i % 2][i // 2] for i in range(len(jobs))]


def _judge(jobs: list[dict]) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        given, want, got = (Path(tmp, name) for name in ("given", "want", "got"))
        for folder in (given, want, got):
            folder.mkdir()
        first = _run_box("original", jobs, given, want)
        kernels = [{k: j[k] for k in ("candidate", "entry_new")} | {"skip": bool(f["why"])} for j, f in zip(jobs, first)]
        second = _run_box("candidate", kernels, given, got)
        last = _run_box("compare", [{"skip": bool(f["why"] or s["why"])} for f, s in zip(first, second)], want, got)
    results = []
    for f, s, c in zip(first, second, last):
        why = f["why"] or s["why"] or c["why"]
        results.append({"ok": not why, "why": why, "speedup": None if why else f["seconds"] / s["seconds"]})
    return results


def _run_box(role: str, jobs: list[dict], *folders: Path, limit: int = 20) -> list[dict]:
    """One line {"why", "seconds"} per job. A crash or a hang only costs the kernel that caused it."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs_file, out_file = Path(tmp, "jobs.json"), Path(tmp, "out.jsonl")
        jobs_file.write_text(json.dumps(jobs))
        out_file.touch()
        devices = [a for d in Path("/dev").glob("nvidia*") for a in ("--dev-bind", str(d), str(d))]
        # No network, no home folder, and of this project only Python and, for the static rules, KernelBench.
        box = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr"]
        box += ["--ro-bind", "/etc", "/etc", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"]
        box += ["--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin", "--proc", "/proc", "--dev", "/dev", *devices, "--ro-bind", "/sys", "/sys"]
        box += ["--size", str(1 << 30), "--tmpfs", "/tmp"]
        seen = [sys.prefix, sys.base_prefix, str(Path(__file__).resolve())] + ([str(RULES)] if role == "original" else [])
        for path in dict.fromkeys(seen):
            box += ["--ro-bind", path, path]
        box += ["--bind", tmp, "/work"]
        for folder in folders:
            writable = role == "original" or (role == "candidate" and folder.name == "got")
            box += ["--bind" if writable else "--ro-bind", str(folder), f"/work/{folder.name}"]
        box += ["--chdir", "/tmp", "--clearenv", "--setenv", "HOME", "/tmp"]
        box += ["--setenv", "PATH", "/usr/bin:/bin", "--setenv", "OMP_NUM_THREADS", "2"]
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            box += ["--setenv", "CUDA_VISIBLE_DEVICES", os.environ["CUDA_VISIBLE_DEVICES"]]
        command = [*box, sys.executable, "-W", "ignore", str(Path(__file__).resolve()), role]
        done = 0
        while done < len(jobs):
            child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            last, seen_lines, kept = time.time(), done, out_file.read_text()
            while child.poll() is None:
                time.sleep(0.05)
                now = out_file.read_text().count("\n")
                if now > seen_lines:
                    last, seen_lines = time.time(), now
                # The first job also pays for starting Python, PyTorch and CUDA.
                if time.time() - last > limit + (40 if seen_lines == done else 0):
                    child.kill()
            error = child.communicate()[1]
            if not out_file.read_text().startswith(kept):  # generated code can write here too
                out_file.write_text(kept)
            before, done = done, out_file.read_text().count("\n")
            # It can also exit with RESTART, so that only counts after progress; otherwise the same job would start forever.
            if done < len(jobs) and (child.returncode != RESTART or done == before):
                why = "crash or time limit: " + error.strip()[-150:]
                with out_file.open("a") as f:
                    f.write(json.dumps({"why": why, "seconds": None}) + "\n")
                done += 1
        return [_line(x) for x in out_file.read_text().splitlines()[: len(jobs)]]


def _line(text: str) -> dict:
    """Generated code can write here too, so anything but the expected form counts as a failure."""
    try:
        line = json.loads(text)
        why, seconds = line["why"], line["seconds"]
        if type(why) is str and (seconds is None or type(seconds) is float and seconds > 0) and (why or seconds or line.get("skip")):
            return {"why": why, "seconds": seconds}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        pass
    return {"why": "wrote a broken result", "seconds": None}


def static_problem(code: str, entry_new: str) -> str | None:
    """KernelBench's own bypass checks, plus: no PyTorch operation may do the work."""
    # Loaded by path: the folder's profile.py would otherwise hide Python's own module of that name.
    spec = importlib.util.spec_from_file_location("kernel_static_checker", RULES)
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

    role, work = sys.argv[1], Path("/work")
    device = "cuda" if torch.cuda.is_available() and role != "compare" else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.35)
    threading.Thread(target=stop_when_full, daemon=True).start()
    # KernelBook was made with PyTorch 2.5; newer versions no longer have this helper.
    triton_heuristics.grid = lambda x, y=None: (
        lambda meta: (-(x // -meta.get("XBLOCK", 1)), 1 if y is None else -(y // -meta["YBLOCK"]), 1)
    )
    launches, run = [], triton.runtime.jit.JITFunction.run
    triton.runtime.jit.JITFunction.run = lambda self, *a, **k: (launches.append(1), run(self, *a, **k))[1]
    jobs, out = json.loads((work / "jobs.json").read_text()), work / "out.jsonl"

    def load(code: str, name: str) -> dict:
        module = types.ModuleType(name)
        # Triton reads the source file of a kernel, so the code has to be in one.
        path = Path(f"/tmp/{name}.py")
        path.write_text(code)
        module.__file__ = str(path)
        sys.modules[name] = module
        exec(compile(code, str(path), "exec"), module.__dict__)
        return module.__dict__

    def there(x):
        return x.to(device, copy=True) if isinstance(x, torch.Tensor) else x

    def flat(x) -> list:
        return [t for y in x for t in flat(y)] if isinstance(x, (tuple, list)) else [x.detach().cpu()]

    def wait() -> None:
        if device == "cuda":
            torch.cuda.synchronize()

    def seconds(model, inputs) -> float:
        times = []
        for _ in range(12):
            wait()
            begin = time.perf_counter()
            model(*inputs)
            wait()
            times.append(time.perf_counter() - begin)
        return sorted(times[2:])[5]

    def original(k: int, job: dict) -> tuple[str, float | None]:
        problem = static_problem(job["candidate"], job["entry_new"])
        if problem:
            return problem, None
        torch.manual_seed(0)
        reference = load(job["reference"], f"reference_{k}")
        init = reference["get_init_inputs"]()
        # KernelBook gives [positional, keywords]; KernelBench gives positional only.
        book = len(init) == 2 and isinstance(init[0], list) and isinstance(init[1], dict)
        args, kwargs = init if book else (init, {})
        torch.manual_seed(0)
        model = reference[job["entry"]](*args, **kwargs).to(device)
        inputs = []
        for seed in range(3):
            torch.manual_seed(seed)
            inputs.append(reference["get_inputs"]())
        state = {n: x.cpu() if isinstance(x, torch.Tensor) else x for n, x in model.state_dict().items()}
        torch.save({"args": args, "kwargs": kwargs, "state": state, "inputs": inputs}, work / f"given/{k}.pt")
        torch.save([flat(model(*map(there, x))) for x in inputs], work / f"want/{k}.pt")
        return "", seconds(model, [*map(there, inputs[-1])])

    def candidate(k: int, job: dict) -> tuple[str, float | None]:
        given = torch.load(work / f"given/{k}.pt", weights_only=False)  # written by "original"
        module = load(job["candidate"], f"candidate_{k}")
        torch.manual_seed(0)
        model = module[job["entry_new"]](*given["args"], **given["kwargs"]).to(device)
        model.load_state_dict(given["state"])
        got = []
        for x in given["inputs"]:
            launches.clear()
            got.append(flat(model(*map(there, x))))
            if not launches and device == "cuda":  # Triton cannot launch anything without a GPU
                return "its kernel is never launched", None
        torch.save(got, work / f"got/{k}.pt")
        return "", seconds(model, [*map(there, given["inputs"][-1])])

    def compare(k: int, job: dict) -> tuple[str, float | None]:
        want = torch.load(work / f"want/{k}.pt")
        got = torch.load(work / f"got/{k}.pt", weights_only=True)  # from generated code: tensors only
        if len(want) != len(got) or any(len(a) != len(b) for a, b in zip(want, got)):
            return "number of outputs", None
        for a, b in ((a, b) for x, y in zip(want, got) for a, b in zip(x, y)):
            if a.shape != b.shape:
                return "output shape", None
            if not torch.allclose(a.float(), b.float(), rtol=1e-4, atol=1e-4, equal_nan=True):
                return "wrong values", None
        return "", 1.0

    check = {"original": original, "candidate": candidate, "compare": compare}[role]
    for k in range(out.read_text().count("\n"), len(jobs)):
        fatal, skip = False, jobs[k].get("skip", False)
        try:
            with torch.no_grad():
                why, took = ("", None) if skip else check(k, jobs[k])
        except BaseException as e:  # generated code may raise anything, SystemExit included
            why, took = f"{type(e).__name__}: {str(e)[:150]}", None
            fatal = "CUDA error" in str(e) or "device-side assert" in str(e)
        with out.open("a") as f:
            f.write(json.dumps({"why": why, "seconds": took, "skip": skip}) + "\n")
        # The GPU context is unusable after a CUDA error, and leftovers of earlier jobs must not fail later ones.
        if fatal or memory_mb() > MEMORY_MB * 0.7:
            os._exit(RESTART)
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
