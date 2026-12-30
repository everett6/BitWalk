"""GPU kernels: does a BitWalk plan help an LLM turn PyTorch modules into working Triton kernels?

Trains on KernelBook. Tests on KernelBook modules from repositories kept out of training, without those that
are nearly the same as a training module because projects copy from each other, and on KernelBench level 1.
A kernel counts when it runs and gives the values of the PyTorch module on three random inputs without calling
PyTorch for the work. Generated code runs in a sandbox (see check_kernels.py).
Data: data/kernelbook/train.parquet (GPUMODE/KernelBook) and data/kernelbench (ScalingIntelligence/KernelBench).
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from check_kernels import run_checked  # noqa: E402
from common import encode, load_lm, out_path, overlaps, save, words  # noqa: E402
from textplans import TextPlans, versus  # noqa: E402

from bitwalk.steps import split_lines  # noqa: E402

HEAD = "<|im_start|>system\nYou write GPU kernels in Triton.<|im_end|>\n<|im_start|>user\n"
ASK = (
    "Write a PyTorch module named {0}New that gives the same results as {0} but does its work in its own Triton "
    "kernel. Answer with one complete Python file.\n\n```python\n{1}\n```"
)


def code_of(text: str) -> str:
    """The first code block, or the whole answer; a block cut off by the length limit still counts as code."""
    found = re.search(r"```(?:python)?\n(.*?)(?:```|$)", text, re.S)
    return found.group(1) if found else text


def load(tok, n_book: int, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    import pyarrow.parquet as pq

    columns = ["entry_point", "python_code", "triton_code", "repo_name"]
    rows = pq.read_table(ROOT / "data/kernelbook/train.parquet", columns=columns).to_pylist()
    rows = list({r["python_code"]: r for r in rows if len(r["triton_code"]) < 4000}.values())
    # Some programs call PyTorch's own matrix or convolution code instead of a kernel.
    rows = [r for r in rows if not re.search(r"extern_kernels|torch\.(mm|bmm|addmm|conv)", r["triton_code"])]
    sizes = zip(encode(tok, [r["python_code"] for r in rows]), encode(tok, [r["triton_code"] for r in rows]))
    rows = [r for r, (p, a) in zip(rows, sizes) if len(p) < 450 and len(a) < 900]
    repos = sorted({r["repo_name"] for r in rows})
    random.Random(seed).shuffle(repos)
    held = set(repos[: len(repos) // 8])
    train, book = [r for r in rows if r["repo_name"] not in held], [r for r in rows if r["repo_name"] in held]
    known = {j for _, _, j in overlaps((words(r["python_code"]) for r in train), [words(r["python_code"]) for r in book], 0.8)}
    book = [r for j, r in enumerate(book) if j not in known]
    book = [
        {"reference": r["python_code"], "answer": r["triton_code"], "entry": r["entry_point"]} for r in book[: n_book * 3 // 2]
    ]
    # Only modules whose published kernel passes on this machine can be solved, and it proves the checker works.
    fine = run_checked([{**b, "candidate": b["answer"], "entry_new": b["entry"] + "New"} for b in book])
    print(f"  published kernels that pass here: {sum(r['ok'] for r in fine)} of {len(fine)}", flush=True)
    book = [b for b, r in zip(book, fine) if r["ok"]][:n_book]
    files = sorted((ROOT / "data/kernelbench/KernelBench/level1").glob("*.py"), key=lambda f: int(f.name.split("_")[0]))
    return train, book, [{"reference": f.read_text(), "answer": "", "entry": "Model"} for f in files]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=700, help="steps of 16 modules for both trained arms")
    parser.add_argument("--policy_steps", type=int, default=400)
    parser.add_argument("--n_book", type=int, default=200)
    parser.add_argument("--n_bench", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/kernels", help="output path without extension")
    args = parser.parse_args()

    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, ["tuned", "latent"], args.allow_download)
    train, book, bench = load(tok, args.n_book, args.seed)
    test, cut = book + bench[: args.n_bench], len(book)
    pairs = [(ASK.format(r["entry_point"], r["python_code"]), r["triton_code"]) for r in train]
    # KernelBench has no reference kernels; its PyTorch source stands in so that every test row has some plan.
    asks = [(ASK.format(r["entry"], r["reference"]), r["answer"] or r["reference"]) for r in test]
    trial = TextPlans(tok, model, HEAD, pairs, asks, split_lines, args.seed)
    trial.fit(args.steps, args.policy_steps, ROOT / "checkpoints" / dest.name, {"tuned": 2, "latent": 1})

    # The untouched model has never seen the task, so it also gets KernelBench's own worked example.
    shown = ROOT / "data/kernelbench/src/kernelbench/prompts"
    before, after = ((shown / f).read_text() for f in ("model_ex_add.py", "model_new_ex_add_triton.py"))
    example = f"{ASK.format('Model', before)}\n\nExample answer:\n```python\n{after}\n```\n\nNow do this one. "
    results, right = {}, {}

    def run(name: str, arm: str | None, plans: torch.Tensor | None = None, prompts: list | None = None) -> None:
        texts, tokens, ms = trial.write(arm, plans, max_new=1000, size=32, prompts=prompts)
        torch.cuda.empty_cache()
        jobs = [{**t, "candidate": code_of(x), "entry_new": t["entry"] + "New"} for t, x in zip(test, texts)]
        checked = run_checked(jobs)
        right[name] = [r["ok"] for r in checked]
        why = Counter(re.split(r"[:(]", r["why"])[0] for r in checked if not r["ok"])
        results[name] = {
            "book": sum(right[name][:cut]) / cut,
            "bench": sum(right[name][cut:]) / max(1, len(test) - cut),
            "bench_faster": sum(r["ok"] and r["speedup"] > 1 for r in checked[cut:]) / max(1, len(test) - cut),
            "tokens": tokens,
            "ms": ms,
            "failures": why.most_common(6),
        }
        print(f"  {name}: {results[name]}", flush=True)
        save(dest, {"args": vars(args), "results": results, "right": right, "train_log": trial.logs})

    run("Normal model, one worked example", None, prompts=[(example + p, a) for p, a in asks])
    run("Normal model, fine-tuned", "tuned")
    run("BitWalk, guessed plan", "latent", trial.guess())
    run("BitWalk, another module's plan", "latent", trial.guess().roll(1, 0))
    run("BitWalk, plan taken from the answer key", "latent", trial.true_plans[:, None])

    def compare(a: str, b: str) -> str:
        return versus(a, right[a][:cut], b, right[b][:cut])

    lines = [
        f"| Working kernels | {cut} unseen KernelBook modules | {len(test) - cut} KernelBench level 1 tasks "
        "| KernelBench, also faster than PyTorch | Tokens | ms per task |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, c in results.items():
        bench_cells = "| | " if "answer key" in name else f"| {c['bench']:.1%} | {c['bench_faster']:.1%} "
        lines.append(f"| {name} | {c['book']:.1%} {bench_cells}| {c['tokens']:.0f} | {c['ms']:.0f} |")
    lines += [
        "",
        "On the KernelBook modules:",
        "",
        compare("BitWalk, guessed plan", "Normal model, one worked example"),
        compare("BitWalk, guessed plan", "Normal model, fine-tuned"),
        compare("BitWalk, guessed plan", "BitWalk, another module's plan"),
        "",
        f"Model {args.model_id}; {args.steps} steps x 16 on {len(train)} KernelBook modules; seed {args.seed}. "
        "All test modules have a published kernel that passes the same check here. The plan from the answer key uses "
        "that kernel, so it is a ceiling and not a score. Speed is a quick timing, not KernelBench's own protocol.",
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "results": results, "right": right, "train_log": trial.logs}
    save(dest, record, "# GPU kernels\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
