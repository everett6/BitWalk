"""Time per token of the Python engine and the C++ engine on the same prompts, and whether they write the same replies.

    .venv/bin/python scripts/bench_engine.py [--tasks 4]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bitwalk.server import load  # noqa: E402
from scripts.bench_harness_coding import worked  # noqa: E402


def prompts(tasks: int) -> list[tuple[list[dict], list[str]]]:
    """Every turn of some worked examples: from a short first prompt to one with several compressed chunks."""
    out = []
    for i in range(tasks):
        messages, commands = worked(f"speed {i}")
        turns = [n for n, m in enumerate(messages) if m["role"] == "assistant"]
        out += [(messages[:n], commands[:t]) for t, n in enumerate(turns)]
    return out


def run(harness, work, most: int) -> tuple[list[str], list[float], list[int]]:
    replies, seconds, lengths = [], [], []
    for messages, commands in work:
        harness.memo = None
        torch.cuda.synchronize()
        begin = time.perf_counter()
        text, length, _ = harness.generate(messages, commands, most)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - begin)
        replies.append(text)
        lengths.append(length)
    return replies, seconds, lengths


def per_token(harness, work, repeats: int) -> tuple[float, float]:
    """Median milliseconds per further token, and until the first token.

    Another end token, which never comes, makes both engines write equally many tokens.
    """
    more, first = [], []
    end, harness.tokenizer.eos_token = harness.tokenizer.eos_token, "<|fim_pad|>"
    for _ in range(repeats):
        for item in work:
            one, many = run(harness, [item], 1)[1][0], run(harness, [item], 65)[1][0]
            first.append(one * 1e3)
            more.append((many - one) / 64 * 1e3)
    harness.tokenizer.eos_token = end
    return statistics.median(more), statistics.median(first)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/harness_coding/harness.pt")
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    work, rows, replies = prompts(args.tasks), {}, {}
    for name, native in (("python", False), ("c++", True)):
        harness = load(args.checkpoint, native=native)
        run(harness, work[:2], 16)  # warm up
        some = work[:: max(1, len(work) // 6)]
        more, first = per_token(harness, some, args.repeats)
        replies[name], seconds, lengths = run(harness, work, 256)
        rows[name] = {"ms_per_token": round(more, 2), "ms_to_first_token": round(first, 1), "all_replies_s": round(sum(seconds), 2)}
        print(name, rows[name], f"prompts of {min(lengths)} to {max(lengths)} tokens", flush=True)
        del harness
        torch.cuda.empty_cache()
    same = sum(a == b for a, b in zip(replies["python"], replies["c++"]))
    print(f"same reply: {same} of {len(work)}")
    for a, b in zip(replies["python"], replies["c++"]):
        if a != b:
            print("--- python\n" + a[:300] + "\n--- c++\n" + b[:300])
    print(json.dumps(rows | {"same": same, "prompts": len(work)}))


if __name__ == "__main__":
    main()
