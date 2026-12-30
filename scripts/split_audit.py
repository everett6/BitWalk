"""Does any test problem also occur in training, word for word or nearly? For chain, sums, MuSiQue and GSM8K. CPU only.

The made-up tasks have no stored split, so this draws the problems of bench_thinking_core.py again, with its own seeds.
Real problems are compared by their groups of three words, chain and sums by their roads, because the order of the roads and
the number of steps mean nothing. Near: at least --near of all groups or roads of both problems together are shared. Every pair
is compared; no pair is missed. Adapted from split_audit.py of my graph-of-states project. Exit code 1 if anything overlaps.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator

import bench_thinking_core as bench
import bench_thinking_core_english as english
import thoughts
from common import out_path, save


def words(text: str) -> frozenset:
    """Its groups of three words, without case and punctuation."""
    found = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    return frozenset(zip(found, found[1:], found[2:])) or frozenset([tuple(found)])


def roads(facts: str) -> frozenset:
    return frozenset(x.strip() for x in re.split(r"[,;]", facts.split(":", 1)[1]) if x.strip())


def overlaps(train: Iterable[frozenset], test: list[frozenset], near: float) -> list[tuple[float, int, int]]:
    """(best similarity, its training problem, test problem) for every test problem that reaches ``near``; 1.0 is the same problem."""
    holders, best = defaultdict(list), {}
    for j, parts in enumerate(test):
        for part in parts:
            holders[part].append(j)
    for i, parts in enumerate(train):
        for j, n in Counter(j for part in parts for j in holders.get(part, ())).items():
            alike = n / (len(parts) + len(test[j]) - n)
            if alike >= near and alike > best.get(j, (0,))[0]:
                best[j] = alike, i, j
    return sorted(best.values(), reverse=True)


def drawn(task: str, steps: int, batch: int, seed: int) -> Iterator[str]:
    """The facts of every chain or sums problem that any arm trains on, drawn as in bench_thinking_core.py."""
    make, most = getattr(thoughts, task), max(bench.TRAIN[task])
    for piece in range(steps):  # the cores; the number of steps does not change the facts
        rng = random.Random(f"train {seed} {piece}")
        yield from (make(rng, most, bench.places(piece / steps)).facts for _ in range(batch))
    parts, size = thoughts.pieces(task, batch)
    for name, n, rounds in ((f"train {seed}", size, steps * parts), (f"value {seed}", batch, 1000)):  # the LoRA arms; the value head
        rng = random.Random(name)
        for _ in range(rounds):
            hops = rng.choice(bench.TRAIN[task])
            yield from (make(rng, hops).facts for _ in range(n))


def exam(task: str, samples: int, seed: int) -> list[str]:
    make = getattr(thoughts, task)
    rngs = ((random.Random(f"test {seed} {task} {hops}"), hops) for hops in bench.TEST[task])
    return [make(rng, hops).facts for rng, hops in rngs for _ in range(samples)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=["chain", "sums", "musique", "gsm8k"], choices=["chain", "sums", "musique", "gsm8k"])
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--eval_samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--near", type=float, default=0.8)
    parser.add_argument("--allow_download", action="store_true")
    parser.add_argument("--out", default="results/split_audit", help="output path without extension")
    args = parser.parse_args()

    if {"musique", "gsm8k"} & set(args.tasks):
        english.load(args.allow_download)
    lines = ["| Task | Training problems | Test problems | The same | Nearly the same |", "|---|---:|---:|---:|---:|"]
    record = {}
    for task in args.tasks:
        if task in bench.DATA:
            data = bench.DATA[task]
            train, test = data.train, [r for rows in data.test.values() for r in rows]
            # MuSiQue's paragraphs come from the same Wikipedia pages on both sides; the question is what must be new.
            text = lambda r: words(r.question if task == "musique" else r.facts + r.question)  # noqa: B023, E731
            train, test = [text(r) for r in train], [text(r) for r in test]
        else:
            train = [roads(x) for x in drawn(task, args.steps, args.batch, args.seed)]
            test = [roads(x) for x in exam(task, args.eval_samples, args.seed)]
        found = overlaps(train, test, args.near)
        same = sum(alike == 1 for alike, *_ in found)
        record[task] = {"train": len(train), "test": len(test), "same": same, "near": len(found) - same, "pairs": found}  # places only, no texts
        lines.append(f"| {task} | {len(train):,} | {len(test):,} | {same} | {len(found) - same} |")
        print(lines[-1], flush=True)
    lines += ["", f"Nearly the same: at least {args.near:.0%} of the word groups (chain, sums: roads) are shared. Seed {args.seed}."]
    save(out_path(args.out), {"args": vars(args), "results": record}, "\n".join(lines) + "\n")
    sys.exit(any(r["same"] or r["near"] for r in record.values()))


if __name__ == "__main__":
    main()
