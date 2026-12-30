"""Boxoban test set, search only: how many levels can BitWalk's 32-move search solve before any LLM is involved?

Data (Apache-2.0): https://github.com/google-deepmind/boxoban-levels in data/boxoban and the released A* solutions
(AlignmentResearch/boxoban-astar-solutions) in data/boxoban-solutions. The proposer learns from training levels only.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import fit, keep_weights, out_path, save, timed  # noqa: E402

from bitwalk import LatentBitWalkGRUProposer, RoPEBitWalkCodec  # noqa: E402
from bitwalk.boxoban import DELTA, Levels, parse, play, search  # noqa: E402

DIGIT = torch.tensor([0, 3, 1, 2])  # released digits are up, right, down, left
T = 32


def read_levels(split: str, files: int) -> list[list[str]]:
    paths = sorted((ROOT / "data/boxoban/unfiltered" / split).glob("*.txt"))[:files]
    return [[b.split("\n", 1)[1].replace("\n", "")[:100] for b in p.read_text().split("; ")[1:]] for p in paths]


def read_solutions(split: str, files: int):
    with gzip.open(ROOT / f"data/boxoban-solutions/unfiltered_{split}.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if int(r["File"]) >= files:
                break
            if 0 < int(r["Steps"]) <= T:
                yield int(r["File"]), int(r["Level"]), [int(c) for c in r["Actions"]] + [-1] * (T - int(r["Steps"]))


def solves(text: str, plan: list[int], strict: bool = True) -> bool:
    """Plain-Python referee, separate from the GPU rules that guided the search. A level ends once it is solved.

    ``strict`` fails a plan that runs into something; otherwise such a move does nothing, as in the game.
    """
    boxes, player = {i for i, c in enumerate(text) if c in "$*"}, next(i for i, c in enumerate(text) if c in "@+")
    goals = {i for i, c in enumerate(text) if c in ".*+"}
    for move in plan:
        ahead, beyond = player + DELTA[move], player + 2 * DELTA[move]
        if text[ahead] == "#" or (ahead in boxes and (text[beyond] == "#" or beyond in boxes)):
            if strict:
                return False
            continue
        if ahead in boxes:
            boxes = boxes - {ahead} | {beyond}
            if boxes == goals:
                return True
        player = ahead
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, default=900, help="training files of 1,000 levels")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--n_eval", type=int, default=1000)
    parser.add_argument("--budgets", type=int, nargs="+", default=[2048, 32768])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_only", action="store_true", help="score the proposer saved by an earlier run")
    parser.add_argument("--out", default="results/boxoban_search", help="output path without extension")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(0.5)  # 6 GB, so the desktop keeps its share

    test = read_levels("test", 1)[0]
    dest = out_path(args.out)
    saved = ROOT / "checkpoints" / dest.name
    if not args.eval_only:
        keep_weights(saved / "policy.pt")
    codec = RoPEBitWalkCodec(d=256, steps=T).to("cuda")
    policy = LatentBitWalkGRUProposer(T, 1024, 400).to("cuda")
    if args.eval_only:
        policy.load_state_dict(torch.load(saved / "policy.pt"))
        old = json.loads((saved / "train_log.json").read_text())
        log, n_train = old["train_log"], old["n_train"]
    else:
        texts = read_levels("train", args.files)
        seen = {t for file in texts for t in file}
        print(f"test levels that also occur in training: {sum(t in seen for t in test)}", flush=True)
        del seen
        rows = list(read_solutions("train", args.files))
        train = parse([texts[f][i] for f, i, _ in rows]).to("cuda")
        plans = torch.tensor([p for _, _, p in rows], dtype=torch.int8, device="cuda")
        del texts, rows
        digit = torch.cat([DIGIT, torch.tensor([-1])]).to("cuda")

        # A few released solutions walk into walls, so keep only those that replay without a blocked move.
        good = []
        for i in range(0, len(plans), 50_000):
            walks = digit[plans[i : i + 50_000].long()]
            length, moved, _ = play(train[slice(i, i + 50_000)], walks.clamp(min=0)[:, None])
            good.append(length.squeeze(1) == (walks >= 0).sum(1))
        good = torch.cat(good).nonzero().squeeze(1)
        print(f"training solutions within {T} moves: {len(plans)}, of which {len(good)} replay correctly", flush=True)

        def loss(_: int):
            pick = good[torch.randint(len(good), (2048,), device="cuda")]
            walks = digit[plans[pick].long()]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return -policy(len(pick), train[pick].features(), walks)[1].sum() / (walks >= 0).sum()

        log = fit("proposer", loss, [{"params": policy.parameters(), "lr": 1e-3}], args.steps)
        n_train = len(good)
        saved.mkdir(parents=True, exist_ok=True)
        (saved / "train_log.json").write_text(json.dumps({"train_log": log, "n_train": n_train}))
        torch.save(policy.state_dict(), saved / "policy.pt")
    policy.eval()

    test = test[: args.n_eval]
    fits = {
        i for _, i, p in read_solutions("test", 1) if i < len(test) and solves(test[i], [DIGIT[a].item() for a in p if a >= 0])
    }
    levels = parse(test).to("cuda")

    def learned(part: Levels, n: int):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return policy(len(part) * n, part.features().repeat_interleave(n, 0))[0].view(len(part), n, T)

    def uniform(part: Levels, n: int):
        return torch.randint(4, (len(part), n, T), device="cuda")

    results = {}
    for budget in args.budgets:
        size = max(1, 65536 // budget)
        for name, propose, generations in (
            ("Random moves + evolution", uniform, 4),
            ("Trained proposer, samples only", learned, 0),
            ("Trained proposer + evolution", learned, 4),
        ):
            found, total = [], 0.0
            for i in range(0, len(test), size):
                part, ms = timed(search, levels[slice(i, i + size)], propose, codec, budget, generations)
                found, total = found + part, total + ms
            assert all(solves(t, p) for t, p in zip(test, found) if p), "the referee rejects a plan"
            won = {i for i, p in enumerate(found) if p}
            cell = {
                "solved": len(won) / len(test),
                "solved_fitting": len(won & fits) / len(fits),
                "solved_outside_fitting": len(won - fits),
                "ms": total / len(test),
            }
            results[f"{name}, {budget:,} walks"] = cell
            print(f"  {name}, {budget}: {cell}", flush=True)
            save(dest, {"args": vars(args), "results": results, "n_train": n_train, "train_log": log})

    lines = [
        f"| Search only, no LLM | All {len(test)} test levels | The {len(fits)} with a checked solution of up to {T} moves | ms per level |",
        "|---|---:|---:|---:|",
    ]
    lines += [f"| {a} | {c['solved']:.1%} | {c['solved_fitting']:.1%} | {c['ms']:.0f} |" for a, c in results.items()]
    lines += ["", f"Proposer: {args.steps} steps x 2,048 on {n_train} training levels; seed {args.seed}."]
    print("\n" + "\n".join(lines))
    text = "# Boxoban (Sokoban) test set: search only\n\n" + "\n".join(lines) + "\n"
    save(dest, {"args": vars(args), "results": results, "n_train": n_train, "train_log": log}, text)


if __name__ == "__main__":
    main()
