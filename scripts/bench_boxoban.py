"""Boxoban (Sokoban) test set: BitWalk against the same LLM answering directly, reasoning in text or reading the plan.

Needs the proposer trained by bench_boxoban_search.py, which also says where the data comes from.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from bench_boxoban_search import DIGIT, T, read_levels, read_solutions, solves  # noqa: E402
from common import answer_loss, collate, decode, encode, fit, keep_weights, load_lm, out_path, save, timed  # noqa: E402

from bitwalk import (  # noqa: E402
    BitWalkSoftTokenBridge,
    LatentBitWalkGRUProposer,
    RoPEBitWalkCodec,
    forced_latent_alignment_step,
)
from bitwalk.boxoban import DELTA, SIZE, parse, search  # noqa: E402
from bitwalk.ppnl import WORDS, pad  # noqa: E402

TAIL = "\nPlan:"
MOVE = DIGIT.tolist()
RULES = (
    "Sokoban. Push every box $ onto a goal . by moving the player @ up, down, left or right. "
    "Boxes cannot be pulled, and only one box can be pushed at a time. # is a wall and _ is floor.\n"
)


def prompt(text: str) -> str:
    # Spaces keep every cell a token of its own.
    rows = [" ".join(text[i : i + SIZE].replace(" ", "_")) for i in range(0, SIZE * SIZE, SIZE)]
    return RULES + "\n".join(rows)


def words(moves: list[int]) -> str:
    return "".join(" " + WORDS[m] for m in moves)


def cot_target(text: str, moves: list[int]) -> str:
    """The player's cell after every move, and which moves push a box."""
    boxes, pos, steps = {i for i, c in enumerate(text) if c in "$*"}, re.search(r"[@+]", text).start(), ""
    for m in moves:
        pos += DELTA[m]
        steps += f" {WORDS[m]} ({pos // SIZE},{pos % SIZE})"
        if pos in boxes:
            boxes = boxes - {pos} | {pos + DELTA[m]}
            steps += " push"
    return f"\nSteps:{steps}{TAIL}{words(moves)}"


def read_plan(text: str) -> list[int]:
    return [WORDS.index(w) for w in re.findall(r"\b(?:up|down|left|right)\b", text.rsplit("Plan:", 1)[-1])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=6000, help="training steps when the LLM must solve levels itself")
    parser.add_argument("--read_steps", type=int, default=3000, help="training steps when it is given a plan")
    parser.add_argument("--files", type=int, default=900, help="training files of 1,000 levels")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch", type=int, default=64)
    parser.add_argument("--budget", type=int, default=32768)
    parser.add_argument("--n_eval", type=int, default=1000)
    parser.add_argument("--n_best_of", type=int, default=200, help="levels for the best-of-64 control")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--eval_only", action="store_true", help="score the adapters saved by an earlier run")
    parser.add_argument("--out", default="results/boxoban", help="output path without extension")
    args = parser.parse_args()
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    arms = ("direct", "cot", "text", "latent")
    tok, model = load_lm(args.model_id, list(arms), args.allow_download)
    codec = RoPEBitWalkCodec(d=256, steps=T).to("cuda")
    bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")
    policy = LatentBitWalkGRUProposer(T, 1024, 400).to("cuda").eval()
    policy.load_state_dict(torch.load(ROOT / "checkpoints/boxoban_search/policy.pt"))
    tail = encode(tok, [TAIL])[0]
    dest = out_path(args.out)
    saved, logs = ROOT / "checkpoints" / dest.name, {}
    if not args.eval_only:
        keep_weights(saved / "bridge.pt")

    def pack(plans: list[list[int]]):
        # The end marker takes one of the 32 slots, so a plan can have at most 31 moves here.
        return codec.pack_int64(torch.tensor([pad(m, T) for m in plans], device="cuda"))

    def train_arm(arm: str) -> None:
        model.set_adapter(arm)
        order, parts = [], {"cot": 4, "latent": 2}.get(arm, 1)  # whole batches would not fit on the GPU

        def loss(_: int):
            batch = []
            while len(batch) < args.batch_size // parts:
                if not order:
                    order[:] = rng.sample(range(len(rows)), len(rows))
                f, i, digits = rows[order.pop()]
                moves = [MOVE[d] for d in digits if d >= 0]
                if len(moves) < T and solves(texts[f][i], moves):  # a few released solutions are broken
                    batch.append((texts[f][i], moves))
            if arm in ("text", "latent"):
                # Half the plans get wrong moves, so the LLM must copy what it is given instead of guessing.
                batch = [
                    (t, [rng.randrange(4) if k % 2 and rng.random() < 0.2 else m for m in p])
                    for k, (t, p) in enumerate(batch)
                ]
            prompts, plans = [prompt(t) for t, _ in batch], [p for _, p in batch]
            targets = [cot_target(t, p) for t, p in batch] if arm == "cot" else [words(p) for p in plans]
            if arm == "text":
                prompts = [f"{q}\nRoute:{t}" for q, t in zip(prompts, targets)]
            if arm in ("direct", "text"):
                prompts = [q + TAIL for q in prompts]
            ids = encode(tok, prompts)
            if arm == "latent":
                ids = [i + tail for i in ids]
            tensors = collate(ids, [t + [tok.eos_token_id] for t in encode(tok, targets)], tok.eos_token_id)
            if arm != "latent":
                return answer_loss(model, *tensors)
            position = max(map(len, ids)) - len(tail)
            return forced_latent_alignment_step(model, bridge, codec, pack(plans), *tensors, position)["loss"]

        groups = [{"params": [q for q in model.parameters() if q.requires_grad], "lr": 2e-4}]
        if arm == "latent":
            groups.append({"params": bridge.parameters(), "lr": 1e-3})
        logs[arm] = fit(arm, loss, groups, args.steps if arm in ("direct", "cot") else args.read_steps, parts)
        torch.cuda.empty_cache()

    if args.eval_only:
        for arm in arms:
            set_peft_model_state_dict(model, load_file(saved / arm / "adapter_model.safetensors"), arm)
        bridge.load_state_dict(torch.load(saved / "bridge.pt"))
        logs = json.loads((saved / "train_log.json").read_text())
    else:
        texts, rows = read_levels("train", args.files), list(read_solutions("train", args.files))
        for arm in arms:
            train_arm(arm)
            model.save_pretrained(saved)
        (saved / "train_log.json").write_text(json.dumps(logs))
        torch.save(bridge.state_dict(), saved / "bridge.pt")
        print(f"  peak training VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MB", flush=True)
    model.eval()

    test = read_levels("test", 1)[0][: args.n_eval]
    known = {i: [MOVE[d] for d in p if d >= 0] for _, i, p in read_solutions("test", 1) if i < len(test)}
    known = {i: p for i, p in known.items() if solves(test[i], p)}

    def answer(arm: str, some: list[str], plans=None, samples: int = 1, size: int = args.eval_batch):
        """Plans, mean output tokens and total ms, prompts included."""
        model.set_adapter(arm)
        out, counts, total = [], [], 0.0
        for i in range(0, len(some), size):

            def run():
                soft, given = None, plans[i : i + size] if plans else None
                asks = [prompt(t) for t in some[i : i + size]]
                if arm == "text":
                    asks = [f"{q}\nRoute:{words(p)}" for q, p in zip(asks, given)]
                if arm in ("direct", "text"):
                    asks = [q + TAIL for q in asks]
                ids = encode(tok, asks)
                if arm == "latent":
                    ids, soft = [x + tail for x in ids], bridge(codec.encode(pack(given)))
                return decode(tok, model, ids, 400 if arm == "cot" else 40, soft, len(tail), samples)

            (replies, n), ms = timed(run)
            out += [read_plan(r) for r in replies]
            counts, total = counts + n, total + ms
        return out, sum(counts) / len(some), total

    results: dict[str, dict] = {}

    def record(name: str, won: set[int], ms: float, tokens: float = 0, n: int = len(test), copied: float | None = None):
        fits = [i for i in known if i < n]
        cell = {"solved": len(won) / n, "solved_fitting": len(won.intersection(fits)) / len(fits), "n": n}
        results[name] = cell | {"copied": copied, "tokens": tokens, "ms": ms / n}
        print(f"  {name}: {results[name]}", flush=True)
        save(dest, {"args": vars(args), "results": results, "train_log": logs})

    for arm, name in (("direct", "Direct answer"), ("cot", "Text chain of thought")):
        out, tokens, ms = answer(arm, test)
        record(name, {i for i, p in enumerate(out) if solves(test[i], p, strict=False)}, ms, tokens)

    first = test[: args.n_best_of]
    tries, tokens, ms = answer("direct", first, samples=64, size=8)
    best = {i for i, t in enumerate(first) if any(solves(t, p, strict=False) for p in tries[i * 64 : i * 64 + 64])}
    record("Direct, best of 64 with checker", best, ms, tokens, len(first))

    def propose(part, n: int):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return policy(len(part) * n, part.features().repeat_interleave(n, 0))[0].view(len(part), n, T)

    levels, found, search_ms = parse(test).to("cuda"), [], 0.0
    size = max(1, 65536 // args.budget)
    for i in range(0, len(test), size):
        part, ms = timed(search, levels[slice(i, i + size)], propose, codec, args.budget)
        found, search_ms = found + part, search_ms + ms
    record("Search, no LLM", {i for i, p in enumerate(found) if p and solves(test[i], p)}, search_ms)

    def read(arm: str, name: str, given: dict[int, list[int]], extra_ms: float) -> None:
        """Levels without a plan count as unsolved; the LLM is not asked about them."""
        keys = [i for i, p in given.items() if len(p) < T]
        out, tokens, ms = answer(arm, [test[i] for i in keys], [given[i] for i in keys])
        won = {i for i, p in zip(keys, out) if solves(test[i], p, strict=False)}
        same = sum(p == given[i] for i, p in zip(keys, out)) / len(keys)
        record(name, won, ms + extra_ms, tokens, copied=same)

    plans = {i: p for i, p in enumerate(found) if p}
    read("text", "Search + plan as text", plans, search_ms)
    read("latent", "BitWalk: search + 1 soft token", plans, search_ms)
    read("latent", "BitWalk, released solution", known, 0)
    read("latent", "BitWalk, another level's plan", dict(zip(plans, [*list(plans.values())[1:], next(iter(plans.values()))])), 0)

    lines = [
        f"| Solved | All {len(test)} test levels | The {len(known)} with a checked solution of up to {T} moves "
        "| Plans copied exactly | Output tokens | ms per level |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, c in results.items():
        copied = "" if c["copied"] is None else f"{c['copied']:.1%}"
        lines.append(
            f"| {name} | {c['solved']:.1%} | {c['solved_fitting']:.1%} | {copied} | {c['tokens']:.1f} | {c['ms']:.0f} |"
        )
    lines += [
        "",
        f"Model {args.model_id}; batch {args.batch_size}; {args.steps} steps for direct and chain of thought, "
        f"{args.read_steps} for the two plan readers; seed {args.seed}. Search budget {args.budget:,} walks. "
        f"Best-of-64 uses the first {len(first)} levels. Blocked moves do nothing, as in the game.",
    ]
    print("\n" + "\n".join(lines))
    text = "# Boxoban (Sokoban) test set\n\n" + "\n".join(lines) + "\n"
    save(dest, {"args": vars(args), "results": results, "train_log": logs}, text)


if __name__ == "__main__":
    main()
