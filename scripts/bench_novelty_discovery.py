"""Find a second solution after the standard one is banned: PPNL maps that have several shortest routes.

Round 1 finds the standard route; its int64 goes into M_anti. Round 2 has to reach the goal another way. Uses the
adapters and the proposer saved by bench_ppnl.py, so nothing is trained here.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from bench_ppnl import SPLITS, TAIL, load, parse, words  # noqa: E402
from common import decode, encode, load_lm, out_path, save, timed  # noqa: E402

from bitwalk import (  # noqa: E402
    BitWalkSoftTokenBridge,
    LatentBitWalkGRUProposer,
    RoPEBitWalkCodec,
    SubtractiveMatrixGrader,
)
from bitwalk.grid import MOVES, SIZE, STEP, Puzzles, distances  # noqa: E402
from bitwalk.ppnl import SLOTS, pad, reachable, score_plan, search, to_puzzles  # noqa: E402

BAN = 1000  # more points than any route can earn


def shortest_routes(p: Puzzles) -> torch.Tensor:
    """Number of shortest routes per puzzle."""
    field = distances(p.blocked, p.goal)
    count = torch.zeros_like(field).scatter(1, p.goal[:, None], 1)
    for d in range(1, SLOTS):
        ways = (count[:, STEP] * (field[:, STEP] == d - 1)).sum(-1)
        count = torch.where(field == d, ways, count)
    return count.gather(1, p.start[:, None]).squeeze(1)


def cells(p: Puzzles, i: int, moves: list[int]) -> set[int]:
    """Squares a route visits after the start."""
    at, seen = p.start[i].item(), set()
    for m in moves:
        at += MOVES[m][0] + SIZE * MOVES[m][1]
        seen.add(at)
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--n_eval", type=int, default=128)
    parser.add_argument("--alpha", type=float, default=10, help="points, i.e. moves, that full similarity costs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/novelty_discovery", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    torch.manual_seed(args.seed)
    rows = [r for r in load(SPLITS["6x6, new maps"]) if reachable(r)]
    random.Random(args.seed).shuffle(rows)
    count = shortest_routes(to_puzzles(rows)).tolist()
    rows = [r for r, n in zip(rows, count) if n > 1][: args.n_eval]
    p = to_puzzles(rows)
    world = Puzzles(p.blocked.cuda(), p.start.cuda(), p.checkpoint.cuda(), p.goal.cuda())

    saved = ROOT / "checkpoints/ppnl"
    tok, model = load_lm(args.model_id, ["cot", "latent"], args.allow_download)
    for arm in ("cot", "latent"):
        set_peft_model_state_dict(model, load_file(saved / arm / "adapter_model.safetensors"), arm)
    model.eval()
    codec = RoPEBitWalkCodec(d=256, steps=SLOTS).to("cuda")
    bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")
    policy = LatentBitWalkGRUProposer(SLOTS, 512, 256).to("cuda").eval()
    state = torch.load(saved / "bitwalk.pt")
    bridge.load_state_dict(state["bridge"])
    policy.load_state_dict(state["policy"])
    tail = encode(tok, [TAIL])[0]

    def pack(plans: list[list[int] | None]) -> torch.Tensor:
        return codec.pack_int64(torch.tensor([pad(m or []) for m in plans], device="cuda"))

    def write(plans: list[list[int] | None]) -> list[list[int]]:
        """The LLM writes out a plan it only sees as one soft token."""
        model.set_adapter("latent")
        ids = [i + tail for i in encode(tok, [r["nl_description"] for r in rows])]
        return [parse(t) for t in decode(tok, model, ids, 24, bridge(codec.encode(pack(plans))), len(tail))[0]]

    standard = search(world, policy, codec)
    assert all(standard), "round 1 must solve every puzzle, or there is nothing to ban"
    round1 = {
        "Search alone": sum(score_plan(r, m)["optimal"] for r, m in zip(rows, standard)) / len(rows),
        "BitWalk, written by the LLM": sum(score_plan(r, m)["optimal"] for r, m in zip(rows, write(standard))) / len(rows),
    }
    banned = pack(standard)
    # M_anti holds the banned route. Its first half is protected: a new route may start the same way.
    graders = [
        SubtractiveMatrixGrader(
            goal=codec.encode(b[None], length=len(m) // 2),
            anti=codec.encode(b[None]),
            prefixes=torch.cat([codec.encode(b[None], length=n) for n in range(1, len(m) // 2 + 1)]),
        )
        for b, m in zip(banned, standard)
    ]

    def repulsion(paths: torch.Tensor) -> torch.Tensor:
        v = codec.encode(paths)
        return args.alpha * torch.stack([g.penalty(x) for g, x in zip(graders, v)])

    def not_the_same(paths: torch.Tensor) -> torch.Tensor:
        return BAN * (paths == banned[:, None])

    ask = "\nThis route is not allowed:{}. Find a different approach. Reply with the moves only, after 'Plan:'."

    def base() -> list[list[int]]:
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": r["nl_description"] + ask.format(words(m))}],
                add_generation_prompt=True, tokenize=False,
            ) for r, m in zip(rows, standard)
        ]  # fmt: skip
        with model.disable_adapter():
            return [parse(t) for t in decode(tok, model, encode(tok, chats), 128)[0]]

    def cot() -> list[list[int]]:
        model.set_adapter("cot")
        return [parse(t) for t in decode(tok, model, encode(tok, [r["nl_description"] for r in rows]), 260, temperature=1.0)[0]]

    arms = {
        "Base LLM, asked for a different approach": base,
        "LLM trained with text reasoning, sampled again": cot,
        "BitWalk without M_anti": lambda: search(world, policy, codec),
        "BitWalk + SubtractiveMatrixGrader": lambda: search(world, policy, codec, penalty=repulsion),
        "Control: BitWalk + plain 'not the same route' check": lambda: search(world, policy, codec, penalty=not_the_same),
    }

    def score(plans: list[list[int] | None]) -> dict:
        valid = [score_plan(r, m)["success"] for r, m in zip(rows, plans)]
        novel = [ok and m != s for ok, m, s in zip(valid, plans, standard)]
        pairs = [(i, plans[i], standard[i]) for i, ok in enumerate(novel) if ok]
        shared = [len(cells(p, i, a) & cells(p, i, b) - {p.goal[i].item()}) / max(1, len(cells(p, i, b)) - 1) for i, a, b in pairs]
        return {
            "valid": sum(valid) / len(rows),
            "novel": sum(novel) / len(rows),
            "shared": sum(shared) / len(shared) if shared else None,
            "extra": sum(len(a) - len(b) for _, a, b in pairs) / len(pairs) if pairs else None,
        }

    results = {}
    for name, run in arms.items():
        plans, ms = timed(run)
        row = {"plan": score(plans)}
        row["final"] = row["plan"]
        if "BitWalk" in name:
            answers, more = timed(write, plans)
            row["final"], ms = score(answers), ms + more
        row["ms"] = ms / len(rows)
        results[name] = row
        print(f"  {name}: {row}", flush=True)

    show = lambda v, f: "" if v is None else format(v, f)  # noqa: E731
    lines = [
        "| Round 2 arm | Novel Pass@1 | Reaches the goal | Novel before the LLM writes it | Squares shared with the banned route "
        "| Extra moves | ms per task |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        before = f"{r['plan']['novel']:.1%}" if "BitWalk" in name else ""
        f = r["final"]
        lines.append(
            f"| {name} | {f['novel']:.1%} | {f['valid']:.1%} | {before} | {show(f['shared'], '.0%')} "
            f"| {show(f['extra'], '.1f')} | {r['ms']:.1f} |"
        )
    lines += [
        "",
        "Round 1, shortest route found: " + ", ".join(f"{k} {v:.1%}" for k, v in round1.items()) + ".",
        "Novel means it reaches the goal by a different list of moves than the banned route. Shared squares and extra moves "
        "count novel answers only. This is a new route on a small map, not a new idea.",
        f"{len(rows)} unseen 6x6 maps with at least two shortest routes; adapters from the PPNL benchmark; alpha {args.alpha:g} "
        f"moves; {args.model_id}; seed {args.seed}; times at batch {len(rows)}.",
    ]
    print("\n" + "\n".join(lines))
    text = "# A second solution after the first is banned\n\n" + "\n".join(lines) + "\n"
    save(dest, {"args": vars(args), "round1": round1, "results": results}, text)


if __name__ == "__main__":
    main()
