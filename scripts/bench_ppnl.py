"""PPNL (arXiv 2310.03249), a public path-planning benchmark: BitWalk against direct answers and text reasoning.

Every arm trains only on the benchmark's 6x6 training set and is scored with its own metrics on its full test
sets, two of which are harder than anything seen in training. The data has no stated licence, so it is not
copied here: clone https://github.com/MohamedAghzal/llms-as-path-planners into data/ppnl.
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
from common import answer_loss, collate, decode, encode, fit, keep_weights, load_lm, out_path, save, timed  # noqa: E402

from bitwalk import (  # noqa: E402
    BitWalkSoftTokenBridge,
    LatentBitWalkGRUProposer,
    RoPEBitWalkCodec,
    forced_latent_alignment_step,
)
from bitwalk.grid import MOVES, Puzzles  # noqa: E402
from bitwalk.ppnl import (  # noqa: E402
    SLOTS,
    UNREACHABLE,
    WORDS,
    pad,
    random_shortest,
    reachable,
    score_plan,
    search,
    to_puzzles,
    unpad,
)

DATA = ROOT / "data/ppnl/ppnl-spatial-temporal-reasoning/single_goal_original"
SPLITS = {
    "6x6, new maps": "iid/test_unseen.json",
    "5x5": "ood/test_unseen_5x5.json",
    "7x7": "ood/test_unseen_7x7.json",
    "6x6, 6-11 obstacles": "ood/test_unseen_moreobsts.json",
}
# Success rates of the paper's fine-tuned models on the same full sets (its Tables 3 and 4).
PAPER = {"Paper: BART-large": (0.941, 0.964, 0.586, 0.369), "Paper: T5-base": (0.979, 0.969, 0.548, 0.857)}
TAIL = "\nPlan:"


def load(name: str) -> list[dict]:
    rows = json.loads((DATA / name).read_text())
    # The released file also has 12-obstacle maps, which the paper's 6-11 setting leaves out.
    return [r for r in rows if sum(v == 1 for line in r["world"] for v in line) <= 11]


def moves_of(row: dict) -> list[int]:
    return [WORDS.index(w) for w in row["agent_as_a_point"].split()]


def words(moves: list[int]) -> str:
    return "".join(" " + WORDS[m] for m in moves)


def cot_target(row: dict) -> str:
    if not reachable(row):
        return f"\nSteps:{TAIL} {UNREACHABLE}"
    (r, c), steps = row["solution_coordinates"][0], ""
    for m in moves_of(row):
        r, c = r + MOVES[m][1], c + MOVES[m][0]
        steps += f" {WORDS[m]} ({r},{c})"
    return f"\nSteps:{steps}{TAIL}{words(moves_of(row))}"


def parse(text: str) -> list[int]:
    return [WORDS.index(w) for w in re.findall(r"\b(?:up|down|left|right)\b", text.rsplit("Plan:", 1)[-1])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=3000, help="training steps for every adapter")
    parser.add_argument("--policy_steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch", type=int, default=128)
    parser.add_argument("--n_eval", type=int, default=0, help="puzzles per test set; 0 = all")
    parser.add_argument("--n_best_of", type=int, default=200, help="puzzles per test set for the best-of-64 control")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--eval_only", action="store_true", help="score the adapters saved by an earlier run")
    parser.add_argument("--out", default="results/ppnl", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)
    saved = ROOT / "checkpoints" / dest.name
    if not args.eval_only:
        keep_weights(saved / "bitwalk.pt")
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    train = load("iid/train_set.json")
    solvable = [r for r in train if reachable(r)]
    tests = {name: load(f) for name, f in SPLITS.items()}
    for rows in tests.values():
        rng.shuffle(rows)
    if args.n_eval:
        tests = {name: rows[: args.n_eval] for name, rows in tests.items()}

    tok, model = load_lm(args.model_id, ["direct", "cot", "text", "latent"], args.allow_download)
    codec = RoPEBitWalkCodec(d=256, steps=SLOTS).to("cuda")
    bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")
    policy = LatentBitWalkGRUProposer(SLOTS, 512, 256).to("cuda")
    tail = encode(tok, [TAIL])[0]

    def cuda(p: Puzzles) -> Puzzles:
        return Puzzles(p.blocked.cuda(), p.start.cuda(), p.checkpoint.cuda(), p.goal.cuda())

    # Sliding the 6x6 worlds around the 8x8 canvas trains the proposer's inputs for every cell.
    shifted = [cuda(to_puzzles(solvable, (r, c))) for r in range(3) for c in range(3)]

    def policy_loss(_: int):
        p = rng.choice(shifted)[torch.randint(len(solvable), (1024,), device="cuda")]
        return -policy(len(p), p.features(), random_shortest(p))[1].mean()

    logs = {}

    def train_arm(arm: str) -> None:
        model.set_adapter(arm)
        # Plan readers see a random shortest route, so they must read the plan instead of guessing the usual one.
        rows = solvable if arm in ("text", "latent") else train
        home, order = shifted[0], []

        def loss(_: int):
            if len(order) < args.batch_size:
                order[:] = rng.sample(range(len(rows)), len(rows))
            pick = [order.pop() for _ in range(args.batch_size)]
            batch = [rows[i] for i in pick]
            prompts = [r["nl_description"] for r in batch]
            if arm in ("text", "latent"):
                padded = random_shortest(home[torch.tensor(pick, device="cuda")])
                targets = [words(unpad(s)) for s in padded.tolist()]
            if arm == "direct":
                prompts = [q + TAIL for q in prompts]
                targets = [words(moves_of(r)) if reachable(r) else f" {UNREACHABLE}" for r in batch]
            elif arm == "cot":
                targets = [cot_target(r) for r in batch]
            elif arm == "text":
                prompts = [f"{q}\nRoute:{t}{TAIL}" for q, t in zip(prompts, targets)]
            ids = encode(tok, prompts)
            if arm == "latent":
                ids = [i + tail for i in ids]
            answers = [t + [tok.eos_token_id] for t in encode(tok, targets)]
            tensors = collate(ids, answers, tok.eos_token_id)
            if arm != "latent":
                return answer_loss(model, *tensors)
            position = max(map(len, ids)) - len(tail)
            return forced_latent_alignment_step(model, bridge, codec, codec.pack_int64(padded), *tensors, position)[
                "loss"
            ]

        groups = [{"params": [q for q in model.parameters() if q.requires_grad], "lr": 2e-4}]
        if arm == "latent":
            groups.append({"params": bridge.parameters(), "lr": 1e-3})
        logs[arm] = fit(arm, loss, groups, args.steps)
        torch.cuda.empty_cache()

    arms = ("direct", "cot", "text", "latent")
    if args.eval_only:
        for arm in arms:
            set_peft_model_state_dict(model, load_file(saved / arm / "adapter_model.safetensors"), arm)
        state = torch.load(saved / "bitwalk.pt")
        bridge.load_state_dict(state["bridge"])
        policy.load_state_dict(state["policy"])
        logs = json.loads((saved / "train_log.json").read_text())
    else:
        logs["proposer"] = fit("proposer", policy_loss, [{"params": policy.parameters(), "lr": 1e-3}], args.policy_steps)
        for arm in arms:
            train_arm(arm)
        print(f"  peak training VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
        model.save_pretrained(saved)
        (saved / "train_log.json").write_text(json.dumps(logs))
        torch.save({"bridge": bridge.state_dict(), "policy": policy.state_dict()}, saved / "bitwalk.pt")
    model.eval()
    policy.eval()

    def answer(arm: str, rows: list[dict], plans=None, samples: int = 1, size: int = args.eval_batch):
        """Answers, mean output tokens and ms per puzzle, prompts included."""
        model.set_adapter(arm)
        out, counts, total = [], [], 0.0
        for i in range(0, len(rows), size):
            part = rows[i : i + size]
            some = plans[i : i + size] if plans else None

            def run():
                soft, texts = None, [r["nl_description"] for r in part]
                if arm == "text":
                    texts = [f"{q}\nRoute:{words(m)}{TAIL}" for q, m in zip(texts, some)]
                elif arm == "direct":
                    texts = [q + TAIL for q in texts]
                ids = encode(tok, texts)
                if arm == "latent":
                    ids = [i + tail for i in ids]
                    paths = codec.pack_int64(torch.tensor([pad(m) for m in some], device="cuda"))
                    soft = bridge(codec.encode(paths))
                return decode(tok, model, ids, 260 if arm == "cot" else 24, soft, len(tail), samples)

            (texts, n), ms = timed(run)
            out += [parse(t) for t in texts]
            counts += n
            total += ms
        return out, sum(counts) / len(rows), total / len(rows)

    results: dict[str, dict] = {}

    def record(arm: str, split: str, rows: list[dict], answers: list, tokens: float, ms: float) -> None:
        good = [score_plan(r, a) for r, a in zip(rows, answers) if reachable(r)]
        lost = [not a for r, a in zip(rows, answers) if not reachable(r)]
        cell = {k: sum(g[k] for g in good) / len(good) for k in good[0]}
        cell |= {"unreachable_acc": sum(lost) / len(lost) if lost else None, "n": len(good), "tokens": tokens, "ms": ms}
        results.setdefault(arm, {})[split] = cell
        print(f"  {split} | {arm}: " + ", ".join(f"{k} {v:.3f}" for k, v in cell.items() if v is not None), flush=True)

    for split, rows in tests.items():
        found, search_ms = [], 0.0
        world = cuda(to_puzzles(rows))
        for i in range(0, len(rows), args.eval_batch):
            plans, ms = timed(search, world[slice(i, i + args.eval_batch)], policy, codec)
            found, search_ms = found + plans, search_ms + ms / len(rows)
        record("Direct answer", split, rows, *answer("direct", rows))
        record("Text chain of thought", split, rows, *answer("cot", rows))
        record("Search, no LLM", split, rows, found, 0, search_ms)
        # If the search finds nothing, the system answers "not reachable" whatever the LLM says.
        for arm, label in (("text", "Search + plan as text"), ("latent", "BitWalk: search + 1 soft token")):
            out, tokens, ms = answer(arm, rows, [f or [] for f in found])
            record(label, split, rows, [o if f else None for o, f in zip(out, found)], tokens, ms + search_ms)

        ok = [r for r in rows if reachable(r)]
        truth = [moves_of(r) for r in ok]
        record("BitWalk, benchmark's own plan", split, ok, *answer("latent", ok, truth))
        record("BitWalk, another puzzle's plan", split, ok, *answer("latent", ok, truth[1:] + truth[:1]))
        some = ok[: args.n_best_of]
        tries, tokens, ms = answer("direct", some, samples=64, size=8)
        groups = [tries[i * 64 : i * 64 + 64] for i in range(len(some))]
        best = [next((t for t in g if score_plan(r, t)["success"]), g[0]) for r, g in zip(some, groups)]
        record("Direct, best of 64 with checker", split, some, best, tokens, ms)
        save(dest, {"args": vars(args), "results": results, "train_log": logs})

    def table(metric: str) -> list[str]:
        lines = [f"| {metric.capitalize()} | " + " | ".join(SPLITS) + " |", "|---|" + "---:|" * len(SPLITS)]
        for a, r in results.items():
            cells = ("n/a" if c[metric] is None else f"{c[metric]:.1%}" for c in r.values())
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        if metric == "success":
            lines += [f"| {a} | " + " | ".join(f"{v:.1%}" for v in r) + " |" for a, r in PAPER.items()]
        return [*lines, ""]

    lines = table("success") + table("optimal") + table("unreachable_acc")
    lines += ["| Cost on 7x7 | Output tokens | ms per puzzle |", "|---|---:|---:|"]
    lines += [f"| {a} | {r['7x7']['tokens']:.1f} | {r['7x7']['ms']:.1f} |" for a, r in results.items()]
    lines += [
        "",
        f"Model {args.model_id}; {args.steps} steps x batch {args.batch_size} per adapter on the 6x6 training set only; "
        f"seed {args.seed}; times at batch {args.eval_batch} "
        f"(best-of-64: batch 8, first {args.n_best_of} reachable puzzles).",
        "Reachable test puzzles: " + ", ".join(f"{s} {c['n']}" for s, c in results["Direct answer"].items()) + ".",
    ]
    print("\n" + "\n".join(lines))
    text = "# PPNL: a public path-planning benchmark\n\n" + "\n".join(lines) + "\n"
    save(dest, {"args": vars(args), "results": results, "train_log": logs}, text)


if __name__ == "__main__":
    main()
