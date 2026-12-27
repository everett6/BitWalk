"""Long-horizon planning: Tower of Hanoi with up to 14 disks (16,383 moves), planned 15 moves at a time.

A plan names two pegs per move (2 bits each), so one int64 holds 15 moves and an end mark. Every arm works in a loop: plan
a chunk, write it, let the rules play the legal part, plan again from the new state. The rules only know which moves are
legal and when the goal is reached. They give no sign of progress, so candidates are chosen by majority vote.
Training uses random states of 3 to 10 disks; 11 to 14 disks are never seen.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import answer_loss, collate, decode, encode, fit, load_lm, out_path, save  # noqa: E402

from bitwalk import HybridTokenLatentRunner, LatentBitWalkGRUProposer, RoPEBitWalkCodec  # noqa: E402

DISKS, CHUNK, ABSENT = 16, 15, 3  # two spare slots: a planner that always saw empty ones fails on a full row
SIZES = (5, 8, 9, 10, 11, 12, 13, 14)
GOAL = "Tower of Hanoi, goal: all disks on C."
TAIL = "\nNext moves:"


# A state is a row of pegs (0-2), biggest disk first, with ABSENT in front when there are fewer than DISKS disks.
def random_states(n: int, disks: Tensor) -> Tensor:
    pegs = torch.randint(3, (n, DISKS), device=disks.device)
    return pegs.masked_fill(torch.arange(DISKS, device=disks.device) < DISKS - disks[:, None], ABSENT)


def best_move(state: Tensor) -> tuple[Tensor, Tensor]:
    """First move (from, to) of the shortest solution, (ABSENT, ABSENT) if solved, and the solution's length."""
    target = torch.full_like(state[:, 0], 2)
    move, length = torch.full_like(state[:, :2], ABSENT), torch.zeros_like(target)
    for i in range(DISKS):
        peg = state[:, i]
        wrong = (peg != ABSENT) & (peg != target)
        move = torch.where(wrong[:, None], torch.stack([peg, target], 1), move)
        length += wrong * 2 ** (DISKS - 1 - i)
        target = torch.where(wrong, 3 - peg - target, target)  # smaller disks must first wait on the third peg
    return move, length


def play(state: Tensor, chunk: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Plays (n, 2 * CHUNK) pegs up to the first illegal move: new state, moves made, and whether nothing was illegal."""
    order = torch.arange(1, DISKS + 1, device=state.device)
    state, on = state.clone(), torch.ones(len(state), dtype=torch.bool, device=state.device)
    count, clean = torch.zeros_like(state[:, 0]), on.clone()
    for a, b in zip(chunk[:, ::2].T, chunk[:, 1::2].T):
        solved = ((state == 2) | (state == ABSENT)).all(1)
        top_a, top_b = (((state == p[:, None]) * order).amax(1) for p in (a, b))  # 0 is an empty peg
        on &= (a != ABSENT) & ~solved
        legal = (b != ABSENT) & (top_a > top_b)
        clean &= legal | ~on
        on &= legal
        rows = on.nonzero().squeeze(1)
        state[rows, top_a[rows] - 1] = b[rows]
        count += on
    return state, count, clean


def best_chunk(state: Tensor) -> Tensor:
    moves = []
    for _ in range(CHUNK):
        moves.append(best_move(state)[0])
        state = play(state, moves[-1])[0]
    return torch.cat(moves, 1)


class Planner(nn.Module):
    """Reads the disks from the biggest to the smallest and proposes chunks."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.pegs, self.read = nn.Embedding(4, hidden), nn.GRU(hidden, hidden, batch_first=True)
        self.propose = LatentBitWalkGRUProposer(2 * CHUNK, hidden, hidden)

    def forward(self, state: Tensor, forced: Tensor | None = None, samples: int = 1) -> tuple[Tensor, Tensor, Tensor]:
        context = self.read(self.pegs(state))[0][:, -1].repeat_interleave(samples, 0)
        return self.propose(len(context), context, forced)


def words(chunk: list[int]) -> str:
    return "".join(f" {'ABC'[a]}{'ABC'[b]}" for a, b in zip(chunk[::2], chunk[1::2]) if ABSENT not in (a, b))


def pegs(text: str) -> list[int]:
    """The written moves up to the first thing that is not one, filled up to a whole chunk."""
    out = []
    for word in text.split()[:CHUNK]:
        if len(word) != 2 or set(word) - set("ABC"):
            break
        out += ["ABC".index(x) for x in word]
    return out + [ABSENT] * (2 * CHUNK - len(out))


def vote(state: Tensor, chunks: Tensor, codec: RoPEBitWalkCodec) -> Tensor:
    """The most common fully legal chunk of each state, or its longest legal one. ``chunks`` is (n, samples, 2 * CHUNK)."""
    n, k, _ = chunks.shape
    _, count, clean = play(state.repeat_interleave(k, 0), chunks.flatten(0, 1))
    padded = nn.functional.pad(chunks, (0, 2), value=ABSENT)
    packed, count, clean = codec.pack_int64(padded).tolist(), count.view(n, k).tolist(), clean.view(n, k).tolist()
    picks = []
    for keys, made, ok in zip(packed, count, clean):
        legal = Counter(key for key, good, c in zip(keys, ok, made) if good and c)
        picks.append(keys.index(legal.most_common(1)[0][0]) if legal else made.index(max(made)))
    return chunks[torch.arange(n, device=chunks.device), torch.tensor(picks, device=chunks.device)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--n_starts", type=int, default=16, help="starts per size: the classic one and random ones")
    parser.add_argument("--plan_steps", type=int, default=4000, help="training steps x 1024 of the small planner")
    parser.add_argument("--steps", type=int, default=4000, help="training steps x 64 of the soft-token and self-planning LLM")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/long_horizon", help="output path without extension")
    args = parser.parse_args()
    begin, dest = time.time(), out_path(args.out)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok, model = load_lm(args.model_id, ["self", "text", "soft"], args.allow_download)
    eos, codec = tok.eos_token_id, RoPEBitWalkCodec(256, 32).to("cuda")
    runner = HybridTokenLatentRunner(model, tok, size=32, sketch=False)
    planner = Planner().to("cuda")

    def fresh(n: int) -> Tensor:
        return random_states(n, torch.randint(3, 11, (n,), device="cuda"))

    def state_prompts(state: Tensor) -> list[list[int]]:
        names = ["".join(f" {'ABC'[p]}" for p in row if p != ABSENT) for row in state.tolist()]
        return encode(tok, [f"{GOAL} Pegs, biggest disk first:{x}{TAIL}" for x in names])

    def text_prompts(plans: list[list[int]]) -> list[list[int]]:
        return encode(tok, [f"{GOAL}\nPlan:{words(p)}{TAIL}" for p in plans])

    def trimmed(plans: list[list[int]]) -> list[list[int]]:
        return [[s for pair in zip(p[::2], p[1::2]) if ABSENT not in pair for s in pair] for p in plans]

    def answers(plans: list[list[int]]) -> list[list[int]]:
        return [a + [eos] for a in encode(tok, [words(p) for p in plans])]

    def random_plans(n: int) -> list[list[int]]:
        """Any moves of any length: a reader has to copy its plan, not guess likely Hanoi moves."""
        pairs = [(a, b) for a in range(3) for b in range(3) if a != b]
        return [sum((list(rng.choice(pairs)) for _ in range(rng.randint(1, CHUNK))), []) for _ in range(n)]

    def planner_loss(_: int) -> Tensor:
        state = fresh(1024)
        return -planner(state, best_chunk(state))[1].mean()

    def self_loss(_: int) -> Tensor:
        state = fresh(64)
        return answer_loss(model, *collate(state_prompts(state), answers(best_chunk(state).tolist()), eos))

    def text_loss(_: int) -> Tensor:
        plans = random_plans(64)
        return answer_loss(model, *collate(text_prompts(plans), answers(plans), eos))

    bare = encode(tok, [GOAL + TAIL])[0]

    def soft_loss(_: int) -> Tensor:
        plans = random_plans(64)
        return runner.loss([bare] * 64, plans, [[]] * 64, answers(plans))

    logs = {"planner": fit("planner", planner_loss, [{"params": list(planner.parameters()), "lr": 2e-3}], args.plan_steps)}
    planner.eval()
    for name, loss, steps in (("self", self_loss, args.steps), ("text", text_loss, args.steps // 8), ("soft", soft_loss, args.steps)):
        model.set_adapter(name)
        model.train()
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4}]
        if name == "soft":
            groups.append({"params": [p for p in runner.parameters() if p.requires_grad], "lr": 1e-3})
        logs[name] = fit(name, loss, groups, steps)
    model.eval()

    test_seed = torch.Generator("cuda").manual_seed(args.seed + 1)
    disks = torch.tensor(SIZES, device="cuda").repeat_interleave(args.n_starts)
    starts = torch.randint(3, (len(disks), DISKS), device="cuda", generator=test_seed)
    starts[:: args.n_starts] = 0  # the classic start: every disk on peg A
    starts = starts.masked_fill(torch.arange(DISKS, device="cuda") < DISKS - disks[:, None], ABSENT)
    shortest = best_move(starts)[1]

    @torch.no_grad()
    def propose(state: Tensor) -> Tensor:
        return vote(state, planner(state, samples=64)[0].view(len(state), 64, -1), codec)

    def write(arm: str, state: Tensor, stuck: Tensor, copied: list[bool]) -> Tensor:
        """The next chunk of moves as each arm hands it to the rules."""
        if arm.startswith("self"):
            model.set_adapter("self")
            k = 8 if arm == "self vote" else 1
            texts, _ = decode(tok, model, state_prompts(state), 40, samples=k)
            return vote(state, torch.tensor([pegs(t) for t in texts], device="cuda").view(len(state), k, -1), codec)
        plans = propose(state).tolist()
        # Greedy reading repeats its own mistake, so a stuck run gets a shorter plan next time.
        plans = trimmed([p[: 2 * rng.randint(1, CHUNK // 2)] if s else p for p, s in zip(plans, stuck.tolist())])
        if arm == "planner":
            texts = [words(p) for p in plans]
        else:
            model.set_adapter(arm)
            if arm == "text":
                texts, _ = decode(tok, model, text_prompts(plans), 40)
            else:
                texts = tok.batch_decode(runner.generate([bare] * len(plans), plans, [[]] * len(plans), 40))
        copied += [t.split() == words(p).split() for t, p in zip(texts, plans)]
        return torch.tensor([pegs(t) for t in texts], device="cuda")

    def run(arm: str) -> dict:
        state, made = starts.clone(), torch.zeros_like(shortest)
        stuck, copied, clock, calls, rounds = torch.zeros_like(shortest), [], time.time(), 0, 0
        alive = shortest > 0
        solved = ~alive
        while alive.any():
            rows = alive.nonzero().squeeze(1)
            chunk = write(arm, state[rows], stuck[rows], copied)
            calls, rounds = calls + len(rows), rounds + 1
            state[rows], count, clean = play(state[rows], chunk)
            made[rows] += count
            stuck[rows] = torch.where(count == 0, stuck[rows] + 1, 0)
            solved = best_move(state)[1] == 0
            alive &= ~solved & (made < 2 * shortest) & (stuck < 5) & (rounds < 2 * shortest / CHUNK + 5)
            if arm == "self once":
                alive[rows] &= clean
        solved &= made <= 2 * shortest
        by = lambda x: x.view(len(SIZES), -1)  # noqa: E731
        return {
            "solved": by(solved.float()).mean(1).tolist(), "classic": by(solved)[:, 0].tolist(),
            "moves": by(made).tolist(), "shortest": by(shortest).tolist(),
            "extra": (made[solved].sum() / shortest[solved].sum()).item() if solved.any() else None,
            "copied": sum(copied) / len(copied) if copied else None,
            "ms_per_chunk": (time.time() - clock) * 1000 / calls,
        }  # fmt: skip

    arms = {
        "LLM plans alone, one try, stops at an illegal move": "self once",
        "LLM plans alone, 8 tries, legal majority vote": "self vote",
        "BitWalk: planner + int64 soft token + LLM": "soft",
        "Control: same planner, plan as text + LLM": "text",
        "Control: same planner, no LLM": "planner",
    }
    results = {}
    for name, arm in arms.items():
        results[name] = run(arm)
        print(f"  {name}: { {k: v for k, v in results[name].items() if k not in ('moves', 'shortest')} }", flush=True)
        save(dest, {"args": vars(args), "sizes": SIZES, "results": results, "train_log": logs})
    lines = [
        "| Arm | " + " | ".join(f"{n} disks ({2**n - 1:,})" for n in SIZES) + " | Moves / shortest | Chunks copied exactly | ms per chunk |",
        "|---|" + "---:|" * (len(SIZES) + 3),
    ]
    for name, r in results.items():
        cells = [f"{s:.0%}{'' if c else ' †'}" for s, c in zip(r["solved"], r["classic"])]
        cells += ["" if r["extra"] is None else f"{r['extra']:.3f}", "" if r["copied"] is None else f"{r['copied']:.1%}"]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {r['ms_per_chunk']:.0f} |")
    lines += [
        "",
        f"Share solved of {args.n_starts} starts per size: the classic start (all disks on A, moves in brackets) and random ones, "
        "which need about two thirds as many moves. † the classic start was not solved. A run may use twice the moves and chunks of a shortest solution.",
        "11 to 14 disks never appear in training; some states of 3 to 10 disks do. The well-known recursive rule solves every size at once.",
        f"Planner {args.plan_steps} steps x 1024, self-planning LLM and soft-token reader {args.steps} x 64, text reader "
        f"{args.steps // 8} x 64; {args.model_id}; seed {args.seed}; {(time.time() - begin) / 60:.0f} minutes.",
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "sizes": SIZES, "results": results, "train_log": logs}
    save(dest, record, "# Long-horizon planning: Tower of Hanoi\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
