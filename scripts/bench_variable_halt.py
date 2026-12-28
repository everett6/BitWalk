"""Walks that may stop: mandatory 32 moves against up to 32 moves with HALT, on routes of 4 to 28 moves.

A turtle on an 8x8 grid with obstacles goes start -> checkpoint -> goal. Its moves are 0 forward, 1 turn left and step,
2 turn right and step, which leaves symbol 3 free for HALT. A learned proposer and bitwise evolution search for a walk,
the walk becomes one soft token, and the LLM writes the moves down.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import collate, decode, encode, fit, load_lm, out_path, save  # noqa: E402

from bitwalk import BitWalkSoftTokenBridge, LatentBitWalkGRUProposer, RoPEBitWalkCodec, forced_latent_alignment_step  # noqa: E402
from bitwalk.codec import HALT, after_halt  # noqa: E402
from bitwalk.grid import CELLS, STEP  # noqa: E402

T, SHORTEST, LONGEST, N_OBSTACLES, FAR = 32, 4, 28, 22, 999
LETTERS = "FLR"
CLOCKWISE = torch.tensor([0, 3, 1, 2])  # grid moves up, right, down, left
BANDS = ((4, 12), (13, 20), (21, 28))


def _turn_table() -> Tensor:
    """(260, 3): next pose (cell * 4 + heading) for each move; cell 64 is off the grid."""
    pose = torch.arange((CELLS + 1) * 4)
    heading = (pose[:, None] + torch.tensor([0, 3, 1])) % 4
    return STEP[pose[:, None] // 4, CLOCKWISE[heading]] * 4 + heading


TURN = _turn_table()
CELL = torch.arange((CELLS + 1) * 4) // 4


class Puzzles:
    """Batch of puzzles with, for every pose, the moves left to the goal after (``d1``) and before (``d0``) the checkpoint."""

    def __init__(self, blocked: Tensor, start: Tensor, check: Tensor, goal: Tensor):
        self.blocked, self.start, self.check, self.goal = blocked, start, check, goal  # start is a pose
        turn, cell = TURN.to(start.device), CELL.to(start.device)
        self.bad = blocked[:, cell]
        self.d1 = torch.where((cell == goal[:, None]) & ~self.bad, 0, FAR)
        for _ in range(LONGEST):
            self.d1 = self.d1.minimum(self.d1[:, turn].amin(-1) + 1).masked_fill(self.bad, FAR)
        self.d0 = torch.where(cell == check[:, None], self.d1, FAR)
        for _ in range(LONGEST):
            step = self.d0.minimum(self.d0[:, turn].amin(-1) + 1).masked_fill(self.bad, FAR)
            self.d0 = torch.where(cell == check[:, None], self.d1, step)
        self.length = self.d0.gather(1, start[:, None]).squeeze(1)

    def __len__(self) -> int:
        return len(self.start)

    def __getitem__(self, rows) -> Puzzles:
        new = object.__new__(Puzzles)
        new.__dict__ = {k: v[rows] for k, v in self.__dict__.items()}
        return new

    def features(self) -> Tensor:
        hot = [F.one_hot(self.start // 4, CELLS), F.one_hot(self.start % 4, 4), F.one_hot(self.check, CELLS), F.one_hot(self.goal, CELLS)]
        return torch.cat([self.blocked[:, :CELLS], *hot], -1).float()

    def keys(self) -> list[tuple]:
        return [tuple(r) for r in torch.cat([self.blocked, self.start[:, None], self.check[:, None], self.goal[:, None]], 1).tolist()]


def generate(n: int, device: str, generator: torch.Generator) -> Puzzles:
    """Random puzzles, equally many of every shortest length from 4 to 28."""
    lengths = range(SHORTEST, LONGEST + 1)
    need = {k: n // len(lengths) + (i < n % len(lengths)) for i, k in enumerate(lengths)}
    parts = []
    while any(need.values()):
        order = torch.rand(8192, CELLS, device=device, generator=generator).argsort(-1)
        blocked = torch.zeros(8192, CELLS + 1, dtype=torch.bool, device=device).scatter_(1, order[:, :N_OBSTACLES], True)
        blocked[:, CELLS] = True
        start, check, goal = order[:, N_OBSTACLES : N_OBSTACLES + 3].unbind(1)
        p = Puzzles(blocked, start * 4 + order[:, 0] % 4, check, goal)
        for k, left in need.items():
            rows = (p.length == k).nonzero().squeeze(1)[:left]
            need[k] -= len(rows)
            parts.append(torch.cat([blocked[rows], p.start[rows, None], check[rows, None], goal[rows, None]], 1))
    rows = torch.cat(parts)
    rows = rows[torch.randperm(len(rows), device=device, generator=generator)]
    return Puzzles(rows[:, : CELLS + 1].bool(), *rows[:, CELLS + 1 :].unbind(1))


def shortest_walks(p: Puzzles, fixed: bool) -> Tensor:
    """(B, 32) a random shortest route, then HALT and -1, or with ``fixed`` random legal filler moves."""
    turn, cell = TURN.to(p.start.device), CELL.to(p.start.device)
    pose, seen, done, walk = p.start, p.start // 4 == p.check, torch.zeros_like(p.start, dtype=torch.bool), []
    for _ in range(T):
        done = done | (seen & (cell[pose] == p.goal))
        nxt = turn[pose]
        left = torch.where(seen[:, None], p.d1.gather(1, nxt), p.d0.gather(1, nxt))
        left = torch.where(done[:, None], p.bad.gather(1, nxt).long(), left)  # filler: any legal move
        move = (left + torch.rand(left.shape, device=left.device) * 0.9).argmin(-1)
        walk.append(torch.where(done & (not fixed), HALT, move))
        pose = turn[pose, move]
        seen = seen | (cell[pose] == p.check)
    walk = torch.stack(walk, 1)
    return walk if fixed else walk.masked_fill(after_halt(walk), -1)


def judge(p: Puzzles, symbols: Tensor) -> dict[str, Tensor]:
    """Rule check of walks (B, N, 32); symbol 3 ends a walk. Never looks at shortest routes.

    ``solved_at`` is the number of moves when the goal was first reached by legal moves after the checkpoint, or 999.
    ``ends`` means that all moves are legal and the walk stops on the goal. ``left`` is the straight-line distance to go,
    at the end of a walk that stopped and at the best moment of one that did not.
    """
    turn, cell = TURN.to(symbols.device), CELL.to(symbols.device)
    pose = p.start[:, None].expand(symbols.shape[:2])
    check, goal = p.check[:, None], p.goal[:, None]

    def far(a: Tensor, b: Tensor) -> Tensor:
        return (a % 8 - b % 8).abs() + (a // 8 - b // 8).abs()

    legal, running = torch.ones_like(pose, dtype=torch.bool), torch.ones_like(pose, dtype=torch.bool)
    seen, solved_at, moves = cell[pose] == check, torch.full_like(pose, FAR), torch.zeros_like(pose)
    best = left = far(cell[pose], check) + far(check, goal)
    for t in range(T):
        running = running & (symbols[..., t] != HALT)
        nxt = turn[pose, symbols[..., t].clamp(max=2)]
        legal = legal & ~(running & p.blocked.gather(1, cell[nxt]))
        go = running & legal
        pose = torch.where(go, nxt, pose)
        moves += running
        seen = seen | (cell[pose] == check)
        here = cell[pose]
        solved_at = torch.where(go & seen & (here == goal), solved_at.clamp(max=t + 1), solved_at)
        left = torch.where(seen, far(here, goal), far(here, check) + far(check, goal))
        best = best.minimum(left)
    ends = legal & seen & (cell[pose] == goal) & (moves > 0)
    return {"solved_at": solved_at, "ends": ends, "moves": moves, "left": torch.where(running, best, left)}


@torch.no_grad()
def search(p: Puzzles, policy, codec: RoPEBitWalkCodec, fixed: bool, penalty: float, budget: int, generations: int = 4, elite: int = 32) -> Tensor:
    """Best walk per puzzle after checking ``budget`` walks. Fitness: 1 if solved, below 0.5 if not, minus the penalty."""
    b, per = len(p), budget // (generations + 1)

    def clean(paths: Tensor) -> tuple[Tensor, Tensor]:
        s = codec.unpack_int64(paths)
        s = s % 3 if fixed else s.masked_fill(after_halt(s), HALT)
        out = judge(p, s)
        good = out["solved_at"] < FAR if fixed else out["ends"]
        fitness = torch.where(good, 1.0, 0.5 * (1 - out["left"] / 32)) - penalty * out["moves"]
        return codec.pack_int64(s), fitness

    paths, fitness = clean(codec.pack_int64(policy(b * per, p.features().repeat_interleave(per, 0))[0]).view(b, per))
    for _ in range(generations):
        parents = paths.gather(1, (fitness + 1e-4 * torch.rand_like(fitness)).topk(elite, 1).indices)
        pick = torch.randint(elite, (2, b, per), device=paths.device)
        children = codec.bitwise_mutate(codec.bitwise_crossover(parents.gather(1, pick[0]), parents.gather(1, pick[1])), 0.05)
        children, f = clean(children)
        paths, fitness = torch.cat([paths, children], 1), torch.cat([fitness, f], 1)
    best = (fitness + 1e-4 * torch.rand_like(fitness)).argmax(1, keepdim=True)
    return paths.gather(1, best).squeeze(1)


def summary(p: Puzzles, symbols: Tensor) -> dict:
    out = {k: v[:, 0] for k, v in judge(p, symbols[:, None]).items()}
    solved = out["solved_at"] < FAR

    def mean(x: Tensor, where: Tensor) -> float | None:
        return x[where].float().mean().item() if where.any() else None

    every = torch.ones_like(solved)
    return {
        "pass": mean(solved, every),
        "ends": mean(out["ends"], every),
        "moves": mean(out["moves"], every),
        "extra": mean((out["moves"] - p.length), solved),
        "trailing_error": mean(~out["ends"], solved),
        "bands": [mean(solved, (p.length >= a) & (p.length <= b)) for a, b in BANDS],
        "band_ends": [mean(out["ends"], (p.length >= a) & (p.length <= b)) for a, b in BANDS],
    }


def noise_table(codecs: dict[str, RoPEBitWalkCodec], sigma: float, n: int = 20_000) -> dict:
    """Share of walks whose real moves all survive Gaussian noise on the packed vector."""
    rows = {}
    for name, codec in codecs.items():
        rows[name] = []
        for moves in (4, 16, 28):
            s = torch.randint(3, (n, T), device="cuda")
            if name != "fixed":
                s[:, moves:] = HALT
            v = codec.encode(codec.pack_int64(s))
            got = codec.unpack_int64(codec.decode(v + sigma * torch.randn_like(v)))
            rows[name].append((got[:, :moves] == s[:, :moves]).all(-1).float().mean().item())
    return rows


def report(record: dict) -> str:
    a = record["args"]
    pct = lambda x: "-" if x is None else f"{x:.1%}"  # noqa: E731
    num = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
    head = " | ".join(f"{lo}-{hi} moves" for lo, hi in BANDS)
    lines = [
        "# Walks that may stop: HALT against a mandatory 32 moves",
        "",
        f"| Arm | Pass@1 (goal reached) | Stops on the goal | Avg moves used | Moves above shortest, if solved | Trailing error rate | {head} |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in record["results"].items():
        bands = " | ".join(pct(x) for x in r["bands"])
        lines.append(
            f"| {name} | {pct(r['pass'])} | {pct(r['ends'])} | {num(r['moves'])} | {num(r['extra'])} | {pct(r['trailing_error'])} | {bands} |"
        )
    lines += [
        "",
        f"{a['n_eval']} unseen puzzles, equally many of every shortest length from {SHORTEST} to {LONGEST} (mean {record['mean_shortest']:.1f}). "
        "Pass@1: the goal is reached by legal moves after the checkpoint, even if the walk goes on. Trailing error: of the "
        "walks that reached the goal, the share that then left it for good or hit an obstacle. The last three columns split "
        f"Pass@1 by shortest length. The search checks {a['budget']} walks per puzzle. {a['steps']} training steps x batch "
        f"{a['batch_size']} for each LLM adapter, {a['policy_steps']} for each proposer, seed {a['seed']}.",
        "",
        f"## All real moves read back after noise of {a['sigma']} per number",
        "",
        "| Codec | 4 moves | 16 moves | 28 moves |",
        "|---|---:|---:|---:|",
    ]
    names = {"fixed": "32 mandatory moves", "unmasked": "HALT repeated in all unused steps", "halt": "HALT, unused steps zero-masked"}
    lines += [f"| {names[k]} | " + " | ".join(f"{x:.1%}" for x in v) + " |" for k, v in record["noise"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--n_train", type=int, default=64_000)
    parser.add_argument("--n_eval", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--policy_steps", type=int, default=4000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--budget", type=int, default=2560, help="walks checked per puzzle")
    parser.add_argument("--penalty", type=float, default=0.01, help="fitness lost per move")
    parser.add_argument("--sigma", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/variable_halt")
    args = parser.parse_args()
    dest = out_path(args.out)

    torch.manual_seed(args.seed)
    gen = torch.Generator("cuda").manual_seed(args.seed)
    test, train = generate(args.n_eval, "cuda", gen), generate(args.n_train, "cuda", gen)
    seen = set(test.keys())
    train = train[torch.tensor([k not in seen for k in train.keys()], device="cuda")]
    codecs = {"fixed": RoPEBitWalkCodec(256, T), "unmasked": RoPEBitWalkCodec(256, T), "halt": RoPEBitWalkCodec(256, T, halt=True)}
    codecs = {k: c.to("cuda") for k, c in codecs.items()}
    noise = noise_table(codecs, args.sigma)
    tok, model = load_lm(args.model_id, list(codecs))
    features, logs = train.features(), {}

    def batch_of_walks(n: int, fixed: bool) -> tuple[Tensor, Tensor]:
        """Random training puzzles and one shortest walk for each."""
        rows = torch.randint(len(train), (n,), device="cuda")
        return rows, shortest_walks(train[rows], fixed)

    policies = {}
    for name, fixed in (("fixed", True), ("halt", False)):
        policy = policies[name] = LatentBitWalkGRUProposer(T, 512, features.shape[1]).to("cuda")

        def nll(_: int) -> Tensor:
            rows, walks = batch_of_walks(1024, fixed)
            return -policy(1024, features[rows], walks)[1].mean()

        logs["proposer " + name] = fit("proposer " + name, nll, [{"params": list(policy.parameters()), "lr": 1e-3}], args.policy_steps)

    head, tail = encode(tok, ["Plan:", "\nMoves:"])
    letters = [encode(tok, [f" {c}"])[0] for c in LETTERS]

    bridges, results = {}, {}
    for name, codec in codecs.items():
        model.set_adapter(name)
        model.train()
        bridge = bridges[name] = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")

        def loss(_: int) -> Tensor:
            n = args.batch_size
            walks = batch_of_walks(n, name == "fixed")[1]
            walks = torch.where(walks < 0, HALT, walks)
            # Half of the walks are random, so the LLM cannot guess the moves from habits of shortest routes.
            free = torch.randint(3, (n // 2, T), device="cuda")
            if name != "fixed":
                free = free.masked_fill(torch.arange(T, device="cuda") >= torch.randint(1, T + 1, (n // 2, 1), device="cuda"), HALT)
            walks[: n // 2] = free
            targets = [sum((letters[m] for m in w if m != HALT), []) + [tok.eos_token_id] for w in walks.tolist()]
            ids, labels, mask = collate([head + tail] * n, targets, tok.eos_token_id)
            return forced_latent_alignment_step(model, bridge, codec, codec.pack_int64(walks), ids, labels, mask, len(head))["loss"]

        lora = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
        groups = [{"params": lora, "lr": 2e-4}, {"params": list(bridge.parameters()), "lr": 1e-3}]
        logs["LLM " + name] = fit("LLM " + name, loss, groups, args.steps)
    model.eval()

    @torch.no_grad()
    def write(name: str, paths: Tensor) -> Tensor:
        """The walks as the LLM writes them, (B, 32) with HALT after the last move."""
        model.set_adapter(name)
        rows = []
        for part in paths.split(64):
            soft = bridges[name](codecs[name].encode(part))
            for text in decode(tok, model, [head + tail] * len(part), T + 4, soft, len(tail))[0]:
                moves = [LETTERS.index(c) for c in text.split() if c in LETTERS][:T]
                rows.append(moves + [HALT] * (T - len(moves)))
        return torch.tensor(rows, device="cuda")

    settings = {  # LLM and codec, proposer, penalty
        "Fixed 32 moves": ("fixed", "fixed", 0.0),
        "HALT + step penalty": ("halt", "halt", args.penalty),
        "Control: HALT, no step penalty": ("halt", "halt", 0.0),
        "Control: HALT + penalty, unused steps not masked": ("unmasked", "halt", args.penalty),
    }
    for arm, (name, proposer, penalty) in settings.items():
        torch.manual_seed(args.seed)
        found = [search(test[slice(i, i + 64)], policies[proposer], codecs[name], name == "fixed", penalty, args.budget) for i in range(0, len(test), 64)]
        found = torch.cat(found)
        results[arm] = summary(test, write(name, found))
        if name != "unmasked":
            results[arm + " (search only, no LLM)"] = summary(test, codecs[name].unpack_int64(found))
        print(f"  {arm}: {results[arm]}", flush=True)
    exact = shortest_walks(test, False)
    results["Control: plain shortest-path search, no learning"] = summary(test, torch.where(exact < 0, HALT, exact))
    record = {"args": vars(args), "results": results, "noise": noise, "mean_shortest": test.length.float().mean().item(), "train_log": logs}
    save(dest, record, report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    begin = time.time()
    main()
    print(f"Total {time.time() - begin:.0f}s")
