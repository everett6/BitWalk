"""PPNL single-goal path planning (Aghzal et al., arXiv 2310.03249): scoring rules and answer-free search."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from .codec import RoPEBitWalkCodec
from .grid import CELLS, MOVES, SIZE, STEP, Puzzles, distances
from .rl import LatentBitWalkGRUProposer

SLOTS = 20  # the longest benchmark route has 16 moves; one slot is needed for the end marker
WORDS = ("up", "down", "left", "right")
UNREACHABLE = "Goal not reachable"


def reachable(row: dict) -> bool:
    """The harder test files leave the plan text blank for unreachable goals; only this field always says so."""
    return row["solution_coordinates"] != UNREACHABLE


def to_puzzles(rows: list[dict], shift: tuple[int, int] = (0, 0)) -> Puzzles:
    """Worlds of up to 8x8 placed on the 8x8 canvas; everything outside the world is blocked."""
    blocked, start, goal = torch.ones(len(rows), CELLS + 1, dtype=torch.bool), [], []
    for i, row in enumerate(rows):
        for r, line in enumerate(row["world"], shift[0]):
            for c, value in enumerate(line, shift[1]):
                blocked[i, r * SIZE + c] = value == 1
                if value == 2:
                    start.append(r * SIZE + c)
                elif value == 3:
                    goal.append(r * SIZE + c)
    goal = torch.tensor(goal)
    return Puzzles(blocked, torch.tensor(start), goal, goal)


def pad(moves: list[int], slots: int = SLOTS) -> list[int]:
    """Fixed-width plan: the moves, one DOWN as end marker, then UPs."""
    return moves + [1] + [0] * (slots - 1 - len(moves))


def unpad(symbols: list[int]) -> list[int]:
    return symbols[: max(i for i, s in enumerate(symbols) if s)]


def random_shortest(p: Puzzles) -> Tensor:
    """(B, SLOTS) padded shortest routes with random tie-breaks. Goals must be reachable."""
    step, field = STEP.to(p.start.device), distances(p.blocked, p.goal)
    pos, ended, out = p.start, torch.zeros_like(p.start, dtype=torch.bool), []
    for _ in range(SLOTS):
        good = field.gather(1, step[pos]) == field.gather(1, pos[:, None]) - 1
        move = (good * (torch.rand(good.shape, device=pos.device) + 1e-3)).argmax(-1)
        done = pos == p.goal
        out.append(torch.where(done, (~ended).long(), move))
        pos, ended = torch.where(done, pos, step[pos, move]), done
    return torch.stack(out, 1)


def rate(p: Puzzles, symbols: Tensor) -> tuple[Tensor, Tensor]:
    """Walks (B, N, SLOTS) by the rules only: moves used to reach the goal (999 = never) and a search score.

    The score is minus the closest straight-line distance reached legally; solved walks rank first, shortest first.
    """
    step, goal = STEP.to(symbols.device), p.goal[:, None]
    pos = p.start[:, None].expand(symbols.shape[:2])
    ok, length = torch.ones_like(pos, dtype=torch.bool), torch.full_like(pos, 999)
    closest = torch.full_like(pos, 99)
    for t in range(SLOTS - 1):
        pos = step[pos, symbols[..., t]]
        ok = ok & ~p.blocked.gather(1, pos)
        gap = (pos % SIZE - goal % SIZE).abs() + (pos // SIZE - goal // SIZE).abs()
        closest = torch.where(ok, closest.minimum(gap), closest)
        length = torch.where(ok & (pos == goal) & (length == 999), t + 1, length)
    return length, torch.where(length < 999, 1000 - length, -closest)


def trimmed(symbols: Tensor, length: Tensor) -> Tensor:
    """Blanks everything after the goal is reached, as ``pad`` does, so equal routes give equal int64s."""
    t = torch.arange(symbols.shape[-1], device=symbols.device)
    return torch.where(t < length[..., None], symbols, (t == length[..., None]).long())


@torch.no_grad()
def search(
    p: Puzzles,
    policy: LatentBitWalkGRUProposer,
    codec: RoPEBitWalkCodec,
    budget: int = 2048,
    generations: int = 4,
    penalty: Callable[[Tensor], Tensor] | None = None,
) -> list[list[int] | None]:
    """Best route among ``budget`` packed walks per puzzle, or None if none reaches the goal.

    ``penalty`` maps the packed routes (B, N) to points taken off their score; one point is worth one move.
    """
    def judge(p: Puzzles, symbols: Tensor) -> tuple[Tensor, Tensor]:
        length, score = rate(p, symbols)
        return length, score if penalty is None else score - penalty(codec.pack_int64(trimmed(symbols, length)))

    b, per = len(p), budget // (generations + 1)
    elite = min(32, per)
    paths = codec.pack_int64(policy(b * per, p.features().repeat_interleave(per, 0))[0]).view(b, per)
    length, score = judge(p, codec.unpack_int64(paths))
    for _ in range(generations):
        parents = paths.gather(1, (score + 1e-3 * torch.rand(score.shape, device=paths.device)).topk(elite, 1).indices)
        pick = torch.randint(elite, (2, b, per), device=paths.device)
        children = codec.bitwise_crossover(parents.gather(1, pick[0]), parents.gather(1, pick[1]))
        children = codec.bitwise_mutate(children, 0.05)
        new_length, new_score = judge(p, codec.unpack_int64(children))
        paths, length = torch.cat([paths, children], 1), torch.cat([length, new_length], 1)
        score = torch.cat([score, new_score], 1)
    best = score.argmax(1, keepdim=True)
    walks = codec.unpack_int64(paths.gather(1, best).squeeze(1)).tolist()
    return [w[:n] if n < 999 else None for w, n in zip(walks, length.gather(1, best).squeeze(1).tolist())]


def score_plan(row: dict, moves: list[int] | None) -> dict[str, bool]:
    """The benchmark's own metrics (evaluate/executor-point-sg.py) for a reachable goal."""
    world, truth = row["world"], row["agent_as_a_point"].split()
    r, c = next((r, c) for r, line in enumerate(world) for c, v in enumerate(line) if v == 2)
    feasible = moves is not None
    for m in moves or []:
        r, c = r + MOVES[m][1], c + MOVES[m][0]
        if not (0 <= r < len(world) and 0 <= c < len(world[0])) or world[r][c] == 1:
            feasible = False
            break
    success = feasible and world[r][c] == 3
    return {
        "success": success,
        "optimal": success and len(moves) <= len(truth),
        "exact": success and [WORDS[m] for m in moves] == truth,
        "feasible": feasible,
    }
