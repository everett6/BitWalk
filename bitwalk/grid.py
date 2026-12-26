"""Obstacle-grid puzzles: start -> checkpoint -> goal in exactly 16 moves, with a GPU verifier and search."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .codec import RoPEBitWalkCodec
from .rl import LatentBitWalkGRUProposer
from .swarm import SubtractiveMatrixGrader

SIZE, HORIZON, N_OBSTACLES = 8, 16, 12
CELLS = SIZE * SIZE  # cell = y * SIZE + x; index CELLS means "off the grid" and is always blocked
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))  # UP, DOWN, LEFT, RIGHT as 0..3


def _step_table() -> Tensor:
    table = torch.full((CELLS + 1, 4), CELLS)
    for cell in range(CELLS):
        for m, (dx, dy) in enumerate(MOVES):
            x, y = cell % SIZE + dx, cell // SIZE + dy
            if 0 <= x < SIZE and 0 <= y < SIZE:
                table[cell, m] = y * SIZE + x
    return table


STEP = _step_table()


@dataclass
class Puzzles:
    """A batch of puzzles. ``blocked`` is (B, 65) bool; the rest are (B,) cell indices."""

    blocked: Tensor
    start: Tensor
    checkpoint: Tensor
    goal: Tensor

    def __len__(self) -> int:
        return len(self.start)

    def __getitem__(self, rows: Tensor | slice) -> Puzzles:
        return Puzzles(self.blocked[rows], self.start[rows], self.checkpoint[rows], self.goal[rows])

    def features(self) -> Tensor:
        """(B, 256) one-hot maps of obstacles, start, checkpoint and goal."""
        points = [F.one_hot(c, CELLS) for c in (self.start, self.checkpoint, self.goal)]
        return torch.cat([self.blocked[:, :CELLS], *points], -1).float()

    def keys(self) -> list[tuple]:
        """Hashable identities, used to keep the splits disjoint."""
        cells = torch.cat([self.blocked, self.start[:, None], self.checkpoint[:, None], self.goal[:, None]], 1)
        return [tuple(r) for r in cells.tolist()]


def distances(blocked: Tensor, source: Tensor) -> Tensor:
    """(B, 65) shortest-path lengths from ``source``; unreachable cells hold 999."""
    step = STEP.to(blocked.device)
    reached = F.one_hot(source, CELLS + 1).bool()
    dist = torch.where(reached, 0, 999)
    for d in range(1, CELLS):
        frontier = reached[:, step].any(-1) & ~blocked & ~reached
        if not frontier.any():
            break
        dist = torch.where(frontier, d, dist)
        reached = reached | frontier
    return dist


def generate(n: int, device: str, generator: torch.Generator) -> Puzzles:
    """Random solvable puzzles whose shortest start-checkpoint-goal route is exactly HORIZON moves."""
    parts, have = [], 0
    while have < n:
        batch = 8192
        order = torch.rand(batch, CELLS, device=device, generator=generator).argsort(-1)
        blocked = torch.zeros(batch, CELLS + 1, dtype=torch.bool, device=device)
        blocked.scatter_(1, order[:, :N_OBSTACLES], True)
        blocked[:, CELLS] = True
        checkpoint, start = order[:, N_OBSTACLES], order[:, N_OBSTACLES + 1]
        dist = distances(blocked, checkpoint)
        need = HORIZON - dist.gather(1, start[:, None])
        options = (dist == need) & (dist > 0)
        options.scatter_(1, start[:, None], False)
        ok = options.any(-1)
        goal = torch.multinomial(options[ok].float(), 1, generator=generator).squeeze(1)
        parts.append(Puzzles(blocked[ok], start[ok], checkpoint[ok], goal))
        have += int(ok.sum())
    return Puzzles(*(torch.cat([getattr(p, f) for p in parts])[:n] for f in ("blocked", "start", "checkpoint", "goal")))


def shortest_plans(p: Puzzles, randomise: bool = False) -> Tensor:
    """(B, 16) moves of a shortest route; ties go to the first move, or a random one."""
    step = STEP.to(p.start.device)
    to_check, to_goal = distances(p.blocked, p.checkpoint), distances(p.blocked, p.goal)
    pos, seen, moves = p.start, p.start == p.checkpoint, []
    for _ in range(HORIZON):
        field = torch.where(seen[:, None], to_goal, to_check)
        good = field.gather(1, step[pos]) == field.gather(1, pos[:, None]) - 1
        weight = good * (torch.rand(good.shape, device=pos.device) + 1e-3) if randomise else good.float()
        move = weight.argmax(-1)
        moves.append(move)
        pos = step[pos, move]
        seen = seen | (pos == p.checkpoint)
    return torch.stack(moves, 1)


def verify(p: Puzzles, symbols: Tensor) -> tuple[Tensor, Tensor]:
    """Checks walks (B, N, 16) against the rules only; it never computes a route.

    Returns ``solved`` and ``progress``: how many opening moves are legal and still leave enough moves to
    finish by straight-line (Manhattan) distance. A solved walk has progress 16.
    """
    device = symbols.device
    step = STEP.to(device)
    xy = torch.stack([torch.arange(CELLS + 1) % SIZE, torch.arange(CELLS + 1) // SIZE], -1).to(device)
    manhattan = (xy[:, None] - xy[None]).abs().sum(-1)
    check, goal = p.checkpoint[:, None], p.goal[:, None]
    leg = manhattan[check, goal]
    pos = p.start[:, None].expand(symbols.shape[:2])
    ok, seen = torch.ones_like(pos, dtype=torch.bool), pos == check
    progress = torch.zeros_like(pos)
    for t in range(HORIZON):
        pos = step[pos, symbols[..., t]]
        seen = seen | (pos == check)
        remaining = torch.where(seen, manhattan[pos, goal], manhattan[pos, check] + leg)
        ok = ok & ~p.blocked.gather(1, pos) & (remaining <= HORIZON - 1 - t)
        progress += ok
    return ok, progress


def check_path(p: Puzzles, row: int, moves: list[int]) -> bool:
    """Rule check for one decoded answer: at most 16 legal moves, checkpoint visited, ends on the goal."""
    pos, check, goal = int(p.start[row]), int(p.checkpoint[row]), int(p.goal[row])
    blocked, seen = p.blocked[row].tolist(), pos == check
    for m in moves:
        pos = int(STEP[pos, m])
        if blocked[pos]:
            return False
        seen = seen or pos == check
    return len(moves) <= HORIZON and seen and pos == goal


def bfs_plan(p: Puzzles, row: int) -> list[int]:
    """Classical control: plain breadth-first search over (cell, checkpoint visited)."""
    blocked, step = p.blocked[row].tolist(), STEP.tolist()
    start, check, goal = int(p.start[row]), int(p.checkpoint[row]), int(p.goal[row])
    queue, visited = deque([(start, start == check, [])]), {(start, start == check)}
    while queue:
        pos, seen, path = queue.popleft()
        if seen and pos == goal:
            return path
        for m in range(4):
            nxt = step[pos][m]
            state = (nxt, seen or nxt == check)
            if not blocked[nxt] and state not in visited:
                visited.add(state)
                queue.append((*state, [*path, m]))
    return []


@torch.no_grad()
def search(
    p: Puzzles,
    policy: LatentBitWalkGRUProposer,
    codec: RoPEBitWalkCodec,
    budget: int = 2048,
    generations: int = 4,
    elite: int = 32,
    rate: float = 0.05,
    grader_weight: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Proposes, checks and evolves at most ``budget`` packed walks per puzzle, with no solution given.

    With ``grader_weight`` > 0, parents are also ranked by a SubtractiveMatrixGrader whose goal rows are the
    furthest walks found so far and whose anti rows are the earliest failures. Returns (paths, solved).
    """
    b, per = len(p), budget // (generations + 1)
    elite = min(elite, per)
    context = p.features().repeat_interleave(per, 0)
    paths = codec.pack_int64(policy(b * per, context)[0]).view(b, per)
    solved, progress = verify(p, codec.unpack_int64(paths))
    for _ in range(generations):
        if solved.any(1).all():
            break
        rank = progress.float()
        if grader_weight:
            vectors = codec.encode(paths)
            for i in range(b):
                best, worst = progress[i].topk(4).indices, progress[i].topk(8, largest=False).indices
                rank[i] += grader_weight * SubtractiveMatrixGrader(vectors[i, best], vectors[i, worst])(vectors[i])
        parents = paths.gather(1, (rank + 1e-3 * torch.rand_like(rank)).topk(elite, 1).indices)
        pick = torch.randint(elite, (2, b, per), device=paths.device)
        children = codec.bitwise_crossover(parents.gather(1, pick[0]), parents.gather(1, pick[1]))
        children = codec.bitwise_mutate(children, rate)
        child_solved, child_progress = verify(p, codec.unpack_int64(children))
        paths = torch.cat([paths, children], 1)
        solved, progress = torch.cat([solved, child_solved], 1), torch.cat([progress, child_progress], 1)
    best = progress.argmax(1, keepdim=True)
    return paths.gather(1, best).squeeze(1), solved.any(1)


def train_policy(p: Puzzles, steps: int = 3000, batch: int = 1024, hidden: int = 512, lr: float = 1e-3):
    """Fits the walk proposer by maximum likelihood on random shortest plans of the training puzzles."""
    policy = LatentBitWalkGRUProposer(HORIZON, hidden, 4 * CELLS).to(p.start.device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.100001)  # one warm-up step would divide by zero
    plans = torch.stack([shortest_plans(p, randomise=True) for _ in range(4)])
    for _ in range(steps):
        rows = torch.randint(len(p), (batch,), device=p.start.device)
        variant = torch.randint(len(plans), (batch,), device=rows.device)
        loss = -policy(batch, p[rows].features(), plans[variant, rows])[1].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    return policy.eval(), loss.item()
