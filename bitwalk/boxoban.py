"""Boxoban (Sokoban, 10x10 with four boxes): GPU rules and an answer-free search over packed walks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .codec import RoPEBitWalkCodec
from .triton_kernels import available, fused_play

SIZE, CELLS = 10, 100
DELTA = (-SIZE, SIZE, -1, 1)  # UP, DOWN, LEFT, RIGHT as 0..3; every level is walled in, so no step leaves the grid


@dataclass
class Levels:
    """A batch of levels: (B, 100) bool ``walls``, ``goals`` and ``boxes``, and the (B,) player cell."""

    walls: Tensor
    goals: Tensor
    boxes: Tensor
    player: Tensor

    def __len__(self) -> int:
        return len(self.player)

    def __getitem__(self, i) -> Levels:
        return Levels(self.walls[i], self.goals[i], self.boxes[i], self.player[i])

    def to(self, device) -> Levels:
        return Levels(*(x.to(device) for x in (self.walls, self.goals, self.boxes, self.player)))

    def features(self) -> Tensor:
        """(B, 400) network input."""
        return torch.cat([self.walls, self.goals, self.boxes, F.one_hot(self.player, CELLS)], 1).float()


def parse(texts: list[str]) -> Levels:
    """Levels from 100-character rows of the released files (newlines removed)."""
    raw = torch.frombuffer(bytearray("".join(texts), "ascii"), dtype=torch.uint8).view(-1, CELLS)
    has = lambda chars: torch.isin(raw, torch.tensor([ord(c) for c in chars], dtype=torch.uint8))  # noqa: E731
    return Levels(has("#"), has(".*+"), has("$*"), has("@+").int().argmax(1))


def play(levels: Levels, symbols: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Plays (B, N, T) walks by the game rules, where a blocked move does nothing.

    Returns the symbols used until solved (999 = never), which moves had an effect, and a search score made
    from the rules alone: solved walks first, shortest first, then the best position the walk passed through.
    """
    b, n, steps = symbols.shape
    row = torch.arange(CELLS, device=symbols.device)
    gap = (row[:, None] // SIZE - row // SIZE).abs() + (row[:, None] % SIZE - row % SIZE).abs()
    # Distance from every cell to its nearest goal, and corners a box can never leave.
    near = torch.where(levels.goals[:, None], gap, 99).min(-1).values
    w = levels.walls.view(b, SIZE, SIZE)
    up, down, left, right = (w.roll(s, d).view(b, CELLS) for s, d in ((1, 1), (-1, 1), (1, 2), (-1, 2)))
    cost = near + 50 * ((up | down) & (left | right) & ~levels.goals)
    if available(symbols):
        length, moved, best = fused_play(levels.walls, levels.goals, levels.boxes, levels.player, cost.float(), symbols)
        return length, moved, torch.where(length < 999, 1000.0 - length, best)

    flat = lambda x: x[:, None].expand(b, n, *x.shape[1:]).reshape(b * n, *x.shape[1:])  # noqa: E731
    walls, goals, boxes, pos, cost = map(flat, (levels.walls, levels.goals, levels.boxes, levels.player, cost.float()))
    boxes, delta = boxes.clone(), torch.tensor(DELTA, device=symbols.device)
    length = torch.full((b * n,), 999, device=symbols.device)
    best, moved = torch.full((b * n,), -1e4, device=symbols.device), []
    for t, move in enumerate(symbols.reshape(b * n, steps).unbind(1)):
        ahead = pos + delta[move]
        beyond = (ahead + delta[move]).clamp(0, CELLS - 1)
        at = lambda grid, cell: grid.gather(1, cell[:, None]).squeeze(1)  # noqa: E731
        push = at(boxes, ahead)
        ok = ~at(walls, ahead) & ~(push & (at(walls, beyond) | at(boxes, beyond))) & (length == 999)
        shove = (push & ok)[:, None]
        boxes = boxes ^ (shove & (F.one_hot(ahead, CELLS) + F.one_hot(beyond, CELLS)).bool())
        pos = torch.where(ok, ahead, pos)
        length = torch.where((length == 999) & ~(boxes & ~goals).any(1), t + 1, length)
        best = best.maximum(-(cost * boxes).sum(1))
        moved.append(ok)
    length = length.view(b, n)
    return length, torch.stack(moved, 1).view(b, n, steps), torch.where(length < 999, 1000.0 - length, best.view(b, n))


@torch.no_grad()
def search(levels: Levels, propose, codec: RoPEBitWalkCodec, budget: int, generations: int = 4) -> list[list[int] | None]:
    """Best plan among ``budget`` packed walks per level, or None. ``propose(levels, n)`` gives (B, n, T) symbols.

    ``generations=0`` spends the whole budget on proposals.
    """
    b, per = len(levels), budget // (generations + 1)
    elite = min(64, per)
    paths = codec.pack_int64(propose(levels, per))
    score = play(levels, codec.unpack_int64(paths))[2]
    for _ in range(generations):
        score, top = score.topk(elite, 1)
        paths = paths.gather(1, top)
        pick = torch.randint(elite, (2, b, per), device=paths.device)
        children = codec.bitwise_mutate(codec.bitwise_crossover(paths.gather(1, pick[0]), paths.gather(1, pick[1])), 0.05)
        paths = torch.cat([paths, children], 1)
        score = torch.cat([score, play(levels, codec.unpack_int64(children))[2]], 1)
    walks = codec.unpack_int64(paths.gather(1, score.argmax(1, keepdim=True)))
    length, moved, _ = play(levels, walks)
    return [
        [s for s, m in zip(w, keep) if m] if n < 999 else None
        for w, keep, n in zip(walks[:, 0].tolist(), moved[:, 0].tolist(), length[:, 0].tolist())
    ]
