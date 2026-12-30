"""Predicts in int64 codes what an operation does, picks operations, and judges imagined results, on top of the thinking core.

The idea is JEPA's (LeCun, 2022): predict the representation of what comes next, not its text. Unlike a full JEPA the encoder
is not trained here. Its codes of the real next states are the targets, so the representation cannot collapse.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .latent_tree import LatentValueHead
from .swarm import LatentSwarmOrchestrator
from .thinking_core import BitWalkThinkingCore, State


class BitWalkWorldModel(nn.Module):
    """States are those of a codec with ``registers`` codes, one path each: v is (n, 1, R, d_code).

    ``allowed`` (kinds, numbers) says which operations exist. Two agents share a task: one sees the state, the other the goal,
    and what the first knows of the goal is the ``message`` alone.
    """

    def __init__(self, embedding: Tensor, allowed: Tensor, registers: int = 4, d: int = 256, layers: int = 4, heads: int = 8,
                 snap: bool = True, d_code: int = 256, hidden: int = 1024):  # fmt: skip
        super().__init__()
        self.core = BitWalkThinkingCore(embedding, d, layers, registers, heads=heads, snap=snap, memory=False, d_code=d_code)
        kinds, numbers = allowed.shape
        self.register_buffer("allowed", allowed, persistent=False)
        self.kind = nn.Embedding(kinds, d)
        self.digits = nn.Embedding(20, d)  # tens, then ones
        size = registers * d_code
        self.bus = LatentSwarmOrchestrator(2, size, size)
        self.choose = nn.Sequential(nn.Linear(2 * size, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, kinds * 21))
        self.value = LatentValueHead(2 * size, hidden)
        self.to(embedding.device)
        if numbers > 100:
            raise ValueError("numbers have two digits")

    def message(self, state: Tensor, goal: Tensor | None) -> Tensor:
        """What the agent with the state hears from the one with the goal, (n, R * d_code). Without a goal the other is silent."""
        states = torch.stack([state, state if goal is None else goal], 1).flatten(2)
        active = torch.tensor([True, goal is not None], device=state.device).expand(len(state), 2)
        return self.bus(self.louder(states), active)["incoming"][:, 0]

    @staticmethod
    def louder(v: Tensor) -> Tensor:
        """Code vectors have length 1, so each number in them is tiny."""
        return v * 16

    def predict(self, v: Tensor, kind: Tensor | None, number: Tensor | None = None) -> State:
        """The state after operation ``kind`` (n,) with ``number`` (n,). Without an operation it can only guess (a control)."""
        if kind is None:
            return self.core.step(v, None, None)
        operation = torch.stack([self.kind(kind), self.digits(number // 10), self.digits(10 + number % 10)], 1)
        return self.core.step(v, operation, None)

    def propose(self, v: Tensor, message: Tensor) -> Tensor:
        """Log-probabilities (n, kinds, numbers); the digits depend on the kind."""
        out = self.choose(torch.cat([self.louder(v.flatten(1)), message], -1)).float().unflatten(-1, (-1, 21))
        ones, tens = out[..., 11:].log_softmax(-1), out[..., 1:11].log_softmax(-1)
        number = (tens[..., :, None] + ones[..., None, :]).flatten(-2)[..., : self.allowed.shape[1]]
        scores = (out[..., :1].log_softmax(-2) + number).masked_fill(~self.allowed, -torch.inf)
        return scores.flatten(1).log_softmax(-1).view_as(scores)

    def candidates(self, v: Tensor, message: Tensor, width: int) -> tuple[Tensor, Tensor]:
        """Kinds and numbers (n, width), the most likely first."""
        best = self.propose(v, message).flatten(1).topk(width).indices
        return best // self.allowed.shape[1], best % self.allowed.shape[1]

    def promising(self, v: Tensor, message: Tensor) -> Tensor:
        """(n,): a logit that the goal can still be reached from this state."""
        return self.value(torch.cat([self.louder(v.flatten(1)), message], -1).float())

    def loss(self, states: list[State], kinds: Tensor, numbers: Tensor, steps: Tensor, goal: Tensor | None = None,
             teacher: float = 0.5, blind: bool = False, width: int = 4) -> dict[str, Tensor]:  # fmt: skip
        """``states`` are the codec's own, start first; task i has ``steps[i]`` of the operations (n, K); the rest may be any allowed ones.

        With probability ``teacher`` a task goes on from the codec's state instead of the predicted one.
        """
        parts, v = {"predict": [], "propose": [], "value": []}, states[0].v.detach()
        row = torch.arange(len(v), device=v.device)
        for k, right in enumerate(states[1:]):
            on = (k < steps).float()
            mean = lambda x: (x * on).sum() / on.sum().clamp(min=1)  # noqa: B023, E731
            now, kind, number = states[k].v.detach(), kinds[:, k], numbers[:, k]
            after = self.predict(v, None if blind else kind, number)
            parts["predict"].append(mean(self.core.apart(after, right).mean((1, 2))))
            message = self.message(now, goal)
            scores = self.propose(now, message)
            parts["propose"].append(mean(-scores[row, kind, number]))
            # The value head learns on what it will judge: the imagined result of any of the ``width`` likeliest operations. Drawn by
            # their probability, a confident proposer hardly ever showed it a wrong one, and it called everything promising.
            # shortcut: only the written operation counts as right, though another order can also reach the goal. If the value
            # head turns out weak on lists, search for other solutions.
            with torch.no_grad():
                pick = torch.randint(width, (len(v),), device=v.device)
                other = [x[row, pick] for x in self.candidates(now, message, width)]
                made = self.predict(now, *((None,) if blind else other)).v
                truth = ((other[0] == kind) & (other[1] == number)).float()
            for seen, label in ((made, truth), (right.v.detach(), torch.ones_like(truth))):
                parts["value"].append(mean(F.binary_cross_entropy_with_logits(self.promising(seen, message), label, reduction="none")))
            swap = torch.rand(len(v), 1, 1, 1, device=v.device) < teacher
            v = torch.where(swap, right.v.detach(), after.v)
        return {name: torch.stack(x).mean() for name, x in parts.items()}
