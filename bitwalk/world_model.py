"""Predicts in int64 codes what an operation does, picks operations, and judges imagined results, on top of the thinking core.

Inspired by JEPA (LeCun, 2022): predict the representation of what comes next, not its text. It is not one, because the encoder is
not trained here. Its codes of the real next states are the targets, so the representation cannot collapse.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .latent_tree import LatentValueHead
from .swarm import LatentSwarmOrchestrator
from .thinking_core import BitWalkThinkingCore, State


class Outcome(NamedTuple):
    """What really happens if each of n tasks takes another operation. Three questions that must not be mixed up."""

    state: State  # the codec's state of the result; anything where there is none to show
    valid: Tensor  # (n,) bool: the operation can be done
    permitted: Tensor  # (n,) bool: training may use the result, because it is not held out for the test
    reachable: Tensor  # (n,) bool: the goal can still be reached in the steps left after it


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
        self.left = nn.Embedding(8, size)  # how many operations may still be done from the state it is given with; 0 at the end
        self.to(embedding.device)
        if numbers > 100:
            raise ValueError("numbers have two digits")

    def message(self, state: Tensor, goal: Tensor | None) -> Tensor:
        """What the agent with the state hears from the one with the goal, (n, R * d_code). Without a goal the other is silent.

        It does not depend on the state, so it stays good for imagined ones.
        """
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

    def told(self, v: Tensor, message: Tensor, left: Tensor) -> Tensor:
        return torch.cat([self.louder(v.flatten(1)), message + self.left(left)], -1)

    def propose(self, v: Tensor, message: Tensor, left: Tensor) -> Tensor:
        """Log-probabilities (n, kinds, numbers) of the next operation, ``left`` (n,) >= 1 being possible; the digits depend on the kind."""
        out = self.choose(self.told(v, message, left)).float().unflatten(-1, (-1, 21))
        ones, tens = out[..., 11:].log_softmax(-1), out[..., 1:11].log_softmax(-1)
        number = (tens[..., :, None] + ones[..., None, :]).flatten(-2)[..., : self.allowed.shape[1]]
        scores = (out[..., :1].log_softmax(-2) + number).masked_fill(~self.allowed, -torch.inf)
        return scores.flatten(1).log_softmax(-1).view_as(scores)

    def candidates(self, v: Tensor, message: Tensor, left: Tensor, width: int) -> tuple[Tensor, Tensor]:
        """Kinds and numbers (n, width), the most likely first."""
        best = self.propose(v, message, left).flatten(1).topk(width).indices
        return best // self.allowed.shape[1], best % self.allowed.shape[1]

    def promising(self, v: Tensor, message: Tensor, left: Tensor) -> Tensor:
        """(n,): a logit that the goal can be reached from this state in ``left`` (n,) more operations. With 0 it must be the goal."""
        return self.value(self.told(v, message, left).float())

    def plan(self, v: Tensor, message: Tensor, left: Tensor, depth: Tensor, width: int = 4) -> tuple[Tensor, Tensor, State]:
        """Beam search in imagined states: the first operation (kinds, numbers) of the best sequence, and the state it should give.

        ``left`` counts from ``v``. Task i looks ``depth[i]`` steps ahead, at most ``left[i]``. A sequence's score is the chance that all its states are
        promising, so one bad state on the way cannot be made up for later. Depth 1 judges each next state alone.
        """
        if (depth > left).any() or (depth < 1).any():
            raise ValueError("depth must be between 1 and the steps left")
        n, row = len(v), torch.arange(len(v), device=v.device)
        kinds, numbers = self.candidates(v, message, left, width)
        first = beam = State(*(x.unflatten(0, (n, width)) for x in self.predict(v.repeat_interleave(width, 0), kinds.flatten(), numbers.flatten())))

        def judge(s: State, done: int) -> Tensor:
            paths = s.v.shape[1]  # tasks that look less far have no such state; their scores are thrown away below
            told = message.repeat_interleave(paths, 0), (left - done).clamp(min=0).repeat_interleave(paths)
            return F.logsigmoid(self.promising(s.v.flatten(0, 1), *told)).view(n, paths)

        score, origin = judge(beam, 1), torch.arange(width, device=v.device).expand(n, width)
        for k in range(1, int(depth.max())):
            some = (left - k).clamp(min=1).repeat_interleave(width)  # k operations done, one more now
            a, b = self.candidates(beam.v.flatten(0, 1), message.repeat_interleave(width, 0), some, width)
            made = self.predict(beam.v.flatten(0, 1).repeat_interleave(width, 0), a.flatten(), b.flatten())
            made = State(*(x.unflatten(0, (n, width * width)) for x in made))
            total = score.repeat_interleave(width, 1) + judge(made, k + 1)
            total, keep = total.topk(width, -1)
            on = depth > k
            state = State(*(torch.where(on.view(-1, *[1] * (x.ndim - 1)), x[row[:, None], keep], y) for x, y in zip(made, beam)))
            origin, score, beam = torch.where(on[:, None], origin.gather(1, keep // width), origin), torch.where(on[:, None], total, score), state
        best = origin[row, score.argmax(1)]
        return kinds[row, best], numbers[row, best], State(*(x[row, best] for x in first))

    def loss(self, states: list[State], kinds: Tensor, numbers: Tensor, steps: Tensor, budget: Tensor,
             run: Callable[[int, Tensor, Tensor], Outcome], goal: Tensor | None = None, teacher: float = 0.5, blind: bool = False, width: int = 4) -> dict[str, Tensor]:  # fmt: skip
        """``states`` are the codec's own, start first; task i has ``steps[i]`` of the operations (n, K); the rest may be any allowed ones.

        ``run(k, kinds, numbers)`` really does another operation at step k. Whether the goal can still be reached then, not whether
        it is the written operation, is what the value head learns. The predictor learns from these results too: trained on written
        operations only, it was wrong about most others, and those are what it has to imagine. Neither learns anything from a
        result that is held out. An operation that cannot be done has no result, so nothing is held out: it is simply not promising.

        With probability ``teacher`` a task goes on from the codec's state instead of the predicted one.
        """
        parts, v = {"predict": [], "propose": [], "value": []}, states[0].v.detach()
        row = torch.arange(len(v), device=v.device)
        for k, right in enumerate(states[1:]):
            on = (k < steps).float()
            mean = lambda x: (x * on).sum() / on.sum().clamp(min=1)  # noqa: B023, E731
            now, kind, number, left = states[k].v.detach(), kinds[:, k], numbers[:, k], (budget - k).clamp(min=1)
            after = self.predict(v, None if blind else kind, number)
            parts["predict"].append(mean(self.core.apart(after, right).mean((1, 2))))
            message = self.message(now, goal)
            scores = self.propose(now, message, left)
            parts["propose"].append(mean(-scores[row, kind, number]))
            # The value head learns on what it will judge: the imagined result of any of the ``width`` likeliest operations. Drawn by
            # their probability, a confident proposer hardly ever showed it a wrong one, and it called everything promising.
            with torch.no_grad():
                pick = torch.randint(width, (len(v),), device=v.device)
                other = [x[row, pick] for x in self.candidates(now, message, left, width)]
                tried = run(k, *other)
            made = self.predict(now, *((None,) if blind else other))
            parts["predict"].append(mean(self.core.apart(made, tried.state).mean((1, 2)) * (tried.valid & tried.permitted)))
            everyone = torch.ones_like(tried.valid)
            for seen, label, use in ((made.v, tried.valid & tried.reachable, tried.permitted | ~tried.valid), (right.v, everyone, everyone)):
                each = F.binary_cross_entropy_with_logits(self.promising(seen.detach(), message, left - 1), label.to(now), reduction="none")
                parts["value"].append(mean(each * use))
            swap = torch.rand(len(v), 1, 1, 1, device=v.device) < teacher
            v = torch.where(swap, right.v.detach(), after.v)
        return {name: torch.stack(x).mean() for name, x in parts.items()}
