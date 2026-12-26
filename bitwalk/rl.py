"""Module 5: discrete GRU walk policy, bitwise evolution and answer-free GRPO."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

from .codec import RoPEBitWalkCodec, parses_as_python, validate_trace
from .swarm import SubtractiveMatrixGrader


class LatentBitWalkGRUProposer(nn.Module):
    """Autoregressive categorical policy over the four moves, optionally conditioned on a context."""

    def __init__(self, steps: int = 32, hidden: int = 128, d_context: int | None = None):
        super().__init__()
        self.steps = steps
        self.embed = nn.Embedding(5, hidden)  # index 4 is the start token
        self.cell = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, 4)
        self.context = nn.Linear(d_context, hidden) if d_context else None

    def forward(
        self, n: int, context: Tensor | None = None, forced: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Samples n walks: symbols (n, T), summed log-probs (n,) and mean step entropy in nats (n,).

        ``forced`` (n, T) scores the given walks instead of sampling; entries of -1 after a short walk are skipped.
        """
        device = self.head.weight.device
        h = torch.zeros(n, self.cell.hidden_size, device=device)
        if self.context is not None and context is not None:
            h = torch.tanh(self.context(context.float())).expand(n, -1)
        token = torch.full((n,), 4, device=device)
        symbols, logps, entropies = [], [], []
        for t in range(self.steps):
            h = self.cell(self.embed(token), h)
            logp = self.head(h).log_softmax(-1)
            token = torch.multinomial(logp.detach().exp(), 1).squeeze(1) if forced is None else forced[:, t]
            symbols.append(token)
            real = token >= 0
            token = token.clamp(min=0)
            logps.append(logp.gather(1, token[:, None]).squeeze(1) * real)
            entropies.append(-(logp.exp() * logp).sum(-1))
        return torch.stack(symbols, 1), torch.stack(logps, 1).sum(1), torch.stack(entropies, 1).mean(1)


def ast_exact_reward(symbols: Tensor) -> Tensor:
    """1.0 where a walk obeys the scope grammar and renders to parseable Python, else 0.0."""
    ok = validate_trace(symbols, "AST").tolist()
    rows = symbols.tolist()
    return torch.tensor([float(g and parses_as_python(r)) for g, r in zip(ok, rows)], device=symbols.device)


class ReplayGoals:
    """Fixed seed goals plus bounded buffers of discovered goals and known failures."""

    def __init__(self, seed_goals: Tensor, seed_anti: Tensor | None = None, capacity: int = 8):
        self.seed_goals, self.capacity = seed_goals, capacity
        self.goals = seed_goals[:0]
        self.anti = seed_goals[:0] if seed_anti is None else seed_anti

    def grader(self, **kwargs: float) -> SubtractiveMatrixGrader:
        """A grader over the current buffers."""
        return SubtractiveMatrixGrader(torch.cat([self.seed_goals, self.goals]), self.anti, **kwargs)

    def update(self, v: Tensor, score: Tensor, exact: Tensor, promote_at: float = 0.9) -> None:
        """Promotes the best verified walk above ``promote_at``; records the best-scoring failure."""
        good, bad = (exact > 0) & (score >= promote_at), exact <= 0
        if good.any():
            self.goals = torch.cat([self.goals, v[good][score[good].argmax()][None]])[-self.capacity :]
        if bad.any():
            self.anti = torch.cat([self.anti, v[bad][score[bad].argmax()][None]])[-self.capacity :]


def evolve(
    codec: RoPEBitWalkCodec,
    paths: Tensor,
    score_fn: Callable[[Tensor], Tensor],
    population: int = 10_000,
    generations: int = 1,
    elite: int = 64,
    rate: float = 0.05,
) -> Tensor:
    """Breeds packed genomes by crossover and XOR mutation; returns the elite, best first."""
    for _ in range(generations):
        a, b = paths[torch.randint(len(paths), (2, population), device=paths.device)]
        pool = torch.cat([paths, codec.bitwise_mutate(codec.bitwise_crossover(a, b), rate)]).unique()
        paths = pool[score_fn(codec.encode(pool)).topk(min(elite, len(pool))).indices]
    return paths


def grpo_rl_step(
    policy: LatentBitWalkGRUProposer,
    codec: RoPEBitWalkCodec,
    replay: ReplayGoals,
    optimizer: torch.optim.Optimizer,
    group: int = 256,
    exact_fn: Callable[[Tensor], Tensor] = ast_exact_reward,
    context: Tensor | None = None,
    entropy_coef: float = 0.2,
    evolve_population: int = 0,
    update_replay: bool = True,
) -> dict[str, float]:
    """One critic-free GRPO update with ``R = 0.85 S + 0.10 exact + 0.05 H / ln 4``.

    Evolved walks only feed the replay buffers: they are off-policy, so they get no policy gradient.
    """
    symbols, logp, entropy = policy(group, context)
    with torch.no_grad():
        paths = codec.pack_int64(symbols)
        v, grader = codec.encode(paths), replay.grader()
        score, exact = grader(v), exact_fn(symbols)
        reward = 0.85 * score + 0.10 * exact + 0.05 * entropy / math.log(4)
        advantage = (reward - reward.mean()) / (reward.std() + 1e-6)
    # logp is summed over steps, so the bonus uses whole-walk entropy; a per-step mean lets the policy collapse.
    loss = -(advantage * logp).mean() - entropy_coef * policy.steps * entropy.mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    if update_replay:
        if evolve_population:
            paths = evolve(codec, paths, grader, evolve_population)
            v, exact = codec.encode(paths), exact_fn(codec.unpack_int64(paths))
            score = grader(v)
        replay.update(v, score, exact)
    return {
        "reward": reward.mean().item(),
        "score": score.mean().item(),
        "exact": exact.mean().item(),
        "entropy": entropy.mean().item(),
    }
