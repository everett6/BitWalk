"""Plans for texts without a rule checker: rhetorical arcs, a critic that reads a self-written rubric, cliché repulsion."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .codec import HALT, RoPEBitWalkCodec, after_halt
from .kv_graph import KVNodeGraph
from .steps import split_steps
from .swarm import SubtractiveMatrixGrader

ESTABLISH_ANCHOR, ESCALATE_TENSION, SHIFT_PERSPECTIVE, HALT_PAYOFF = range(4)  # HALT_PAYOFF is the codec's HALT
MAX_MOVES, FEWEST = 16, 4


def beats(text: str, words: int = 18) -> list[str]:
    """Whole sentences in at most 15 groups of nearly equal count, about ``words`` words each."""
    parts = split_steps(text)
    n = max(1, min(MAX_MOVES - 1, len(parts), round(len(text.split()) / words)))
    return [" ".join(parts[i * len(parts) // n : (i + 1) * len(parts) // n]) for i in range(n)]


def cliches() -> Tensor:
    """(33, 16) predictable outlines of 5 to 15 beats: setting then only tension, setting only, half and half."""
    a, e, s = ESTABLISH_ANCHOR, ESCALATE_TENSION, SHIFT_PERSPECTIVE
    rows = []
    for n in range(5, MAX_MOVES):
        rows += [[a] + [e] * (n - 2) + [s], [a] * n, [a] * (n // 2) + [e] * (n - n // 2)]
    return torch.tensor([r + [HALT] * (MAX_MOVES - len(r)) for r in rows])


def candidates(codec: RoPEBitWalkCodec, pool: Tensor, shape: tuple[int, ...], rate: float = 0.1) -> Tensor:
    """Packed arcs drawn from ``pool``, half of them mutated; a mutation that leaves under 4 beats is undone."""
    arcs = pool[torch.randint(len(pool), shape, device=pool.device)]
    new = codec.bitwise_mutate(arcs, rate)
    symbols = codec.unpack_int64(new)
    new = codec.pack_int64(symbols.masked_fill(after_halt(symbols), HALT))
    short = (symbols[..., :FEWEST] == HALT).any(-1)
    return torch.where(short | (torch.rand(shape, device=pool.device) < 0.5), arcs, new)


class RubricCritic(nn.Module):
    """Scores arcs for a prompt. The prompt and its rubric criteria are chunks of a KVNodeGraph; the arc attends to the nodes."""

    def __init__(self, config, d: int = 256, hidden: int = 128, k: int = 8):
        super().__init__()
        self.graph = KVNodeGraph(config, k, edges=False)
        size = 2 * torch.Size(self.graph.shape[2:]).numel()
        self.norm, self.nodes, self.arc = nn.LayerNorm(size), nn.Linear(size, hidden), nn.Linear(d, hidden)
        self.score = nn.Sequential(nn.GELU(), nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def read(self, body: nn.Module, ids: Tensor, mask: Tensor, chunk: int, soft: bool = False) -> tuple[Tensor, Tensor | None]:
        """Middle-layer key-value nodes (B, N, size) and, in soft mode, the gate's log weights."""
        nodes, weights = self.graph.read(body, ids, chunk, soft, mask=mask)
        return nodes[:, :, nodes.shape[2] // 2].flatten(2).float(), weights

    def forward(self, memory: tuple[Tensor, Tensor | None], arcs: Tensor) -> Tensor:
        """Arc vectors (B, n, d) -> scores (B, n); only differences within a row mean anything."""
        nodes, weights = self.nodes(self.norm(memory[0])), memory[1]
        arc = self.arc(arcs)
        match = arc @ nodes.mT / arc.shape[-1] ** 0.5
        found = (match if weights is None else match + weights[:, None]).softmax(-1) @ nodes
        return self.score(torch.cat([arc, found], -1)).squeeze(-1)


def pairwise_loss(scores: Tensor, reward: Tensor) -> Tensor:
    """Logistic loss on every pair of a row, weighted by how clearly the rubric preferred one of them."""
    gap = reward[:, :, None] - reward[:, None]
    return (gap.abs() * nn.functional.softplus(-gap.sign() * (scores[:, :, None] - scores[:, None]))).sum() / gap.abs().sum()


def plan_scores(codec: RoPEBitWalkCodec, critic_scores: Tensor, arcs: Tensor, goals: Tensor, alpha: float = 1.0) -> Tensor:
    """(B, n) standardised critic plus standardised grader: near the prompt's goal arcs (B, g), away from the clichés."""
    anti = codec.encode(codec.pack_int64(cliches().to(arcs.device)))
    grade = torch.stack([SubtractiveMatrixGrader(codec.encode(g), anti, alpha=alpha)(codec.encode(a)) for g, a in zip(goals, arcs)])
    return sum((x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6) for x in (critic_scores, grade))
