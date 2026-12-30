"""Module 4: subtractive goal/anti-pattern grading and a subspace-isolated worker swarm."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .codec import RoPEBitWalkCodec, validate_trace


class SubtractiveMatrixGrader(nn.Module):
    """``S(v) = max_k <goal_k, v> - alpha * relu(max_j <anti_perp_j, v> - tau)`` on unit vectors.

    Anti-patterns are projected off the span of ``goal`` and ``prefixes``, so nothing in that span can be
    penalised. A full goal path does not span its own prefixes: pass those as ``prefixes``, which are
    protected but not scored.
    """

    def __init__(
        self,
        goal: Tensor,
        anti: Tensor | None = None,
        prefixes: Tensor | None = None,
        alpha: float = 1.0,
        tau: float = 0.1,
    ):
        super().__init__()
        self.alpha, self.tau = alpha, tau
        goal = F.normalize(goal.float(), dim=-1)
        protected = goal if prefixes is None else torch.cat([goal, F.normalize(prefixes.float(), dim=-1)])
        _, s, vh = torch.linalg.svd(protected, full_matrices=False)
        span = vh[s > 1e-4 * s[0]]
        anti = goal[:0] if anti is None else F.normalize(anti.float(), dim=-1)
        for _ in range(2):  # the second pass removes float32 residue from the first
            anti = anti - (anti @ span.T) @ span
        norms = anti.norm(dim=-1)
        keep = norms > 1e-3  # an anti-pattern inside the protected span has no penalisable part
        self.register_buffer("goal", goal)
        self.register_buffer("anti_perp", anti[keep] / norms[keep, None])

    def penalty(self, v: Tensor) -> Tensor:
        """(..., d) -> (...) anti-pattern penalty before scaling by alpha."""
        v = F.normalize(v.float(), dim=-1)
        if not len(self.anti_perp):
            return v.new_zeros(v.shape[:-1])
        return F.relu((v @ self.anti_perp.T).amax(-1) - self.tau)

    def forward(self, v: Tensor) -> Tensor:
        """(..., d) -> (...) score."""
        return (F.normalize(v.float(), dim=-1) @ self.goal.T).amax(-1) - self.alpha * self.penalty(v)


class SwarmRoPECodec(nn.Module):
    """Gives each of W workers its own d/W slice, so their walks never interfere when summed."""

    def __init__(self, d: int = 256, workers: int = 4, steps: int = 32):
        super().__init__()
        if d % workers:
            raise ValueError("d must be divisible by workers")
        self.d, self.workers = d, workers
        self.sub = RoPEBitWalkCodec(d // workers, steps)

    def encode(self, paths: Tensor) -> Tensor:
        """(B, W) int64 -> (B, W, d) contributions; sum over W for the shared bus vector."""
        return torch.diag_embed(self.sub.encode(paths).transpose(1, 2)).permute(0, 2, 3, 1).flatten(2)

    def decode(self, bus: Tensor) -> Tensor:
        """(B, d) -> (B, W) int64."""
        return self.sub.decode(bus.unflatten(-1, (self.workers, -1)))


class LatentSwarmOrchestrator(nn.Module):
    """Exchange continuous hidden states between workers without serializing messages as text or token IDs."""

    def __init__(self, workers: int, d_agent: int, d_bus: int):
        super().__init__()
        if workers < 2:
            raise ValueError("workers must be at least 2")
        if d_agent < 1 or d_bus < 1 or d_bus % workers:
            raise ValueError("d_bus must be positive and divisible by workers; d_agent must be positive")
        self.workers, self.d_agent, self.d_bus = workers, d_agent, d_bus
        lane = d_bus // workers
        self.to_lane = nn.Linear(d_agent, lane, bias=False)
        self.from_bus = nn.Linear(d_bus, d_agent, bias=False)

    def forward(self, states: Tensor, active: Tensor | None = None) -> dict[str, Tensor]:
        """Exchange ``(batch, workers, d_agent)`` states and return latent-only per-worker contexts.

        Each worker receives a projection of every *other* active worker, laid out in disjoint bus lanes.
        No tokenizer, vocabulary IDs, or text representation is involved in this interface.
        """
        if states.ndim != 3 or states.shape[1:] != (self.workers, self.d_agent):
            raise ValueError(f"states must have shape (batch, {self.workers}, {self.d_agent})")
        if not states.is_floating_point():
            raise ValueError("states must contain floating-point latent vectors, not token IDs")
        if active is None:
            active = torch.ones(states.shape[:2], dtype=torch.bool, device=states.device)
        elif active.shape != states.shape[:2] or active.dtype != torch.bool or active.device != states.device:
            raise ValueError("active must be a bool tensor with shape (batch, workers) on the states device")

        projected = self.to_lane(states) * active.unsqueeze(-1)
        lane_ids = torch.arange(self.workers, device=states.device)
        lanes = torch.nn.functional.one_hot(lane_ids, self.workers).to(projected.dtype)
        parts = (projected.unsqueeze(2) * lanes[None, :, :, None]).flatten(2)
        bus = parts.sum(1)
        incoming = self.from_bus(bus[:, None, :] - parts)
        return {"bus": bus, "parts": parts, "incoming": incoming, "active": active}


class LatentAgentSwarm(nn.Module):
    """Workers share a summed latent bus plus LLM slots that carry exact symbol IDs."""

    def __init__(
        self, d_llm: int, vocab_symbols: int, d: int = 256, workers: int = 4, steps: int = 32, domain: str = "AST"
    ):
        super().__init__()
        self.domain = domain
        self.codec = SwarmRoPECodec(d, workers, steps)
        self.adapter = nn.Linear(d, d_llm)
        self.symbols = nn.Embedding(vocab_symbols, d_llm)

    def forward(self, paths: Tensor, symbol_ids: Tensor) -> dict[str, Tensor]:
        """(B, W) paths and symbol IDs -> bus, per-worker parts, LLM slots and the trace-gate mask.

        Workers whose walk breaks the domain grammar are zeroed before anything downstream sees them.
        """
        valid = validate_trace(self.codec.sub.unpack_int64(paths), self.domain)
        parts = self.codec.encode(paths) * valid.unsqueeze(-1)
        slots = (self.adapter(parts) + self.symbols(symbol_ids)) * valid.unsqueeze(-1)
        return {"bus": parts.sum(1), "parts": parts, "slots": slots, "valid": valid}

    @staticmethod
    def marginal_rewards(parts: Tensor, reward_fn: Callable[[Tensor], Tensor]) -> Tensor:
        """Leave-one-out credit (B, W): ``R(v_full) - R(v_full - v_w)``."""
        full = parts.sum(1, keepdim=True)
        return reward_fn(full) - reward_fn(full - parts)
