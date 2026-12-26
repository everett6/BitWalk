"""Module 3, phases 2 and 3: a walk vector gates r singular sliders of a fixed low-rank weight delta."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import Tensor, nn


def build_svd_kitchen_basis(weight_delta: Tensor, rank: int = 32) -> tuple[Tensor, Tensor, Tensor]:
    """Truncated SVD of an ``nn.Linear`` weight delta (d_out, d_in), e.g. expert minus base.

    Returns U (d_in, r), S (r,) and V (r, d_out) with ``delta.T ~= U diag(S) V``.
    """
    u, s, vh = torch.linalg.svd(weight_delta.float().T, full_matrices=False)
    return u[:, :rank], s[:rank], vh[:rank]


class ZeroBloatBitWalkHyperAdapter(nn.Module):
    """Wraps a frozen linear layer: ``y = base(x) + ((x U) * s(v)) V`` with only s generated."""

    def __init__(
        self,
        base: nn.Linear,
        d_latent: int = 256,
        rank: int = 32,
        hidden: int = 64,
        basis: tuple[Tensor, Tensor] | None = None,
    ):
        super().__init__()
        self.base = base.requires_grad_(False)
        if basis is None:
            u = nn.init.orthogonal_(torch.empty(base.in_features, rank))
            v = nn.init.orthogonal_(torch.empty(rank, base.out_features))
        else:
            u, v = basis
        self.register_buffer("U", u.detach().clone().to(base.weight.device))
        self.register_buffer("V", v.detach().clone().to(base.weight.device))
        self.head = nn.Sequential(nn.Linear(d_latent, hidden), nn.GELU(), nn.Linear(hidden, rank))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head.to(base.weight.device)
        self.sliders: Tensor | None = None  # active state, (r,) or (B, r)

    def condition(self, v: Tensor) -> Tensor:
        """Computes and activates the sliders for walk vectors (B, d_latent)."""
        self.sliders = self.head(v.float())
        return self.sliders

    def forward(self, x: Tensor) -> Tensor:
        y = self.base(x)
        if self.sliders is None:
            return y
        s = self.sliders
        if s.dim() == 2:
            s = s.view(s.shape[0], *[1] * (x.dim() - 2), -1)
        return y + ((x @ self.U.to(x.dtype)) * s.to(x.dtype)) @ self.V.to(x.dtype)

    def delta_weight(self, sliders: Tensor) -> Tensor:
        """The delta for one slider vector (r,), shaped like ``base.weight`` so it can be baked in."""
        return ((self.U * sliders) @ self.V).T


class RecurrentBitWalkHyperContext(nn.Module):
    """Fixed-size slider state: ``s_t = (1 - beta_t) * s_{t-1} + beta_t * s~_t`` for each text chunk."""

    def __init__(self, d_model: int, rank: int = 32, hidden: int = 64):
        super().__init__()
        self.rank = rank
        self.candidate = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, rank))
        self.gate = nn.Linear(d_model + rank, rank)
        nn.init.zeros_(self.candidate[-1].weight)
        nn.init.zeros_(self.candidate[-1].bias)

    def forward(self, chunk_summary: Tensor, state: Tensor | None = None) -> Tensor:
        """(B, d_model), (B, r) -> next state (B, r)."""
        h = chunk_summary.float()
        state = h.new_zeros(len(h), self.rank) if state is None else state
        beta = torch.sigmoid(self.gate(torch.cat([h, state], -1)))
        return (1 - beta) * state + beta * self.candidate(h)

    def stream(
        self,
        encode_chunk: Callable[[Tensor], Tensor],
        input_ids: Tensor,
        adapters: Iterable[ZeroBloatBitWalkHyperAdapter],
        chunk_len: int = 512,
    ) -> Tensor:
        """Reads (B, L) ids chunk by chunk, carrying only the sliders between chunks.

        ``encode_chunk`` maps ids to hidden states (B, l, d_model) and must not keep a KV cache.
        Run under ``no_grad`` for constant memory; with gradients the graph grows with every chunk.
        """
        adapters, state = list(adapters), None
        for ids in input_ids.split(chunk_len, 1):
            state = self(encode_chunk(ids).mean(1), state)
            for adapter in adapters:
                adapter.sliders = state
        return state
