"""Module 6: an N-gram memory table in system RAM, added to hidden states through a closed gate."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _rms_norm(x: Tensor) -> Tensor:
    return x * x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()


class ArtificialEngramModule(nn.Module):
    """K hashed N-gram lookups; only the rows that are read ever reach the GPU.

    Head k hashes the last ``ngrams[k]`` token IDs modulo ``primes[k]``. The sigmoid gate alone is never
    zero, so a zero-initialised output projection makes the module an exact identity at the start.
    """

    def __init__(
        self,
        d_model: int,
        d_mem: int = 64,
        ngrams: tuple[int, ...] = (2, 2, 3, 3),
        primes: tuple[int, ...] = (65521, 65519, 65497, 65479),
    ):
        super().__init__()
        if len(ngrams) != len(primes):
            raise ValueError("ngrams and primes must have the same length")
        self.ngrams, self.primes, self.d_mem = ngrams, primes, d_mem
        self.offsets = [sum(primes[:k]) for k in range(len(primes))]
        self.table = nn.Parameter(torch.randn(sum(primes), d_mem))
        d_read = d_mem * len(primes)
        self.query = nn.Linear(d_model, d_mem, bias=False)
        self.key = nn.Linear(d_read, d_mem, bias=False)
        self.out = nn.Linear(d_read, d_model, bias=False)
        nn.init.zeros_(self.out.weight)
        self._ids: Tensor | None = None

    def _apply(self, fn: Callable, recurse: bool = True) -> ArtificialEngramModule:
        # Hide the table from .to() / .cuda() / .half() so it stays in CPU RAM.
        table = self._parameters.pop("table")
        try:
            return super()._apply(fn, recurse)
        finally:
            self._parameters["table"] = table

    def hash_ids(self, input_ids: Tensor) -> Tensor:
        """(B, L) -> (B, L, K) table rows. Position t only sees tokens up to t."""
        ids, rows = input_ids.cpu().long() + 1, []
        for n, prime, offset in zip(self.ngrams, self.primes, self.offsets):
            h = torch.zeros_like(ids)
            for back in reversed(range(n)):
                h = (h * 1_000_003 + F.pad(ids, (back, 0))[:, : ids.shape[1]]) % prime
            rows.append(h + offset)
        return torch.stack(rows, -1)

    def forward(self, hidden: Tensor, input_ids: Tensor) -> Tensor:
        """Adds gated memory to hidden states (B, L, d_model)."""
        rows = F.embedding(self.hash_ids(input_ids), self.table, sparse=True).flatten(2)
        memory = rows.to(self.out.weight.device, self.out.weight.dtype)
        q, k = _rms_norm(self.query(hidden.to(memory.dtype))), _rms_norm(self.key(memory))
        gate = torch.sigmoid((q * k).sum(-1, keepdim=True) / math.sqrt(self.d_mem))
        return hidden + (gate * self.out(memory)).to(hidden.dtype)

    def attach(self, model: nn.Module, layer: nn.Module) -> list:
        """Hooks the module onto a decoder layer's output; returns handles whose ``remove()`` undoes it.

        shortcut: N-grams see only the ids of the current call, so generate with use_cache=False.
        """

        def grab(_module: nn.Module, args: tuple, kwargs: dict) -> None:
            self._ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]

        def inject(_module: nn.Module, _args: tuple, output: Tensor | tuple) -> Tensor | tuple:
            if isinstance(output, tuple):
                return (self(output[0], self._ids), *output[1:])
            return self(output, self._ids)

        return [model.register_forward_pre_hook(grab, with_kwargs=True), layer.register_forward_hook(inject)]
