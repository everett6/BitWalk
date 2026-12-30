"""A 64-bit thought language that the model invents itself: learned bits, one int64 per thought, exact rotary embedding."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .codec import RoPEBitWalkCodec
from .triton_kernels import fused_int64_rope_embed, fused_ste_bitpack

BITS = 64


def unique_thoughts(codes: Tensor, valid: Tensor | None = None) -> Tensor:
    """(..., N, R) int64 -> (..., N) bool: True for the first of all rows that hold exactly the same R codes.

    Rows that are not ``valid`` (..., N) are never kept and never count as the first one.
    """
    same = (codes[..., :, None, :] == codes[..., None, :, :]).all(-1)
    if valid is None:
        return ~same.tril(-1).any(-1)
    return valid & ~(same & valid[..., None, :]).tril(-1).any(-1)


def hamming_distance(a: Tensor, b: Tensor) -> Tensor:
    """Number of different bits between int64 codes, 0 to 64."""
    x = (a ^ b)[..., None] >> torch.arange(BITS, device=a.device)
    return (x & 1).sum(-1)


def annealed(progress: float, first: float = 1.0, last: float = 0.05) -> float:
    """Temperature after a share ``progress`` of training: falls by the same factor in every equal stretch."""
    return first * (last / first) ** min(max(progress, 0.0), 1.0)


def bit_usage_loss(bits: Tensor) -> Tensor:
    """(..., 64) bits -> 0 if every bit is 1 half of the time and no two bits move together, about 1 if all are constant or equal.

    It judges the hard bits (with straight-through gradients): soft probabilities near 0.5 would look balanced even if the
    bits made from them never change.
    """
    x = 2 * ((bits > 0.5).to(bits.dtype) + (bits - bits.detach())).flatten(0, -2) - 1
    mean = x.mean(0)
    covariance = x.mT @ x / len(x) - mean[:, None] * mean
    together = covariance.square().sum() - covariance.diagonal().square().sum()
    return mean.square().mean() + together / (BITS * (BITS - 1))


class RunningNorm(nn.Module):
    """Takes away what an LLM's states have in common, by running mean and spread of every number.

    The states of DeepSeek-R1-Distill-Qwen-1.5B are nearly the same for every problem, so a fresh encoder gave only 6 of 64
    bits that ever changed, and training did not repair it. Behind this, all 64 change from the start.
    """

    def __init__(self, d: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("square", torch.ones(d))
        self.register_buffer("seen", torch.zeros(()))

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """``mask`` (the shape of x without its last axis) keeps padding out of the statistics."""
        x = x.float()
        if self.training:
            with torch.no_grad():
                rows = x.flatten(0, -2)
                self.seen = self.seen + 1
                new = (1 / self.seen).clamp(min=0.01)
                # New tensors, not in place: earlier thoughts of the same problem still need the old ones going back.
                share = torch.ones_like(rows[:, :1]) if mask is None else mask.flatten()[:, None].float()
                share = share / share.sum().clamp(min=1)
                self.mean = self.mean.lerp((share * rows).sum(0), new)
                self.square = self.square.lerp((share * rows.square()).sum(0), new)
        return (x - self.mean) / (self.square - self.mean.square()).clamp(min=1e-4).sqrt()


class LearnedBitWalkFSQ(nn.Module):
    """Hidden state -> 64 hard bits = one int64 -> the exact rotary vector of ``RoPEBitWalkCodec``.

    ``words`` (V, e), rows of a frozen embedding table, adds the Rosetta head: during training it reads the ``tokens`` words
    of the written step back out of the bits alone. It does not see the words before, which would let it guess without
    the bits. In eval mode the head refuses to run. A thought may span several ``registers``; the head then reads all of them.

    ``tau`` = None trains with hard bits and straight-through gradients. A number trains with the soft bits sigmoid(z / tau)
    instead. Eval mode always uses hard bits.
    """

    def __init__(self, d_hidden: int, d: int = 256, words: Tensor | None = None, tokens: int = 8, hidden: int = 512, registers: int = 1):
        super().__init__()
        self.codec = RoPEBitWalkCodec(d, BITS // 2)
        self.encoder = nn.Linear(d_hidden, BITS)
        self.rosetta, self.tau, self.fused = None, None, True
        if words is not None:
            self.register_buffer("words", F.normalize(words.detach().float(), dim=-1), persistent=False)
            self.rosetta = nn.Sequential(
                nn.Linear(registers * BITS, hidden), nn.GELU(), nn.Linear(hidden, tokens * 128), nn.Unflatten(-1, (tokens, 128)),
                nn.GELU(), nn.Linear(128, words.shape[1]),
            )  # fmt: skip

    def logits(self, hidden: Tensor) -> Tensor:
        """(..., d_hidden) -> (..., 64)"""
        with torch.autocast(hidden.device.type, enabled=False):
            # Normalised and tripled as in ThoughtQuantizerHead, which learned nothing without it.
            return 3 * self.encoder(F.layer_norm(hidden.float(), hidden.shape[-1:]))

    def quantize(self, z: Tensor) -> Tensor:
        """Exactly 0 or 1 going forward and sigmoid gradients going back, or soft bits while training with ``tau``."""
        if self.training and self.tau is not None:
            return (z / self.tau).sigmoid()
        p = z.sigmoid()
        return (z > 0).to(z.dtype) + (p - p.detach())

    def pack(self, bits: Tensor) -> Tensor:
        """(..., 64) bits -> (...) int64; bit i of the code is bits[..., i]."""
        low, high = (bits > 0.5).long().unflatten(-1, (-1, 2)).unbind(-1)
        return self.codec.pack_int64(low + 2 * high)

    def unpack(self, codes: Tensor) -> Tensor:
        """(...) int64 -> (..., 64) float bits."""
        return ((codes[..., None] >> torch.arange(BITS, device=codes.device)) & 1).float()

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """(..., d_hidden) -> rotary vectors (..., d), int64 codes (...), and bits and their logits (..., 64) for the losses."""
        z = self.logits(hidden)
        if self.fused and (self.tau is None or not self.training):
            codes, bits = fused_ste_bitpack(z)
            return fused_int64_rope_embed(codes, self.codec, bits), codes, bits, z
        bits = self.quantize(z)
        return self.codec.encode_bits(bits), self.pack(bits), bits, z

    def read_back(self, bits: Tensor) -> Tensor:
        """(..., registers * 64) -> (..., tokens, V) word logits."""
        return 20 * F.normalize(self.rosetta(2 * bits.float() - 1), dim=-1) @ self.words.mT

    def rosetta_loss(self, bits: Tensor, target: Tensor) -> Tensor:
        """Cross-entropy of the step's words (..., tokens), given as rows of ``words``; -100 is ignored."""
        if not self.training or self.rosetta is None:
            raise RuntimeError("the Rosetta head exists only for training")
        return F.cross_entropy(self.read_back(bits).flatten(0, -2), target.flatten(), ignore_index=-100)
