"""Fused GPU kernels for the two bit operations of a thought: logits -> int64, and int64 -> rotary vector.

Each does in one launch what takes PyTorch many (packing alone is a loop over 32 symbols). Without CUDA or Triton both functions
run the plain PyTorch reference instead, with the same results and gradients.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from .codec import RoPEBitWalkCodec

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def available(x: Tensor) -> bool:
    return triton is not None and x.is_cuda and x.numel() > 0


if triton is not None:

    @triton.jit
    def _embed(codes, atoms, out, scale, D: tl.constexpr, T: tl.constexpr, D_BLOCK: tl.constexpr, T_BLOCK: tl.constexpr):
        row = tl.program_id(0)
        t, d = tl.arange(0, T_BLOCK), tl.arange(0, D_BLOCK)
        # Masking after the shift discards the copies of the sign bit.
        symbol = ((tl.load(codes + row) >> (2 * t).to(tl.int64)) & 3).to(tl.int32)
        atom = tl.load(atoms + (4 * t + symbol)[:, None] * D + d[None, :], mask=(t[:, None] < T) & (d[None, :] < D), other=0.0)
        tl.store(out + row * D + d, tl.sum(atom, axis=0) * scale, mask=d < D)

    @triton.jit
    def _embed_back(codes, atoms, grad, out, scale, D: tl.constexpr, T: tl.constexpr, D_BLOCK: tl.constexpr, T_BLOCK: tl.constexpr):
        row = tl.program_id(0)
        t, d = tl.arange(0, T_BLOCK), tl.arange(0, D_BLOCK)
        symbol = ((tl.load(codes + row) >> (2 * t).to(tl.int64)) & 3).to(tl.int32)
        g = tl.load(grad + row * D + d, mask=d < D, other=0.0)[None, :]
        base, mask = (atoms + (4 * t)[:, None] * D + d[None, :]), (t[:, None] < T) & (d[None, :] < D)
        here = tl.load(base + symbol[:, None] * D, mask=mask, other=0.0)
        # The vector is linear in each bit: its slope is the atom with the bit set minus the atom without it.
        low = tl.sum(g * (tl.load(base + (symbol ^ 1)[:, None] * D, mask=mask, other=0.0) - here), axis=1)
        high = tl.sum(g * (tl.load(base + (symbol ^ 2)[:, None] * D, mask=mask, other=0.0) - here), axis=1)
        tl.store(out + row * 2 * T + 2 * t, tl.where((symbol & 1) == 0, low, -low) * scale, mask=t < T)
        tl.store(out + row * 2 * T + 2 * t + 1, tl.where((symbol & 2) == 0, high, -high) * scale, mask=t < T)

    @triton.jit
    def _bitpack(z, bits, codes, N: tl.constexpr, N_BLOCK: tl.constexpr):
        row, i = tl.program_id(0), tl.arange(0, N_BLOCK)
        on = tl.load(z + row * N + i, mask=i < N, other=0.0) > 0
        tl.store(bits + row * N + i, on.to(tl.float32), mask=i < N)
        # Every bit has its own place, so adding is the same as OR, also for the sign bit.
        tl.store(codes + row, tl.sum(on.to(tl.int64) << i.to(tl.int64), axis=0))

    @triton.jit
    def _bitpack_back(z, grad, out, sharp, N: tl.constexpr, N_BLOCK: tl.constexpr):
        row, i = tl.program_id(0), tl.arange(0, N_BLOCK)
        at, mask = row * N + i, i < N
        p = tl.sigmoid(tl.load(z + at, mask=mask, other=0.0) * sharp)
        tl.store(out + at, tl.load(grad + at, mask=mask, other=0.0) * p * (1 - p) * sharp, mask=mask)


def _sizes(**sizes: int) -> dict[str, int]:
    return sizes | {f"{k}_BLOCK": triton.next_power_of_2(v) for k, v in sizes.items()}


class _Embed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, codes: Tensor, bits: Tensor | None, atoms: Tensor) -> Tensor:
        steps, _, d = atoms.shape
        codes = codes.contiguous()
        ctx.save_for_backward(codes, atoms)
        out = torch.empty((*codes.shape, d), device=codes.device)
        _embed[(codes.numel(),)](codes, atoms, out, 1 / math.sqrt(steps), **_sizes(D=d, T=steps))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):
        codes, atoms = ctx.saved_tensors
        steps, _, d = atoms.shape
        out = torch.empty((*codes.shape, 2 * steps), device=codes.device)
        _embed_back[(codes.numel(),)](codes, atoms, grad.float().contiguous(), out, 1 / math.sqrt(steps), **_sizes(D=d, T=steps))
        return None, out, None


class _Bitpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: Tensor, tau: float) -> tuple[Tensor, Tensor]:
        z = z.contiguous()
        ctx.save_for_backward(z)
        ctx.sharp = 1 / tau
        bits, codes = torch.empty_like(z), torch.empty(z.shape[:-1], dtype=torch.int64, device=z.device)
        _bitpack[(codes.numel(),)](z, bits, codes, **_sizes(N=z.shape[-1]))
        ctx.mark_non_differentiable(codes)
        return codes, bits

    @staticmethod
    @once_differentiable
    def backward(ctx, _, grad: Tensor):
        (z,) = ctx.saved_tensors
        out = torch.empty_like(z)
        _bitpack_back[(z.numel() // z.shape[-1],)](z, grad.contiguous(), out, ctx.sharp, **_sizes(N=z.shape[-1]))
        return out, None


def fused_int64_rope_embed(codes: Tensor, codec: RoPEBitWalkCodec, bits: Tensor | None = None) -> Tensor:
    """(...) int64 -> (..., d), the same as ``codec.encode(codes)``.

    An int64 has no gradient. Give the hard ``bits`` (..., 2T) the codes were packed from and they get the gradient of
    ``codec.encode_bits(bits)``. The kernel reads the codec's table of rotated basis vectors, so no angle is computed twice.
    """
    if available(codes) and not codec.halt:
        return _Embed.apply(codes, bits, codec.atoms)
    return codec.encode(codes) if bits is None else codec.encode_bits(bits)


def fused_ste_bitpack(z: Tensor, tau: float = 1.0) -> tuple[Tensor, Tensor]:
    """Logits (..., N <= 64) -> int64 codes (...) and hard bits (..., N) whose gradient is that of sigmoid(z / tau)."""
    if z.shape[-1] > 64:
        raise ValueError("an int64 holds at most 64 bits")
    z = z.float()
    if available(z):
        return _Bitpack.apply(z, tau)
    p, on = (z / tau).sigmoid(), z > 0
    codes = (on.long() << torch.arange(z.shape[-1], device=z.device)).sum(-1)
    return codes, on.to(z.dtype) + (p - p.detach())
