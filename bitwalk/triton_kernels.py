"""Fused GPU kernels: the two bit operations of a thought (logits -> int64, int64 -> rotary vector) and the Boxoban rules.

Each does in one launch what takes PyTorch many launches. Without CUDA or Triton the callers run the
plain PyTorch reference instead, with the same results and gradients.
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


    @triton.jit
    def _has(low, high, cell):
        return ((tl.where(cell < 50, low, high) >> (cell % 50)) & 1) != 0

    @triton.jit
    def _play(walls, goals, boxes, player, cost, symbols, length, moved, best, each, total, T: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        real, level = row < total, row // each
        wall0, wall1 = tl.load(walls + 2 * level, mask=real, other=0), tl.load(walls + 2 * level + 1, mask=real, other=0)
        goal0, goal1 = tl.load(goals + 2 * level, mask=real, other=0), tl.load(goals + 2 * level + 1, mask=real, other=0)
        box0, box1 = tl.load(boxes + 2 * level, mask=real, other=0), tl.load(boxes + 2 * level + 1, mask=real, other=0)
        pos, none = tl.load(player + level, mask=real, other=0), tl.zeros([BLOCK], dtype=tl.int64)
        one, used = none + 1, none + 999
        price, top = tl.zeros([BLOCK], dtype=tl.float32), tl.full([BLOCK], -1e4, dtype=tl.float32)
        for cell in range(100):
            here = tl.load(cost + level * 100 + cell, mask=real, other=0.0)
            price += tl.where(_has(box0, box1, none + cell), here, 0.0)
        for t in range(T):
            move = tl.load(symbols + row * T + t, mask=real, other=0)
            step = tl.where(move == 0, none - 10, tl.where(move == 1, none + 10, tl.where(move == 2, none - 1, one)))
            ahead = pos + step
            beyond = tl.minimum(tl.maximum(ahead + step, none), none + 99)
            push = _has(box0, box1, ahead)
            stuck = push & (_has(wall0, wall1, beyond) | _has(box0, box1, beyond))
            ok = (~_has(wall0, wall1, ahead)) & (~stuck) & (used == 999)
            shove = push & ok
            box0 ^= tl.where(shove & (ahead < 50), one << (ahead % 50), none) ^ tl.where(shove & (beyond < 50), one << (beyond % 50), none)
            box1 ^= tl.where(shove & (ahead >= 50), one << (ahead % 50), none) ^ tl.where(shove & (beyond >= 50), one << (beyond % 50), none)
            pos = tl.where(ok, ahead, pos)
            used = tl.where((used == 999) & (((box0 & ~goal0) | (box1 & ~goal1)) == 0), none + t + 1, used)
            # Whole numbers, so adding only what a push changes gives exactly the full sum.
            price += tl.load(cost + level * 100 + beyond, mask=real & shove, other=0.0) - tl.load(cost + level * 100 + ahead, mask=real & shove, other=0.0)
            top = tl.maximum(top, -price)
            tl.store(moved + row * T + t, ok.to(tl.uint8), mask=real)
        tl.store(length + row, used, mask=real)
        tl.store(best + row, top, mask=real)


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


def fused_play(walls: Tensor, goals: Tensor, boxes: Tensor, player: Tensor, cost: Tensor, symbols: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The loop of ``boxoban.play`` in one launch: boards (B, 100) as two int64 each, walks (B, N, T) -> length, moved, best."""
    b, n, steps = symbols.shape
    half = torch.arange(50, device=symbols.device)
    pack = lambda x: (x.unflatten(-1, (2, 50)).long() << half).sum(-1)  # noqa: E731
    length = torch.empty((b, n), dtype=torch.int64, device=symbols.device)
    best, moved = torch.empty((b, n), device=symbols.device), torch.empty((b, n, steps), dtype=torch.uint8, device=symbols.device)
    boards = [pack(x) for x in (walls, goals, boxes)]
    _play[(triton.cdiv(b * n, 128),)](*boards, player.long().contiguous(), cost.contiguous(), symbols.long().contiguous(), length, moved, best, n, b * n, T=steps, BLOCK=128)
    return length, moved.bool(), best
