"""Module 1 and 2: packed 2-bit walks, their RoPE superposition codec, and the 2.5D plane connector."""

from __future__ import annotations

import ast
import math

import torch
from torch import Tensor, nn

DOWN, UP, NEXT, COMMIT = range(4)
HALT = 3  # in codecs with ``halt=True``

CODEBOOKS: dict[str, tuple[str, str, str, str]] = {
    "AST": ("DOWN", "UP", "NEXT", "COMMIT"),
    "KERNEL": ("TILE_SPLIT", "MEM_STAGE", "WARP_FUSE", "SYNC_VEC"),
    "GRID": ("FORWARD", "TURN_LEFT", "TURN_RIGHT", "ANCHOR"),
    "PROGRAM": ("ENTER_LOOP", "ENTER_BRANCH", "POP_SCOPE", "COMMIT_OP"),
}


class RoPEBitWalkCodec(nn.Module):
    """Packs up to 32 two-bit moves into an int64 and embeds them as a sum of rotated basis vectors.

    ``v(w) = 1/sqrt(T) * sum_t R_t u_{c_t}`` and ``c_t = argmax_c <R_t^T v, u_c>``.

    Modes:
        exact: evenly spaced frequencies ``pi (k + 1/2) / K`` with ``K = d / 2`` and basis vectors that
            are themselves rotations by ``c * T`` steps. Every (step, symbol) pair is then a distinct
            rotation offset with zero cross-talk, so decoding is lossless if ``4T <= d``. Offsets that
            differ by ``d`` are exact negatives; if T divides d they are the same step, so ``4T <= 2d`` works.
        theta: the original design, ``theta ** (-2k / d)`` with a random orthonormal basis. Neighbouring
            steps overlap heavily, so argmax decoding is lossy. Kept for comparison.

    With ``halt=True`` walks have up to ``steps`` moves: symbol 3 ends the walk, later steps are left out of the sum, and
    the code is scaled by the steps in use, ``1/sqrt(t_stop + 1)``. It keeps unit length, so short walks get stronger steps.
    """

    def __init__(self, d: int = 256, steps: int = 32, mode: str = "exact", theta: float = 50.0, halt: bool = False):
        super().__init__()
        if d % 2 or not 1 <= steps <= 32:
            raise ValueError("d must be even and steps must be in 1..32")
        if mode not in ("exact", "theta"):
            raise ValueError(f"unknown mode {mode!r}")
        if halt and mode != "exact":
            raise ValueError("halt needs exact mode")
        if mode == "exact" and 4 * steps > (d if d % steps else 2 * d):
            raise ValueError(f"exact mode needs 4 * steps <= d (2 * d if steps divides d), got steps={steps}, d={d}")
        self.d, self.steps, self.mode, self.theta, self.halt = d, steps, mode, theta, halt
        half = d // 2
        k = torch.arange(half, dtype=torch.float64)
        if mode == "exact":
            omega = math.pi * (k + 0.5) / half
            phase = torch.arange(4, dtype=torch.float64)[:, None] * steps * omega
            basis = torch.stack([phase.cos(), phase.sin()], -1).flatten(1) / math.sqrt(half)
        else:
            omega = theta ** (-2 * k / d)
            basis = nn.init.orthogonal_(torch.empty(4, d)).double()
        # Atoms are built in float64 once, so float32 encoding carries no accumulated phase error.
        angle = torch.arange(1, steps + 1, dtype=torch.float64)[:, None, None] * omega
        x, y = basis[:, 0::2], basis[:, 1::2]
        atoms = torch.stack([x * angle.cos() - y * angle.sin(), x * angle.sin() + y * angle.cos()], -1)
        self.register_buffer("shifts", torch.arange(0, 2 * steps, 2, dtype=torch.int64))
        self.register_buffer("omega", omega.float())
        self.register_buffer("basis", basis.float())
        self.register_buffer("atoms", atoms.flatten(2).float())  # (T, 4, d): R_t u_c

    def pack_int64(self, symbols: Tensor) -> Tensor:
        """(..., T) symbols in 0..3 -> (...) int64. Every step has its own bits, so the sum is the OR, also for the sign bit."""
        return (symbols.to(torch.int64) << self.shifts).sum(-1)

    def unpack_int64(self, paths: Tensor) -> Tensor:
        """(...) int64 -> (..., T) symbols. Masking after the shift discards sign extension."""
        return ((paths.unsqueeze(-1) >> self.shifts) & 0b11).long()

    def encode(self, paths: Tensor, length: int | None = None) -> Tensor:
        """(...) int64 -> (..., d) float32. ``length`` encodes only the first moves (a path prefix)."""
        with torch.autocast(paths.device.type, enabled=False):
            symbols, used = self.unpack_int64(paths), self.steps
            onehot = nn.functional.one_hot(symbols, 4).to(self.atoms.dtype)
            if self.halt:
                active = ~after_halt(symbols)
                onehot = onehot * active[..., None]
                used = active.sum(-1, keepdim=True)
            if length is not None:
                onehot[..., length:, :] = 0
            return onehot.flatten(-2) @ self.atoms.flatten(0, 1) / used**0.5

    def encode_bits(self, bits: Tensor) -> Tensor:
        """(..., 2T) bits in [0, 1] -> (..., d), with gradients. Hard bits give exactly ``encode`` of the same int64.

        A bit between 0 and 1 gives the average of the two vectors, weighted by how likely it is to be 1.
        """
        with torch.autocast(bits.device.type, enabled=False):
            low, high = bits.float().unflatten(-1, (-1, 2)).unbind(-1)
            symbols, used = torch.stack([(1 - low) * (1 - high), low * (1 - high), (1 - low) * high, low * high], -1), self.steps
            if self.halt:
                active = ~after_halt((low > 0.5) + 2 * (high > 0.5))
                symbols = symbols * active[..., None]
                used = active.sum(-1, keepdim=True)
            return symbols.flatten(-2) @ self.atoms.flatten(0, 1) / used**0.5

    def scores(self, v: Tensor) -> Tensor:
        """(..., d) -> (..., T, 4) matched-filter scores <R_t^T v, u_c>."""
        with torch.autocast(v.device.type, enabled=False):
            return (v.float() @ self.atoms.flatten(0, 1).T).unflatten(-1, (self.steps, 4))

    def decode(self, v: Tensor) -> Tensor:
        """(..., d) -> (...) int64 path. With ``halt``, every step after the first HALT reads as HALT."""
        symbols = self.scores(v).argmax(-1)
        return self.pack_int64(symbols.masked_fill(after_halt(symbols), HALT) if self.halt else symbols)

    def decode_symbols_to_text(self, paths: Tensor, domain: str = "AST") -> list[str]:
        """Readable move names for a batch of packed paths."""
        names = CODEBOOKS[domain]
        return [" ".join(names[s] for s in row) for row in self.unpack_int64(paths.reshape(-1)).tolist()]

    def random_paths(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """Uniform random packed paths."""
        device = self.shifts.device
        return self.pack_int64(torch.randint(0, 4, (n, self.steps), device=device, generator=generator))

    def bitwise_mutate(self, paths: Tensor, rate: float = 0.05) -> Tensor:
        """XORs a non-zero 2-bit value into each step with probability ``rate``."""
        shape = (*paths.shape, self.steps)
        flips = torch.randint(1, 4, shape, device=paths.device)
        return paths ^ self.pack_int64(flips * (torch.rand(shape, device=paths.device) < rate))

    def bitwise_crossover(self, a: Tensor, b: Tensor) -> Tensor:
        """Two-point crossover: a random run of steps from ``a``, the rest from ``b``."""
        cuts = torch.randint(0, self.steps + 1, (*a.shape, 2), device=a.device).sort(-1).values
        t = torch.arange(self.steps, device=a.device)
        mask = self.pack_int64(((t >= cuts[..., :1]) & (t < cuts[..., 1:])) * 3)
        return (a & mask) | (b & ~mask)


def after_halt(symbols: Tensor) -> Tensor:
    """(..., T) -> (..., T) bool: steps that come after the first HALT."""
    stop = (symbols == HALT).int()
    return stop.cumsum(-1) - stop > 0


def validate_trace(symbols: Tensor, domain: str = "AST") -> Tensor:
    """(..., T) -> (...) bool. AST walks must never pop below the root and must close every block.

    The other domains define no rule here, so every 2-bit code is legal.
    """
    if domain != "AST":
        return torch.ones(symbols.shape[:-1], dtype=torch.bool, device=symbols.device)
    depth = ((symbols == DOWN).long() - (symbols == UP).long()).cumsum(-1)
    return (depth >= 0).all(-1) & (depth[..., -1] == 0)


def render_python(symbols: list[int]) -> str:
    """Renders an AST walk as Python source: block, dedent, ``pass`` sibling, or a leaf statement."""
    lines, depth = [], 0
    for s in symbols:
        if s == UP:
            depth -= 1
            continue
        lines.append("    " * depth + {DOWN: "if c:", NEXT: "pass", COMMIT: "x += 1"}[s])
        depth += s == DOWN
    return "\n".join(lines)


def parses_as_python(symbols: list[int]) -> bool:
    """True if the rendered walk is valid Python (for example, it has no empty blocks)."""
    try:
        ast.parse(render_python(symbols))
        return True
    except SyntaxError:
        return False


class Step0Router(nn.Linear):
    """Classifies the prompt state: 0 = one flat plane, 1 = refine with DOWN, 2 = abstract with UP."""

    def __init__(self, d_llm: int):
        super().__init__(d_llm, 3)


class Stacked25DConnector(nn.Module):
    """Links dense 2D walk planes with learned UP and DOWN maps, plus a stack for deeper recursion."""

    def __init__(self, d: int, d_llm: int):
        super().__init__()
        self.router = Step0Router(d_llm)
        self.down = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.up = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.stack: list[Tensor] = []

    def forward(self, h_prompt: Tensor, v: Tensor, route: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Returns router logits (B, 3) and the second-plane context (B, d), zero for flat walks.

        The argmax route is not differentiable: train the router on the logits, or pass ``route``.
        """
        logits = self.router(h_prompt.float())
        route = logits.argmax(-1) if route is None else route
        r = route.unsqueeze(-1)
        return logits, (r == 1) * self.down(v) + (r == 2) * self.up(v)

    def push(self, v: Tensor) -> Tensor:
        """Saves the current plane and returns the context of the plane below it."""
        self.stack.append(v)
        return self.down(v)

    def pop(self, v: Tensor) -> tuple[Tensor, Tensor]:
        """Leaves a sub-plane: returns the saved parent plane and the sub-plane's UP summary."""
        return self.stack.pop(), self.up(v)
