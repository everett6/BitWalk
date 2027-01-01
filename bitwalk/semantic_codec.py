"""English or maths -> N int64 codes that hold the meaning -> soft tokens from which an LLM writes the meaning out again."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .fsq_language import LearnedBitWalkFSQ, RunningNorm
from .thinking_core import Attention, BitWalkThinkingCore, Block, DecodeBridge, EncodeBridge, State


def soft_decorrelation_loss(logits: Tensor) -> Tensor:
    """(..., R, 64) logits -> balance + off-diagonal correlation penalty across all R*64 bits (zero logit-shrinkage)."""
    z = logits.float().flatten(1)
    # Use temperature-free tanh(z/2) so gradients penalize correlation without forcing logits toward 0.
    x = torch.tanh(z * 0.5)
    mean = x.mean(0)
    centered = x - mean
    n, d = centered.shape
    cov = (centered.mT @ centered) / max(n, 1)
    var = cov.diagonal().clamp(min=1e-6)
    corr = cov / (var[:, None] * var[None, :]).sqrt()
    off = corr.square().sum() - corr.diagonal().square().sum()
    return mean.square().mean() + off / max(d * (d - 1), 1)


def code_align_loss(logits_a: Tensor, logits_b: Tensor, temp: float = 0.2) -> Tensor:
    """Align view A's codes to canonical view B (stop-grad on B) with scale-invariant InfoNCE + cosine."""
    ua = F.normalize(logits_a.float().flatten(1), dim=-1)
    ub = F.normalize(logits_b.float().detach().flatten(1), dim=-1)
    sim = (ua @ ub.mT) / temp
    target = torch.arange(len(sim), device=sim.device)
    nce = F.cross_entropy(sim, target)
    cos = (1 - (ua * ub).sum(-1)).mean()
    return cos + 0.25 * nce


class HiddenEncodeBridge(nn.Module):
    """Reads only frozen LLM hidden states (optionally a learned mix of layers) with no raw-word shortcut."""

    def __init__(self, d_llm: int, d: int, registers: int, heads: int, n_layers: int = 1):
        super().__init__()
        self.n_layers = n_layers
        self.layer_mix = nn.Parameter(torch.zeros(n_layers)) if n_layers > 1 else None
        self.norm_last = RunningNorm(d_llm)
        self.norm_seq = RunningNorm(d_llm)
        self.start = nn.Sequential(nn.Linear(d_llm, registers * d), nn.Unflatten(-1, (1, registers, d)))
        self.proj = nn.Linear(d_llm, d)
        self.mix = Block(d, heads, cross=False)
        self.look_norm = nn.LayerNorm(d)
        self.look = Attention(d, heads)

    def _pool_layers(self, hidden: Tensor) -> Tensor:
        if self.layer_mix is None:
            return hidden
        if hidden.ndim != 4:
            raise ValueError(f"Expected (n, K, L, d_llm) hidden states for n_layers={self.n_layers}, got {tuple(hidden.shape)}")
        w = self.layer_mix.softmax(0).to(hidden.dtype)
        return (hidden * w[None, :, None, None]).sum(1)

    def forward(self, hidden: Tensor, _words: Tensor | None, mask: Tensor) -> tuple[Tensor, Tensor]:
        h = self._pool_layers(hidden).float()
        # Mean-pool over valid tokens gives a stable start seed independent of left-padding and last-token quirks.
        m = mask.float()[..., None]
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        start = self.start(self.norm_last(pooled))
        facts = self.proj(self.norm_seq(h, mask))
        # Bidirectional attention over valid tokens only, keeping left-padding completely invisible.
        valid_2d = mask[:, None].bool() & mask[:, :, None].bool()
        facts = self.mix(facts[:, None], mask=valid_2d | torch.eye(facts.shape[1], dtype=torch.bool, device=facts.device)[None])[:, 0]
        return start + self.look(self.look_norm(start[:, 0]), facts, mask)[:, None], facts


class CrossDecodeBridge(nn.Module):
    """Jointly reads all ``registers`` code vectors and emits ``soft_tokens`` LLM-normed soft tokens."""

    def __init__(self, d_code: int, embedding: Tensor, registers: int, soft_tokens: int, d: int = 256, heads: int = 8):
        super().__init__()
        d_llm = embedding.shape[1]
        self.in_proj = nn.Linear(d_code, d)
        self.pos = nn.Parameter(torch.randn(1, registers, d) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, soft_tokens, d) * 0.02)
        self.block = Block(d, heads, cross=True)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, d_llm))
        self.register_buffer("target_norm", embedding.detach().float().norm(dim=-1).mean())

    def forward(self, v: Tensor) -> Tensor:
        """Code vectors (n, R, d_code) -> soft tokens (n, soft_tokens, d_llm)."""
        mem = self.in_proj(v.float()) + self.pos
        q = self.queries.expand(len(v), -1, -1)[:, None]
        h = self.block(q, mem)[:, 0]
        return F.normalize(self.out(h), dim=-1) * self.target_norm


class SemanticCodec(nn.Module):
    """``encode`` reads one pass of a frozen LLM over the text, ``decode`` gives the LLM soft tokens for the codes.

    A code is one unit of meaning, not one word: every register looks at the whole text. ``snap=False`` keeps ``registers``
    free vectors instead of int64 codes. The returned ``State`` has one path, so a ``BitWalkThinkingCore`` with as many
    registers can start from it. ``words`` (V, d_llm) are the embeddings of the words in use, see ``Contrast``.

    Optional ablation flags (defaults preserve the original architecture):
    - ``use_words=False``: drop the raw-word/Contrast/Conv1d shortcut and read only frozen LLM states.
    - ``n_layers>1``: learn a softmax mix over ``n_layers`` frozen LLM layers (only with ``use_words=False``).
    - ``soft_tokens``: decouple decoder soft-token count from ``registers`` with a cross-register decoder.
    """

    def __init__(self, embedding: Tensor, registers: int = 4, d: int = 256, heads: int = 8, layers: int = 2, snap: bool = True,
                 words: Tensor | None = None, d_code: int = 256, use_words: bool = True, n_layers: int = 1,
                 soft_tokens: int | None = None):  # fmt: skip
        super().__init__()
        self.snap = snap
        self.use_words = use_words
        self.n_layers = n_layers
        if use_words:
            self.read = EncodeBridge(embedding.shape[1], d, registers, heads, words=words)
        else:
            self.read = HiddenEncodeBridge(embedding.shape[1], d, registers, heads, n_layers=n_layers)
        self.layers = nn.ModuleList([Block(d, heads, cross=True) for _ in range(layers)])
        self.fsq = LearnedBitWalkFSQ(d, d_code) if snap else None
        self.free = None if snap else nn.Linear(d, d_code)
        if soft_tokens is None:
            self.write = DecodeBridge(d_code, embedding)
        else:
            self.write = CrossDecodeBridge(d_code, embedding, registers, soft_tokens, d=d, heads=heads)
        self.to(embedding.device)

    snapped = BitWalkThinkingCore.snapped

    def encode(self, hidden: Tensor, words: Tensor | None, mask: Tensor) -> State:
        """Last-layer states (or (n, K, L, d_llm) if n_layers>1) and input embeddings, padded on the left -> codes (n, 1, N)."""
        x, facts = self.read(hidden, words, mask)
        for layer in self.layers:
            x = layer(x, facts, mask)
        return self.snapped(x)

    def decode(self, v: Tensor) -> Tensor:
        """Code vectors (n, N, d_code) -> soft tokens (n, M, d_llm)."""
        return self.write(v)

    def vectors(self, codes: Tensor) -> Tensor:
        """Stored int64 codes (..., N) -> the same vectors that ``encode`` gave."""
        return self.fsq.codec.encode(codes)
