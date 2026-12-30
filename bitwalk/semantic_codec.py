"""English or maths -> N int64 codes that hold the meaning -> soft tokens from which an LLM writes the meaning out again."""

from __future__ import annotations

from torch import Tensor, nn

from .fsq_language import LearnedBitWalkFSQ
from .thinking_core import BitWalkThinkingCore, Block, DecodeBridge, EncodeBridge, State


class SemanticCodec(nn.Module):
    """``encode`` reads one pass of a frozen LLM over the text, ``decode`` gives the LLM one soft token per code.

    A code is one unit of meaning, not one word: every register looks at the whole text. ``snap=False`` keeps ``registers``
    free vectors instead of int64 codes. The returned ``State`` has one path, so a ``BitWalkThinkingCore`` with as many
    registers can start from it. ``words`` (V, d_llm) are the embeddings of the words in use, see ``Contrast``.
    """

    def __init__(self, embedding: Tensor, registers: int = 4, d: int = 256, heads: int = 8, layers: int = 2, snap: bool = True,
                 words: Tensor | None = None, d_code: int = 256):  # fmt: skip
        super().__init__()
        self.snap = snap
        self.read = EncodeBridge(embedding.shape[1], d, registers, heads, words=words)
        self.layers = nn.ModuleList([Block(d, heads, cross=True) for _ in range(layers)])
        self.fsq = LearnedBitWalkFSQ(d, d_code) if snap else None
        self.free = None if snap else nn.Linear(d, d_code)
        self.write = DecodeBridge(d_code, embedding)
        self.to(embedding.device)

    snapped = BitWalkThinkingCore.snapped

    def encode(self, hidden: Tensor, words: Tensor, mask: Tensor) -> State:
        """Last-layer states and input embeddings (n, L, d_llm), padded on the left -> codes (n, 1, N)."""
        x, facts = self.read(hidden, words, mask)
        for layer in self.layers:
            x = layer(x, facts, mask)
        return self.snapped(x)

    def decode(self, v: Tensor) -> Tensor:
        """Code vectors (n, N, d_code) -> soft tokens (n, N, d_llm)."""
        return self.write(v)

    def vectors(self, codes: Tensor) -> Tensor:
        """Stored int64 codes (..., N) -> the same vectors that ``encode`` gave."""
        return self.fsq.codec.encode(codes)
