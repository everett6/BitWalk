"""Two planes of hidden thoughts: one macro int64 for the rooms to cross, then one micro int64 per room.

Layer 0 (macro) is made while the LLM can still see the question. Layer 1 (micro) sees the map and the macro thought, but no
question. The written answer starts from a fresh context that holds only the int64 thoughts: the thought tokens themselves have
looked at the map, and their cached states would pass more than 64 bits on.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import DynamicCache

from .bridge import BitWalkSoftTokenBridge
from .codec import RoPEBitWalkCodec
from .latent_tree import ThoughtQuantizerHead

MAX_ROOMS, MAX_MOVES = 9, 16
MAX_CHAIN = 48  # thoughts of the flat chain, which says itself when it is done
MACRO_USED, MICRO_USED, CELL_USED = 18, 19, 23  # symbols that carry something; the rest of the 32 stay 0


def base4(value: int, digits: int) -> list[int]:
    return [value >> 2 * i & 3 for i in range(digits)]


def number(symbols: list[int]) -> int:
    return sum(s << 2 * i for i, s in enumerate(symbols))


def macro_symbols(hops: list[int], start: int, goal: int) -> list[int]:
    """1 to 8 room-to-room directions, their number, and the start and goal cell (0..255)."""
    return hops + [0] * (8 - len(hops)) + base4(len(hops) - 1, 2) + base4(start, 4) + base4(goal, 4) + [0] * (32 - MACRO_USED)


def micro_symbols(moves: list[int], last: bool = False, cell: int = 0) -> list[int]:
    """1 to 16 moves, their number, whether the walk ends here (only the flat chain needs that), and the cell it reaches (0..255)."""
    return moves + [0] * (MAX_MOVES - len(moves)) + base4(len(moves) - 1, 2) + [int(last)] + base4(cell, 4) + [0] * (32 - CELL_USED)


class Stacked25DReasoner(nn.Module):
    """``flat=True`` is the same thinker with one plane: a plain chain of micro thoughts that keeps seeing the question."""

    def __init__(self, embedding: Tensor, flat: bool = False, d: int = 256, cells: bool = False):
        super().__init__()
        d_llm = embedding.shape[1]
        self.flat, self.used = flat, CELL_USED if cells else MICRO_USED
        self.codec = RoPEBitWalkCodec(d, 32)
        self.micro = ThoughtQuantizerHead(d_llm, 32, 1.0)
        self.up = BitWalkSoftTokenBridge(d, embedding)  # finished micro plane -> token in the main stream
        if not flat:
            self.macro = ThoughtQuantizerHead(d_llm, 32, 1.0)
            self.bridge = BitWalkSoftTokenBridge(d, embedding)
            self.down = BitWalkSoftTokenBridge(d_llm + d + MAX_ROOMS, embedding)  # (h_llm, v_macro, which room)
        self.to(embedding.device)

    @staticmethod
    def read(core: nn.Module, x: Tensor, cache: DynamicCache, hidden: list[tuple[int, int]]) -> Tensor:
        """Runs embeddings (B, n, d_llm) after the cache; the ``hidden`` spans of earlier tokens cannot be seen."""
        past, n = cache.get_seq_length(), x.shape[1]
        mask = x.new_full((n, past + n), -torch.inf).triu(past + 1)
        for a, b in hidden:
            mask[:, a:b] = -torch.inf
        mask = mask[None, None].expand(len(x), 1, -1, -1)
        return core.model(inputs_embeds=x, past_key_values=cache, attention_mask=mask, use_cache=True).last_hidden_state

    def _down(self, h: Tensor, v_macro: Tensor, rooms: Tensor) -> Tensor:
        """(B, d_llm), (B, d), (R,) -> (B, R, d_llm)"""
        which = F.one_hot(rooms, MAX_ROOMS).float().expand(len(h), -1, -1)
        both = torch.cat([F.normalize(h.float(), dim=-1), v_macro], -1)[:, None].expand(-1, len(rooms), -1)
        return self.down(torch.cat([both, which], -1).flatten(0, 1)).view(len(h), len(rooms), -1)

    def _hidden(self, prompt: Tensor, question: int) -> list[tuple[int, int]]:
        """What the thoughts after the first one may not see."""
        return [] if self.flat else [(prompt.shape[1] - question, prompt.shape[1])]

    @staticmethod
    def recall(core: nn.Module, thoughts: Tensor) -> DynamicCache:
        """Fresh context with nothing but the thoughts (B, n, d_llm), for the written answer."""
        cache = DynamicCache()
        core.model(inputs_embeds=thoughts, past_key_values=cache, use_cache=True)
        return cache

    def learn(self, core: nn.Module, prompt: Tensor, question: int, macro: Tensor, micro: Tensor) -> tuple[Tensor, DynamicCache]:
        """Teacher forcing: symbols (B, 32) and (B, R, 32) of the true route -> loss of all thoughts, and the context for the answer."""
        embed, cache = core.get_input_embeddings(), DynamicCache()
        kind = embed.weight.dtype
        no_question = self._hidden(prompt, question)
        h = core.model(input_ids=prompt, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        ups = self.up(self.codec.encode(self.codec.pack_int64(micro)).flatten(0, 1)).view(*micro.shape[:2], -1).to(kind)
        if self.flat:
            later = self.read(core, ups, cache, no_question)
            states, loss, thoughts = torch.cat([h[:, None], later[:, :-1]], 1), 0.0, ups
        else:
            loss = F.cross_entropy(self.macro.logits(h)[:, :MACRO_USED].flatten(0, 1), macro[:, :MACRO_USED].flatten())
            v = self.codec.encode(self.codec.pack_int64(macro))
            top = self.bridge(v).to(kind)
            thoughts = torch.cat([top, ups], 1)
            h = self.read(core, top, cache, no_question)[:, -1]
            downs = self._down(h, v, torch.arange(micro.shape[1], device=v.device)).to(kind)
            states = self.read(core, torch.stack([downs, ups], 2).flatten(1, 2), cache, no_question)[:, ::2]
        logits = self.micro.logits(states)[:, :, : self.used]
        return loss + F.cross_entropy(logits.flatten(0, 2), micro[:, :, : self.used].flatten()), self.recall(core, thoughts)

    @torch.no_grad()
    def think(self, core: nn.Module, prompt: Tensor, question: int, macro: Tensor | None = None) -> tuple[Tensor | None, Tensor, DynamicCache]:
        """Its own thoughts for one prompt (1, L): the macro int64 (1,), the micro int64s (R,), and the context for the answer.

        ``macro`` replaces the macro thought, as a check that the lower plane depends on it.
        """
        kind, cache, made, thoughts = core.get_input_embeddings().weight.dtype, DynamicCache(), [], []
        no_question = self._hidden(prompt, question)
        h = core.model(input_ids=prompt, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        rooms = MAX_CHAIN
        if not self.flat:
            macro = self.codec.pack_int64(self.macro.logits(h).argmax(-1)) if macro is None else macro
            symbols, v = self.codec.unpack_int64(macro)[0].tolist(), self.codec.encode(macro)
            rooms = min(number(symbols[8:10]) + 2, MAX_ROOMS)
            thoughts.append(self.bridge(v).to(kind))
            h = top = self.read(core, thoughts[-1], cache, no_question)[:, -1]
        for room in range(rooms):
            if not self.flat:
                h = self.read(core, self._down(top, v, torch.tensor([room], device=v.device)).to(kind), cache, no_question)[:, -1]
            made.append(self.codec.pack_int64(self.micro.logits(h).argmax(-1)))
            thoughts.append(self.up(self.codec.encode(made[-1])).to(kind))
            h = self.read(core, thoughts[-1], cache, no_question)[:, -1]
            if self.flat and self.codec.unpack_int64(made[-1])[0, MICRO_USED - 1]:
                break
        return macro, torch.cat(made), self.recall(core, torch.cat(thoughts, 1))
