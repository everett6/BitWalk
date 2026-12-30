"""Hidden thoughts the LLM makes itself, as one path or as a small tree search. Nothing outside the network checks them."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bridge import BitWalkSoftTokenBridge
from .codec import RoPEBitWalkCodec
from .swarm import SubtractiveMatrixGrader


class LatentValueHead(nn.Module):
    """Logit that a thought ends in the right answer."""

    def __init__(self, d: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, v: Tensor) -> Tensor:
        return self.net(v).squeeze(-1)


class ThoughtQuantizerHead(nn.Module):
    """Hidden state -> two-bit symbols, hard going forward and soft going back (straight-through).

    Several samples are drawn with Gumbel noise. A single one is the best choice, without noise.
    """

    def __init__(self, d_llm: int, steps: int, temperature: float):
        super().__init__()
        self.steps, self.temperature = steps, temperature
        self.out = nn.Linear(d_llm, 4 * steps)

    def logits(self, hidden: Tensor) -> Tensor:
        """(..., d_llm) -> (..., T, 4)"""
        # Normalised and tripled so that the choices outweigh the noise from the start; without it nothing was learned.
        return 3 * self.out(F.layer_norm(hidden.float(), hidden.shape[-1:])).unflatten(-1, (self.steps, 4))

    def forward(self, hidden: Tensor, samples: int, greedy_first: bool = False) -> tuple[Tensor, Tensor]:
        """(n, d_llm) -> one-hot symbols (n, samples, T, 4) and the mean entropy."""
        logits = self.logits(hidden)
        logp = logits.log_softmax(-1)
        many = logits[:, None].expand(-1, samples, -1, -1)
        if samples == 1:
            soft = many.softmax(-1)
            hard = F.one_hot(many.argmax(-1), 4).to(logits.dtype) + soft - soft.detach()
        else:
            # The temperature of gumbel_softmax only shapes gradients; dividing the logits is what tames the draws.
            hard = F.gumbel_softmax(many / self.temperature if greedy_first else many, self.temperature, hard=True)
            if greedy_first:
                hard = torch.cat([F.one_hot(many[:, :1].argmax(-1), 4).to(hard.dtype), hard[:, 1:]], 1)
        return hard, -(logp.exp() * logp).sum(-1).mean()


class Thoughts(NamedTuple):
    cache: object  # holds the prompt and the thoughts of every beam
    hidden: Tensor  # (n * width, 1, d_llm), the state that predicts the next token
    width: int
    values: Tensor  # (n, width, ticks) value logits along each surviving path; no ticks without branching
    entropy: Tensor
    seen: Tensor  # (n * width, cached length), 0 where later tokens may not look
    paths: Tensor  # (n, width, ticks) int64 thoughts along each surviving path; no ticks for free vectors


class BitWalkTreeReasoner(nn.Module):
    """Per tick: draw ``branches`` thoughts, score them as value - alpha * likeness to rejected ones, keep ``width``.

    ``branches=1`` is a single path. ``quantize=False`` feeds back free vectors instead of int64 codes (Coconut).
    ``greedy_first=True`` searches around a trained single path: the first draw of every beam is the noise-free thought,
    and likeness to rejected thoughts is judged by ``SubtractiveMatrixGrader``, which protects the surviving ones.
    """

    def __init__(self, embedding: Tensor, ticks: int = 4, branches: int = 8, width: int = 2, quantize: bool = True,
                 d: int = 256, steps: int = 16, temperature: float = 0.8, alpha: float = 0.5, greedy_first: bool = False):  # fmt: skip
        super().__init__()
        if branches > 1 and not quantize:
            raise ValueError("only int64 thoughts can branch")
        if branches % width:
            raise ValueError("branches must be a multiple of width")
        self.ticks, self.branches, self.width, self.alpha = ticks, branches, width, alpha
        self.greedy_first = greedy_first
        self.codec = RoPEBitWalkCodec(d, steps) if quantize else None
        self.head = ThoughtQuantizerHead(embedding.shape[1], steps, temperature) if quantize else nn.Linear(embedding.shape[1], d)
        self.value = LatentValueHead(d)
        self.bridge = BitWalkSoftTokenBridge(d, embedding)
        self.to(embedding.device)

    def _candidates(self, hidden: Tensor, samples: int) -> tuple[Tensor, Tensor | None, Tensor]:
        """Vectors (n, samples, d), their int64 codes and the entropy."""
        if self.codec is None:
            return self.head(hidden.float())[:, None], None, hidden.new_zeros(())
        hard, entropy = self.head(hidden, samples, self.greedy_first)
        v = hard.flatten(-2) @ self.codec.atoms.flatten(0, 1) / self.codec.steps**0.5
        return v, self.codec.pack_int64(hard.argmax(-1)), entropy

    def think(self, lm: nn.Module, prompt: Tensor, ticks: int | None = None, pick_at_random: bool = False,
              hide: int = 0, keep_greedy: bool = False) -> Thoughts:  # fmt: skip
        """Thinks after ``prompt`` (n, L), whose rows must have equal length.

        The last ``hide`` prompt tokens can be seen only while the first thought is made, so what they say must
        travel through the thoughts. ``keep_greedy`` never drops the path of first draws.
        """
        ticks = self.ticks if ticks is None else ticks
        n, width, first = len(prompt), 1, torch.arange(len(prompt), device=prompt.device)[:, None]
        out = lm.model(input_ids=prompt, use_cache=True)
        cache, hidden = out.past_key_values, out.last_hidden_state[:, -1:]
        seen_by_all = torch.ones_like(prompt)
        if ticks and hide:
            seen_by_all[:, -hide:] = 0
        kept, rejected, values, paths, entropy = None, [], [], [], hidden.new_zeros(()).float()
        for tick in range(ticks):
            each = self.branches // width
            v, codes, h = self._candidates(hidden[:, 0], each)
            entropy = entropy + h
            v = v.reshape(n, width * each, -1)
            if self.branches > 1:
                codes, seen = codes.view(n, -1), v.detach()
                value = self.value(seen)
                score = torch.rand_like(value) if pick_at_random else value.detach()
                if rejected and not pick_at_random:
                    bad = torch.cat(rejected, 1)
                    if self.greedy_first:
                        like = torch.stack([SubtractiveMatrixGrader(*x[:2]).penalty(x[2]) for x in zip(kept, bad, seen)])
                    else:
                        like = (seen @ bad.mT).amax(-1).clamp(min=0)
                    score = score - self.alpha * like
                beam = torch.arange(width * each, device=v.device) // each
                twin = (codes[:, :, None] == codes[:, None]) & (beam[:, None] == beam)
                score = score - 1e4 * twin.tril(-1).any(-1)  # a second copy of a thought explores nothing
                if keep_greedy:
                    score[:, 0] = torch.inf
                order = score.argsort(-1, descending=True)
                keep = order[:, : self.width]
                rejected.append(seen[first, order[:, self.width :]])
                rows = (first * width + keep // each).flatten()
                cache.reorder_cache(rows)
                values, paths = ([x[first, keep // each] for x in xs] for xs in (values, paths))  # follow the survivors
                v, codes, width = v[first, keep], codes[first, keep], self.width
                values.append(value[first, keep])
                kept = v.detach()
            if codes is not None:
                paths.append(codes.view(n, width))
            soft = self.bridge(v.reshape(n * width, -1)).to(hidden.dtype)
            out = lm.model(
                inputs_embeds=soft, past_key_values=cache, use_cache=True,
                attention_mask=F.pad(seen_by_all, (0, tick + 1), value=1).repeat_interleave(width, 0),
            )  # fmt: skip
            cache, hidden = out.past_key_values, out.last_hidden_state[:, -1:]
        stack = lambda x: torch.stack(x, -1) if x else hidden.new_zeros(n, width, 0)  # noqa: E731
        mask = F.pad(seen_by_all, (0, ticks), value=1).repeat_interleave(width, 0)
        return Thoughts(cache, hidden, width, stack(values), entropy, mask, stack(paths))
