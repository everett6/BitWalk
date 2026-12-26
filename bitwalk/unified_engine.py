"""Plans longer than one int64: sketch between two anchors, refine and verify segment by segment, then condition an LLM."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bridge import BitWalkSoftTokenBridge
from .codec import RoPEBitWalkCodec, Stacked25DConnector
from .hypernet import ZeroBloatBitWalkHyperAdapter
from .swarm import SubtractiveMatrixGrader

PLANES = 4  # segments described by one sketch int64


class SketchBridgeArchitect:
    """Finds a verified plan from ``v_start`` to ``v_goal`` over a table of candidate states.

    ``refine_fn(a, b)`` proposes the moves from state ``a`` to state ``b`` or None; ``verifier_fn(a, moves, b)`` decides.
    States are row numbers of the table. ``anti`` holds the int64 codes of the failed segments of the last call.
    """

    def __init__(
        self,
        refine_fn: Callable[[int, int], list[int] | None],
        verifier_fn: Callable[[int, list[int], int], bool],
        samples: int = 64,
        attempts: int = 200,
        noise: float = 0.3,
        alpha: float = 1.0,
        tau: float = 0.5,
    ):
        self.refine_fn, self.verifier_fn = refine_fn, verifier_fn
        self.samples, self.attempts, self.noise, self.alpha, self.tau = samples, attempts, noise, alpha, tau
        self.anti: set[int] = set()

    def sketch(self, a: int, b: int, table: Tensor, points: int, failed: list[int], noise: float) -> list[int]:
        """The best of ``samples`` rough routes a -> wp_1 .. wp_points -> b.

        A route scores its weakest step of ``S(wp) = <goal, wp> - alpha * relu(<anti_perp, wp> - tau)``.
        """
        t = torch.arange(1, points + 1)[:, None] / (points + 1)
        line = torch.lerp(table[a], table[b], t)
        spread = noise * torch.randn(self.samples, points, table.shape[1]) * table.shape[1] ** -0.5
        picks = (F.normalize(line + spread, dim=-1) @ table.T).argmax(-1)
        grader = SubtractiveMatrixGrader(table[b : b + 1], table[failed], alpha=self.alpha, tau=self.tau)
        score = grader(table)[picks]
        ends = torch.stack([table[a] @ table[b], table[b] @ table[b]]).expand(self.samples, 2)
        weakest = torch.diff(torch.cat([ends[:, :1], score, ends[:, 1:]], 1)).amin(1)
        known = torch.tensor([p in (a, b) or a * len(table) + p in self.anti for p in picks[:, 0].tolist()])
        return picks[(weakest - 9 * known).argmax()].tolist()

    def solve(self, v_start: Tensor, v_goal: Tensor, table: Tensor) -> list[list[int]] | None:
        """Verified segments in order, or None after ``attempts`` refinements."""
        table = F.normalize(table.float(), dim=-1)
        here, goal = ((table @ F.normalize(v.float(), dim=-1)).argmax().item() for v in (v_start, v_goal))
        self.anti, failed, segments, reached = set(), [], [], [here]
        todo = [*self.sketch(here, goal, table, PLANES - 1, [], self.noise), goal]
        for _ in range(self.attempts):
            target = todo[0]
            code = here * len(table) + target
            moves = None if code in self.anti else self.refine_fn(here, target)
            if moves is not None and self.verifier_fn(here, moves, target):
                here = todo.pop(0)
                if here in reached:  # the plan came back to an earlier waypoint, so the loop is cut out
                    segments = segments[: reached.index(here)]
                    reached = reached[: reached.index(here) + 1]
                else:
                    segments.append(moves)
                    reached.append(here)
                if not todo:
                    return segments
                continue
            # Verified segments and later waypoints stay; only the way to the next waypoint is drawn again.
            self.anti.add(code)
            failed.append(target)
            # Too far or a dead end? Unknown, so half of the time go around the waypoint, else split the way to it.
            if len(todo) > 1 and torch.rand(()) < 0.5:
                todo.pop(0)
            wider = self.noise * min(2, 1 + len(failed) / 2)
            todo[:0] = self.sketch(here, todo[0], table, 1, [f for f in failed if f != todo[0]], wider)
        return None


def to_planes(moves: Sequence[int], size: int) -> list[list[int]]:
    """Cuts a plan of any length into planes of ``size`` symbols: up to size - 1 moves, one DOWN, then UPs."""
    cut = [list(moves[i : i + size - 1]) for i in range(0, max(1, len(moves)), size - 1)]
    return [c + [1] + [0] * (size - 1 - len(c)) for c in cut]


def from_planes(planes: Sequence[Sequence[int]]) -> list[int]:
    return [m for p in planes for m in p[: max(i for i, s in enumerate(p) if s)]]


def sketch_symbols(planes: Sequence[Sequence[int]]) -> list[int]:
    """The coarse layer above up to four planes: length (two base-4 digits) and most used move of each."""
    out = []
    for p in planes:
        moves = from_planes([p])
        out += [len(moves) // 4 % 4, len(moves) % 4, max(range(4), key=moves.count), 1]
    return out + [0] * (4 * PLANES - len(out))


class HybridTokenLatentRunner(nn.Module):
    """``[prompt] + [sketch token] + [3-5 text anchor tokens] + [one refinement token per plane]`` -> answer.

    Longer plans get another sketch token for every four planes. ``sketch=False`` or empty anchors leave those parts
    out. ``adapters`` are optional weight sliders, conditioned on the same plan.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        size: int = 16,
        sketch: bool = True,
        adapters: Sequence[ZeroBloatBitWalkHyperAdapter] = (),
        d: int = 256,
    ):
        super().__init__()
        embedding = model.get_input_embeddings().weight
        self.llm, self.tok, self.size, self.sketch = [model], tokenizer, size, sketch  # a list hides the LLM's weights
        self.codec, self.coarse = RoPEBitWalkCodec(d, size), RoPEBitWalkCodec(d, 4 * PLANES)
        self.connector = Stacked25DConnector(d, embedding.shape[1]).requires_grad_(False)
        self.connector.down.requires_grad_(sketch)
        self.fine_bridge = BitWalkSoftTokenBridge(d, embedding)
        self.sketch_bridge = BitWalkSoftTokenBridge(d, embedding) if sketch else None
        self.adapters = list(adapters)
        self.to(embedding.device)

    def soft_tokens(self, moves: Sequence[int]) -> tuple[Tensor, Tensor]:
        """Sketch tokens (S, d_llm) and refinement tokens (P, d_llm) for one plan."""
        planes, device = to_planes(moves, self.size), self.codec.shifts.device
        fine = self.codec.encode(self.codec.pack_int64(torch.tensor(planes, device=device)))
        if not self.sketch:
            return fine.new_zeros(0, self.fine_bridge.mlp[-1].out_features), self.fine_bridge(fine).squeeze(1)
        groups = [planes[i : i + PLANES] for i in range(0, len(planes), PLANES)]
        coarse = torch.tensor([sketch_symbols(g) for g in groups], device=device)
        v = self.coarse.encode(self.coarse.pack_int64(coarse))
        below = self.connector.push(v)  # DOWN: every plane also carries its sketch
        self.connector.stack.pop()
        fine = fine + below.repeat_interleave(PLANES, 0)[: len(planes)]
        return self.sketch_bridge(v).squeeze(1), self.fine_bridge(fine).squeeze(1)

    def _batch(self, prompts, plans, anchors, targets=None) -> tuple[Tensor, Tensor, Tensor]:
        """Embeddings and mask with prompts padded left and targets padded right, and the labels."""
        embed, device = self.llm[0].get_input_embeddings(), self.codec.shifts.device
        text = lambda ids: embed(torch.tensor(ids, dtype=torch.long, device=device))  # noqa: E731
        rows = []
        for prompt, plan, anchor in zip(prompts, plans, anchors):
            head, fine = self.soft_tokens(plan)
            rows.append(torch.cat([text(prompt), head.to(embed.weight.dtype), text(anchor), fine.to(embed.weight.dtype)]))
        if self.adapters:
            planes = [self.codec.pack_int64(torch.tensor(to_planes(p, self.size), device=device)) for p in plans]
            v = torch.stack([self.codec.encode(p).mean(0) for p in planes])
            for adapter in self.adapters:
                adapter.condition(v)
        targets = targets or [[]] * len(rows)
        left, right = max(map(len, rows)), max(map(len, targets))
        x = torch.stack([
            torch.cat([r.new_zeros(left - len(r), r.shape[1]), r, text(t + [0] * (right - len(t)))])
            for r, t in zip(rows, targets)
        ])  # fmt: skip
        mask = [[0] * (left - len(r)) + [1] * (len(r) + len(t)) + [0] * (right - len(t)) for r, t in zip(rows, targets)]
        labels = [t + [-100] * (right - len(t)) for t in targets]
        return x, torch.tensor(mask, device=device), torch.tensor(labels, dtype=torch.long, device=device)

    def loss(self, prompts, plans, anchors, targets) -> Tensor:
        """Mean cross-entropy of the target ids."""
        x, mask, labels = self._batch(prompts, plans, anchors, targets)
        logits = self.llm[0](
            inputs_embeds=x, attention_mask=mask, use_cache=False, logits_to_keep=labels.shape[1] + 1
        ).logits[:, :-1]
        keep = labels != -100
        return F.cross_entropy(logits[keep].float(), labels[keep])

    @torch.no_grad()
    def generate(self, prompts, plans, anchors, max_new: int) -> list[list[int]]:
        """Greedy answers as token ids, end token removed."""
        x, mask, _ = self._batch(prompts, plans, anchors)
        eos = self.tok.eos_token_id
        out = self.llm[0].generate(
            inputs_embeds=x, attention_mask=mask, max_new_tokens=max_new, do_sample=False, temperature=None,
            top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=eos, eos_token_id=eos,
        )  # fmt: skip
        return [row[: row.index(eos)] if eos in row else row for row in out.tolist()]
