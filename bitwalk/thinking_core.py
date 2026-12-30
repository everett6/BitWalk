"""Small layers that think in int64 registers between one LLM pass that reads the prompt and one that writes the answer."""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bridge import BitWalkSoftTokenBridge
from .fsq_language import LearnedBitWalkFSQ, RunningNorm, unique_thoughts
from .latent_tree import LatentValueHead
from .triton_kernels import fused_int64_rope_embed


def rotate(x: Tensor) -> Tensor:
    """Rotary positions 0..L-1 on (..., L, d); attention then depends only on distances."""
    half = x.shape[-1] // 2
    angle = torch.arange(x.shape[-2], device=x.device)[:, None] * 1e4 ** (-torch.arange(half, device=x.device) / half)
    a, b = x.float().chunk(2, -1)
    return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q, self.kv, self.out = nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d, bias=False)

    def known(self, memory: Tensor) -> tuple[Tensor, Tensor]:
        """Keys and values of ``memory``; they stay the same however often it is asked."""
        k, v = self.kv(memory).unflatten(-1, (2, self.heads, -1)).unbind(-3)
        return k.transpose(1, 2), v.transpose(1, 2)

    def forward(self, x: Tensor, memory: Tensor | tuple[Tensor, Tensor] | None = None, mask: Tensor | None = None) -> Tensor:
        """Self-attention with relative positions, or cross-attention to ``memory`` (or what ``known`` made of it) without any."""
        q = self.q(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = memory if isinstance(memory, tuple) else self.known(x if memory is None else memory)
        if memory is None:
            q, k = rotate(q), rotate(k)
        if mask is not None:  # (n, L) hides padding; (n, L, L) also says who may look at whom
            mask = (mask[:, None] if mask.ndim == 3 else mask[:, None, None]).bool()
        return self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, cross: bool):
        super().__init__()
        self.own, self.norm_own = Attention(d, heads), nn.LayerNorm(d)
        self.cross, self.norm_cross = (Attention(d, heads), nn.LayerNorm(d)) if cross else (None, None)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: Tensor, memory: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        """(n, P, L, d): the P paths of a problem do not see each other but share its memory (n, M, d)."""
        n, paths = x.shape[:2]
        x = x + self.own(self.norm_own(x).flatten(0, 1), mask=mask if self.cross is None else None).unflatten(0, (n, paths))
        if self.cross is not None and memory is not None:
            x = x + self.cross(self.norm_cross(x).flatten(1, 2), memory, mask).unflatten(1, (paths, -1))
        return x + self.mlp(x)


class Contrast(nn.Module):
    """Makes every direction in which ``words`` (V, d) differ equally large.

    To the LLM all digits are nearly the same word (cosine 0.71, letters 0.37), and the core read letters but not numbers.
    """

    def __init__(self, words: Tensor):
        super().__init__()
        self.register_buffer("mean", words.mean(0))
        _, size, way = torch.linalg.svd(words - self.mean, full_matrices=False)
        way, size = way[size > 1e-3 * size[0]], size[size > 1e-3 * size[0]]
        self.register_buffer("stretch", (way.T / size) @ way * len(words) ** 0.5)

    def forward(self, x: Tensor) -> Tensor:
        return ((x - self.mean) @ self.stretch).clamp(-10, 10)  # a word that is not among ``words`` could become huge


class EncodeBridge(nn.Module):
    """The LLM's prompt states -> first register states (n, 1, R, d) and, unless switched off, the prompt as memory (n, L, d)."""

    def __init__(self, d_llm: int, d: int, registers: int, heads: int, memory: bool = True, words: Tensor | None = None):
        super().__init__()
        # Every number of the LLM's states is centred and scaled over all problems: a large part of them is the same everywhere.
        # The last word has statistics of its own.
        self.start = nn.Sequential(RunningNorm(d_llm), nn.Linear(d_llm, registers * d), nn.Unflatten(-1, (1, registers, d)))
        self.norm = RunningNorm(d_llm) if memory else None
        # The states of the last layer mostly predict the next token, so the words themselves are read too.
        # Each also sees the four before it, or a fact cannot be found by its key: in " m = K +3;" both m and 3 stand two
        # words from K, and with one word of context the core stayed at guessing level on such lines.
        clear = lambda: nn.LayerNorm(d_llm) if words is None else Contrast(words)  # noqa: E731
        self.facts = nn.ModuleList([nn.Sequential(norm, nn.Linear(d_llm, d)) for norm in (nn.Identity(), clear(), clear())]) if memory else None
        self.near = nn.Conv1d(d, d, 4) if memory else None
        self.mix = Block(d, heads, cross=False) if memory else None
        self.look = nn.ModuleList([nn.LayerNorm(d), Attention(d, heads)]) if memory else None

    def forward(self, hidden: Tensor, words: Tensor, mask: Tensor) -> tuple[Tensor, Tensor | None]:
        """Last-layer states and input embeddings (n, L, d_llm), both padded on the left.

        Only the first registers may read the whole prompt. Earlier words never see later ones here, so a question at the end
        leaves no trace in the facts and can be hidden from the steps.
        """
        start = self.start(hidden[:, -1].float())
        if self.facts is None:
            return start, None
        words = words.float()
        before = self.near(F.pad((self.facts[2](words) * mask[..., None]).mT, (4, 0))[..., :-1]).mT
        facts = self.facts[0](self.norm(hidden, mask)) + self.facts[1](words) + before
        order = torch.ones(facts.shape[1], facts.shape[1], dtype=torch.bool, device=facts.device)
        facts = self.mix(facts[:, None], mask=(mask[:, None].bool() & order.tril()) | order.tril().triu())[:, 0]
        return start + self.look[1](self.look[0](start[:, 0]), facts, mask)[:, None], facts


class DecodeBridge(nn.Module):
    """Register vectors (n, R, d_code) -> R soft tokens (n, R, d_llm)."""

    def __init__(self, d_code: int, embedding: Tensor):
        super().__init__()
        self.bridge = BitWalkSoftTokenBridge(d_code, embedding)

    def forward(self, v: Tensor) -> Tensor:
        return self.bridge(v.flatten(0, 1)).view(*v.shape[:2], -1)


class State(NamedTuple):
    v: Tensor  # (n, P, R, d_code), what the next step reads
    codes: Tensor  # (n, P, R) int64; zeros without the snap
    bits: Tensor  # (n, P, R, 64) with gradients, or the free vectors without the snap
    logits: Tensor  # (n, P, R, 64), positive where a bit is 1; the free vectors without the snap


class Tree(NamedTuple):
    v: Tensor  # (n, W, R, d_code) final states, best path first
    codes: Tensor  # (n, W, K, R) int64 thoughts along each path
    score: Tensor  # (n, W), minus infinity for paths that are only padding
    alive: Tensor  # (n, W) bool; alive paths of one problem all end in different thoughts


class BitWalkThinkingCore(nn.Module):
    """A step reads the registers and the memory and writes new registers. It never learns which step it is.

    So step 64 is the same function as step 4, and the snap to int64 removes small errors before the next step.
    ``snap=False`` keeps free vectors instead (Coconut's idea in the same layers). ``memory=False`` leaves the core with only
    the 64 * R bits that the encoder wrote at the start.

    With ``branches`` > 1 a learned vector per branch says which of several possible next thoughts to take. Flipping random
    bits cannot do that: every bit would be drawn alone, which mixes two good thoughts into one that means nothing.
    """

    def __init__(self, embedding: Tensor, d: int = 256, layers: int = 4, registers: int = 2, branches: int = 1, heads: int = 8,
                 snap: bool = True, memory: bool = True, words: Tensor | None = None, tokens: int = 8, d_code: int = 256):  # fmt: skip
        super().__init__()
        self.snap, self.branches = snap, branches
        self.encode = EncodeBridge(embedding.shape[1], d, registers, heads, memory, words)
        self.decode = DecodeBridge(d_code, embedding)
        self.read = nn.Linear(d_code, d)
        self.register = nn.Parameter(torch.randn(registers, d) * 0.02)
        self.branch = nn.Parameter(torch.randn(branches, 1, d) * 0.5)
        self.layers = nn.ModuleList([Block(d, heads, cross=True) for _ in range(layers)])
        self.fsq = LearnedBitWalkFSQ(d, d_code, words, tokens, registers=registers)
        if not snap:
            self.free = nn.Linear(d, d_code)
            if words is not None:  # the same training-only head, reading the free vectors
                self.fsq.rosetta[0] = nn.Linear(registers * d_code, self.fsq.rosetta[0].out_features)
        # Training only: turns a written step into this model's own code for it, since nobody else knows its language.
        self.speaker = None
        if words is not None:
            self.speaker = nn.Sequential(nn.Linear(words.shape[1], 64), nn.Flatten(-2), nn.Linear(64 * tokens, 512), nn.GELU(),
                                         nn.Linear(512, registers * d), nn.Unflatten(-1, (1, registers, d)))  # fmt: skip
        self.value = LatentValueHead(registers * d_code)
        self.graphs, self.pool = {}, None
        self.to(embedding.device)

    def snapped(self, hidden: Tensor) -> State:
        if self.snap:
            return State(*self.fsq(hidden))
        v = F.normalize(self.free(hidden).float(), dim=-1)  # as long as a snapped vector, or it grows without end
        return State(v, torch.zeros(v.shape[:-1], dtype=torch.int64, device=v.device), v, v)

    def begin(self, hidden: Tensor, words: Tensor, mask: Tensor) -> tuple[State, Tensor | None]:
        """First registers and memory from one LLM pass over the prompt.

        Give the steps a mask that hides the question. The LLM's states there already hold the first step's result; a core
        that could see them copied it, never learned to look anything up, and got 0% of all later steps right.
        """
        start, memory = self.encode(hidden, words, mask)
        return self.snapped(start), memory

    def known(self, memory: Tensor | None) -> list:
        """What each layer needs from the memory. Made once per path: made at every step it took over half of the training memory."""
        return [None if memory is None else layer.cross.known(memory) for layer in self.layers]

    def step(self, v: Tensor, memory: Tensor | list | None, mask: Tensor | None, branches: int = 1) -> State:
        """(n, P, R, d_code) -> the next state of every path and branch, (n, P * branches, R, ...)."""
        # A code vector has length 1, so each number in it is tiny next to the register and branch vectors.
        x = (self.read(v * v.shape[-1] ** 0.5) + self.register)[:, :, None] + self.branch[:branches]
        x = x.flatten(1, 2)
        for layer, facts in zip(self.layers, memory if isinstance(memory, list) else self.known(memory)):
            x = layer(x, facts, mask)
        return self.snapped(x)

    def think(self, start: State, memory: Tensor | None, mask: Tensor | None, steps: int, use_cuda_graph: bool = False) -> list[State]:
        """One path without any choice; the LLM is not called.

        ``use_cuda_graph`` records all steps once per input shape and replays them, forward and backward, as one launch each.
        Call backward before the next call with the same shape: a replay writes over what the last one kept for it.
        """
        if use_cuda_graph and start.v.is_cuda:
            return self.replay(start.v, memory, mask, steps)
        states, memory = [start], self.known(memory)
        for _ in range(steps):
            states.append(self.step(states[-1].v, memory, mask))
        return states[1:]

    def spoken(self, words: Tensor) -> State:
        """The code (n, 1, R, ...) of a written step (n, tokens; rows of ``words``)."""
        known = self.fsq.words[words.clamp(min=0)] * (words >= 0)[..., None] * self.fsq.words.shape[1] ** 0.5
        return self.snapped(self.speaker(known))

    def replay(self, v: Tensor, memory: Tensor | None, mask: Tensor | None, steps: int) -> list[State]:
        inputs = (v,) if memory is None else (v, memory) if mask is None else (v, memory, mask)
        # Copied, because the next replay writes into the same place.
        return [State(*parts) for parts in zip(*(x.clone().unbind(0) for x in self.recorded(Rollout(self, steps), inputs, steps)))]

    def forget(self) -> None:
        """Frees all recordings. Their pool goes with them and must not be used again."""
        self.graphs, self.pool = {}, None
        gc.collect()  # recordings refer to themselves

    def recorded(self, run: nn.Module, inputs: tuple[Tensor, ...], steps: int) -> tuple[Tensor, ...]:
        """``run(*inputs)`` from a recording, made on the first call with these shapes."""
        used = ("read.", "register", "branch", "layers.", "fsq.encoder.", "free.")
        used += ("fsq.rosetta.", "speaker.") if isinstance(run, Lesson) else ()
        weights = {f"core.{n}": p for n, p in self.named_parameters() if n.startswith(used)}
        enabled, dtype = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
        key = (type(run), steps, self.training, torch.is_grad_enabled(), enabled, dtype,
               *((x.shape, x.dtype, x.requires_grad) for x in inputs), *(p.requires_grad for p in weights.values()))  # fmt: skip
        if key not in self.graphs:
            # shortcut: one recording per shape and number of steps; pad prompts if there are many shapes. All share one pool of
            # memory, which is safe because each is used up, backward included, before the next one starts.
            self.pool = self.pool or torch.cuda.graph_pool_handle()
            samples = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in inputs)
            # Recorded with stand-ins that share the weights' memory. The weights themselves already belong to the pass that made
            # ``v``, on the ordinary stream, and a recording that touches that stream fails.
            stand_ins = tuple(p.detach().requires_grad_(p.requires_grad) for p in weights.values())
            n = len(inputs)

            def flat(*x: Tensor) -> tuple[Tensor, ...]:
                # The view gathers the gradients of all steps inside the recording. Without it each step's full set of weight
                # gradients stays reserved, because the weights themselves belong to another stream.
                return torch.func.functional_call(run, {k: w.view_as(w) for k, w in zip(weights, x[n:])}, x[:n])

            with torch.autocast("cuda", dtype, enabled, cache_enabled=False):
                self.graphs[key] = torch.cuda.make_graphed_callables(flat, samples + stand_ins, allow_unused_input=True, pool=self.pool)
        return self.graphs[key](*inputs, *weights.values())

    def guided(self, start: State, memory: Tensor | None, mask: Tensor | None, target: Tensor, teacher: float | Tensor | None = None,
               corrupt: float = 0.0, match: float = 0.1, rosetta: float = 1.0, use_cuda_graph: bool = False) -> tuple[State, Tensor, Tensor]:  # fmt: skip
        """Training: thinks along the written steps ``target`` (n, K, tokens; rows of ``words``).

        Returns the last state, the loss of the steps and all bits. Branch 0 must always say the right step. Of the other
        branches only the closest one learns, so they specialise; the path goes on from the best branch.

        ``teacher`` adds the speaker: every step must also match its code of the right step, bit by bit, and with this
        probability a problem goes on from that code instead of its own (scheduled sampling). ``match`` and ``rosetta`` weigh
        matching that code against reading the step back in words.

        With probability ``corrupt`` a step starts from registers with one or two wrong bits, but must still say the right step,
        so the core learns to pull a slightly wrong thought back.
        """
        if use_cuda_graph and start.v.is_cuda and memory is not None and mask is not None and teacher is not None:
            inputs = (start.v, start.codes, memory, mask, target, torch.as_tensor(teacher, dtype=torch.float32, device=target.device))
            loss, bits, *last = self.recorded(Lesson(self, corrupt, match, rosetta), inputs, target.shape[1])
            return State(*(x.clone() for x in last)), loss.clone(), bits.clone()
        memory = self.known(memory)
        state, losses, bits, row = start, [], [], torch.arange(len(target), device=target.device)
        for words in target.unbind(1):
            after = self.step(self.jolted(state, corrupt) if corrupt else state.v, memory, mask, self.branches)
            logits = self.fsq.read_back(after.bits.flatten(-2))
            goal = words[:, None].expand(-1, self.branches, -1)
            each = F.cross_entropy(logits.flatten(0, 2), goal.flatten(), ignore_index=-100, reduction="none").view(goal.shape)
            each = rosetta * each.sum(-1) / (goal != -100).sum(-1).clamp(min=1)
            if teacher is not None:
                right = self.spoken(words)
                losses.append(rosetta * F.cross_entropy(self.fsq.read_back(right.bits.flatten(-2)).flatten(0, 2), words.flatten(), ignore_index=-100))
                each = each + match * self.apart(after, right).mean(-1)
                bits.append(right.bits.flatten(0, 1))
            loss = each[:, 0].mean()
            if self.branches > 1:  # a little for all, or a branch that never wins would never learn
                loss = loss + each[:, 1:].amin(-1).mean() + 0.05 * each[:, 1:].mean()
            best = each.detach().argmin(-1)
            state = last = State(*(x[row, best][:, None] for x in after))
            if teacher is not None:
                swap = torch.rand(len(target), 1, 1, 1, device=target.device) < teacher
                state = state._replace(v=torch.where(swap, right.v, state.v), codes=torch.where(swap[..., 0], right.codes, state.codes))
            losses.append(loss)
            bits.append(after.bits.flatten(0, 1))
        return last, torch.stack(losses).sum() / target.shape[1], torch.cat(bits)

    def jolted(self, state: State, chance: float) -> Tensor:
        """``state.v`` with one or two of a problem's 64 * R bits flipped, in about ``chance`` of all problems. Gradients pass."""
        n, paths, registers = state.codes.shape
        roll = torch.rand(4, n, paths, 1, device=state.v.device)
        first = (roll[0] * 64 * registers).long()
        second = (first + 1 + (roll[1] * (64 * registers - 1)).long()) % (64 * registers)
        at = torch.arange(registers, device=first.device)
        flip = sum(((x // 64 == at) & on).long() << x % 64 for x, on in ((first, roll[2] < chance), (second, (roll[2] < chance) & (roll[3] < 0.5))))
        # Free vectors have no bits; the same change between two random codes gives them a push of the same size.
        codes = state.codes if self.snap else torch.randint(-(2**62), 2**62, state.codes.shape, device=first.device)
        embed = lambda c: fused_int64_rope_embed(c, self.fsq.codec)  # noqa: E731
        return state.v + (embed(codes ^ flip) - embed(codes)).detach()

    def apart(self, made: State, right: State) -> Tensor:
        """(n, P, R): how far thoughts are from the right ones, whose code is taken as given."""
        if not self.snap:
            return 1 - F.cosine_similarity(made.v, right.v.detach(), dim=-1)
        goal = (right.bits.detach() > 0.5).float().expand_as(made.logits)
        return F.binary_cross_entropy_with_logits(made.logits, goal, reduction="none").mean(-1)

    @torch.no_grad()
    def think_tree(self, start: State, memory: Tensor | None, mask: Tensor | None, steps: int, width: int = 4,
                   verifier: Callable[[Tensor], Tensor] | None = None, pick_at_random: bool = False) -> Tree:  # fmt: skip
        """Per step: all branches of every path, exact copies removed, the ``width`` best kept.

        ``verifier`` maps int64 thoughts (n, N, R) to scores (n, N) and replaces the learned value head.
        """
        if not self.snap:
            raise ValueError("only int64 thoughts can be compared exactly")
        memory = self.known(memory)
        v, codes = start.v, start.codes[:, :, None][:, :, :0]
        score, alive = v.new_zeros(v.shape[:2]), torch.ones(v.shape[:2], dtype=torch.bool, device=v.device)
        row = torch.arange(len(v), device=v.device)[:, None]
        for _ in range(steps):
            after = self.step(v, memory, mask, self.branches)
            fresh = unique_thoughts(after.codes, alive.repeat_interleave(self.branches, 1))
            if pick_at_random:
                score = torch.rand_like(fresh, dtype=torch.float32)
            else:
                score = verifier(after.codes) if verifier else self.value(after.v.flatten(-2)).float()
            score, keep = score.masked_fill(~fresh, -torch.inf).topk(min(width, fresh.shape[1]), -1)
            v, alive = after.v[row, keep], score > -torch.inf
            codes = torch.cat([codes[row, keep // self.branches], after.codes[row, keep][:, :, None]], 2)
        return Tree(v, codes, score, alive)


class Rollout(nn.Module):
    """All steps as one module, so that ``functional_call`` can swap the weights."""

    def __init__(self, core: BitWalkThinkingCore, steps: int):
        super().__init__()
        self.core, self.steps = core, steps

    def forward(self, v: Tensor, memory: Tensor | None = None, mask: Tensor | None = None) -> tuple[Tensor, ...]:
        states, memory = [], self.core.known(memory)
        for _ in range(self.steps):
            states.append(self.core.step(states[-1].v if states else v, memory, mask))
        return tuple(map(torch.stack, zip(*states)))


class Lesson(nn.Module):
    """``guided`` as one module, for the same reason."""

    def __init__(self, core: BitWalkThinkingCore, corrupt: float, match: float, rosetta: float):
        super().__init__()
        self.core, self.how = core, (corrupt, match, rosetta)

    def forward(self, v: Tensor, codes: Tensor, memory: Tensor, mask: Tensor, target: Tensor, teacher: Tensor) -> tuple[Tensor, ...]:
        last, loss, bits = self.core.guided(State(v, codes, v, v), memory, mask, target, teacher, *self.how)
        return loss, bits, *last
