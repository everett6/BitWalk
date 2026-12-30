"""Problems with written steps, and the LLM calls around them, shared by bench_emergent_language.py and bench_thinking_core.py."""

from __future__ import annotations

import random
import re
import string
from collections import Counter
from copy import copy
from typing import NamedTuple

import torch
import torch.nn.functional as F
from common import ROOT, collate, encode, overlaps, words as word_groups
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from bitwalk.programs import CONDITIONS, STATE_OPS, VALUE_OPS, Problem, _fill, make_problem

LETTERS = string.ascii_letters  # each is one token after a space
PLACES = 20
ASK = "\nAnswer:"


class Row(NamedTuple):
    """The question is hidden once thinking starts, so every step repeats what the later ones need from it."""

    facts: str
    question: str
    steps: list[str]
    answer: str
    program: tuple[Problem, str] | None = None  # repair only: the task and its broken code
    aliases: tuple[str, ...] = ()  # other right answers


def chain(rng: random.Random, hops: int, places: int = PLACES) -> Row:
    """Follow a shuffled one-way map; beyond 20 steps the walk goes round again."""
    circle = rng.sample(LETTERS, places)
    walk = [circle[i % places] for i in range(hops + 1)]
    pairs = [f" {a} {b}," for a, b in zip(circle, circle[1:] + circle[:1])]
    rng.shuffle(pairs)
    steps = [f"\nFrom {a} we go to {b}." for a, b in zip(walk, walk[1:])]
    return Row("Map:" + "".join(pairs), f"\nStart: {walk[0]}\nSteps: {hops:02d}", steps, f" {walk[-1]}")


def sums(rng: random.Random, hops: int, places: int = PLACES) -> Row:
    """The same walk while adding a number on every road; the total wraps at 10.

    The older "tracking" task gave only the last letter, so the chain had to be found backwards. Here the start is given.
    """
    circle, add = rng.sample(LETTERS, places), [rng.randrange(1, 10) for _ in range(places)]
    lines = [f" {circle[(i + 1) % places]} = {a} +{add[i]};" for i, a in enumerate(circle)]
    rng.shuffle(lines)
    first = value = rng.randrange(10)
    steps = []
    for i in range(hops):
        old, value = value, (value + add[i % places]) % 10
        steps.append(f"\n{circle[i % places]} = {old}, +{add[i % places]}, {circle[(i + 1) % places]} = {value}.")
    return Row("Values wrap at 10:" + "".join(lines), f"\nStart: {circle[0]} = {first}\nSteps: {hops:02d}", steps, f" {value}")


def traps(rng: random.Random, hops: int) -> Row:
    """A branching one-way map with dead ends. Which of the three first roads leads to the goal? The goal has one way in."""
    names = iter(rng.sample(LETTERS, len(LETTERS)))
    start = next(names)
    came, level = {}, [start]
    for depth in range(hops):
        open_ends = rng.sample(level, min(len(level), 4))  # the others are dead ends
        level = [next(names) for _ in range(len(open_ends) * (2 if depth else 3))]
        came |= {x: open_ends[i // (2 if depth else 3)] for i, x in enumerate(level)}
    path = [rng.choice(level)]
    while path[-1] != start:
        path.append(came[path[-1]])
    path.reverse()
    roads = [f" {a} {b}," for b, a in came.items()]
    rng.shuffle(roads)
    steps = [f"\nFrom {a} to {b}, first {path[1]}, goal {path[-1]}." for a, b in zip(path, path[1:])]
    return Row("Roads:" + "".join(roads), f"\nStart: {start}\nGoal: {path[-1]}", steps, f" {path[1]}")


def repair(rng: random.Random, _hops: int) -> Row:
    """One wrong line in a made-up list function, with its description and one failing call. The answer is the repaired line."""
    while True:
        problem = make_problem(rng)
        lines = problem.code.split("\n")
        at = rng.choice([i for i, x in enumerate(lines[3:-1], 3) if "for x" not in x])
        right = lines[at].strip()
        wrong = _fill(rng, CONDITIONS)[1] if right.startswith("if") else _fill(rng, STATE_OPS + VALUE_OPS)[1]
        wrong = f"if {wrong}:" if right.startswith("if") else wrong
        broken = patch(problem.code, f"{at + 1:02d} {wrong}")
        scope: dict = {}
        exec(broken, scope)  # our own generated code, not model output
        failed = [(a, scope["f"](a), want) for a, want in problem.examples if scope["f"](a) != want]
        if failed:
            break
    listing = "\n".join(f"{i:02d} {x}" for i, x in enumerate(broken.split("\n"), 1))
    given, got, want = failed[0]
    facts = f"{problem.spec}\n\nThe code has one wrong line:\n{listing}\n\nf({given}) gives {got}, right is {want}."
    steps = [f"\nLine {at + 1:02d} is the wrong one.", f"\nLine {at + 1:02d} says {wrong}", f"\nLine {at + 1:02d} must say {right}"]
    return Row(facts, "", steps, f" {at + 1:02d} {right}", (problem, broken))


def patch(code: str, answer: str) -> str:
    """Puts an answer such as "04 s += 3" into the code, at the old line's depth. Anything else changes nothing."""
    found, lines = re.fullmatch(r"\s*(\d\d) (.+)", answer), code.split("\n")
    if found and 1 <= int(found[1]) <= len(lines):
        old = lines[int(found[1]) - 1]
        lines[int(found[1]) - 1] = old[: len(old) - len(old.lstrip())] + found[2]
    return "\n".join(lines)


def kernels(tok, most: int = 5) -> tuple[dict[int, list[Row]], dict[int, list[Row]]]:
    """Real modules from KernelBook, by number of 8-token chunks: training rows and rows of unseen repositories.

    The written reasoning is what PyTorch's compiler noted on the way from Python to Triton: the operations it found and what
    they became. The answer is the name of the Triton kernel it wrote, which lists the operations that were fused.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(ROOT / "data/kernelbook/train.parquet", columns=["python_code", "original_triton_code", "repo_name"])
    found = {}
    for r in table.to_pylist():
        note = re.search(r"# Topologically Sorted Source Nodes: \[(.*?)\], Original ATen: \[(.*?)\]", r["original_triton_code"])
        name = re.search(r"^def (triton_\w+)\(", r["original_triton_code"], re.M)
        if note and name and len(r["python_code"]) < 1500:
            found[r["python_code"]] = f"\n{note[1]} -> {note[2]}", name[1], r["repo_name"]
    repos = sorted({repo for _, _, repo in found.values()})
    random.Random(0).shuffle(repos)
    held, newline = set(repos[: len(repos) // 8]), "\n"
    old, new = ([code for code, (_, _, repo) in found.items() if (repo in held) == out] for out in (False, True))
    copies = {new[j] for _, _, j in overlaps(map(word_groups, old), [*map(word_groups, new)], 0.8)}  # projects copy from each other
    found = {code: x for code, x in found.items() if code not in copies}
    train, test = {}, {}
    notes = encode(tok, [n for n, _, _ in found.values()])
    for (code, (_, name, repo)), note in zip(found.items(), notes):
        chunks = [note[i : i + 8] for i in range(0, len(note), 8)]
        if len(chunks) <= most:
            words = [tok.decode(c) for c in chunks]
            if encode(tok, words) == chunks:  # a cut inside a character or word would change the tokens
                (test if repo in held else train).setdefault(len(chunks), []).append(Row(code + newline, "", words, f" {name}"))
    return train, test


def pieces(task: str, batch: int) -> tuple[int, int]:
    """Backward passes per batch and problems in each: the LLM needs about 1.2 MB per token, and these have long prompts or steps."""
    parts = -(-batch // {"musique": 4, "kernels": 8, "repair": 8, "gsm8k": 8}.get(task, 16))
    return parts, -(-batch // parts)


class Batch(NamedTuple):
    ids: Tensor  # (n, L) facts and question, padded on the left
    mask: Tensor
    hidden: Tensor  # the mask without the question
    steps: list[list[list[int]]]
    answers: list[list[int]]


class Lab:
    """The LLM, and what every arm does with it."""

    def __init__(self, tok, model):
        self.tok, self.model, self.core = tok, model, model.get_base_model()
        self.embed, self.eos = self.core.get_input_embeddings(), tok.eos_token_id
        self.ask = encode(tok, [ASK])[0]

    def pack(self, rows: list[Row]) -> Batch:
        facts, questions = encode(self.tok, [r.facts for r in rows]), encode(self.tok, [r.question + "\nThoughts:" for r in rows])
        ids, _, mask = collate([a + b for a, b in zip(facts, questions)], [[]] * len(rows), self.eos)
        hidden = mask.clone()
        for row, q in zip(hidden, questions):
            row[-len(q) :] = 0
        texts = iter(encode(self.tok, [s for r in rows for s in r.steps]))
        return Batch(ids, mask, hidden, [[next(texts) for _ in r.steps] for r in rows], encode(self.tok, [r.answer for r in rows]))

    def tail(self, b: Batch, gone: int = 0, answer: bool = True) -> tuple[Tensor, Tensor]:
        """What is written after ``gone`` hidden steps, and its labels; the fixed words "Answer:" teach nothing."""
        rows, labels = [], []
        for steps, final in zip(b.steps, b.answers):
            text = [t for s in steps[gone:] for t in s]
            end = [*final, self.eos] if answer else []
            rows.append(text + self.ask * answer + end)
            labels.append(text + [-100] * len(self.ask) * answer + end)
        width = max(map(len, rows))
        pad = lambda xs, x: torch.tensor([r + [x] * (width - len(r)) for r in xs], device="cuda")  # noqa: E731
        return pad(rows, self.eos), pad(labels, -100)

    def read(self, b: Batch | None, mask: Tensor | None, soft: Tensor | None, tail: Tensor, labels: Tensor, past=None) -> Tensor:
        """Mean loss per row for each column of ``tail``, summed: after the prompt (if any) and the soft tokens (if any).

        ``past`` is the frozen LLM's cache of the prompt, which is then not read again. It stays as it was.
        """
        if past is not None:
            past = copy(past)
            past.layers = [copy(layer) for layer in past.layers]
        parts = ([self.embed(b.ids)] if b and past is None else []) + ([soft.to(self.embed.weight.dtype)] if soft is not None else [])
        if not parts:  # nothing comes before the first token, so nothing can predict it
            labels = labels[:, 1:]
        x = torch.cat([*parts, self.embed(tail[:, :-1])], 1)
        seen = F.pad(mask, (0, x.shape[1] - (mask.shape[1] if past is None else 0)), value=1) if b else None
        # A hidden question takes up no positions, as in ``write``.
        at = None if past is None else (seen.cumsum(-1) - 1).clamp(min=0)[:, -x.shape[1] :]
        out = self.core.model(inputs_embeds=x, attention_mask=seen, position_ids=at, past_key_values=past, use_cache=past is not None).last_hidden_state[:, -labels.shape[1] :]
        return self.loss(out, labels)

    def follow(self, out, mask: Tensor, tail: Tensor, labels: Tensor) -> Tensor:
        """The same loss after an LLM output with a cache; ``mask`` covers what is in the cache."""
        x, first = tail[:, :-1], out.last_hidden_state[:, -1:]
        if x.shape[1]:
            seen = F.pad(mask, (0, x.shape[1]), value=1)
            rest = self.core.model(input_ids=x, past_key_values=out.past_key_values, attention_mask=seen, use_cache=True)
            first = torch.cat([first, rest.last_hidden_state], 1)
        return self.loss(first, labels)

    def loss(self, out: Tensor, labels: Tensor) -> Tensor:
        keep = labels != -100
        # In recomputed pieces: vocabulary-sized rows of long written steps would need several GB at once.
        part = lambda h, y: F.cross_entropy(self.core.lm_head(h).float(), y, reduction="sum")  # noqa: E731
        pieces = zip(out[keep].split(64), labels[keep].split(64))
        return sum(checkpoint(part, h, y, use_reentrant=False) for h, y in pieces) / len(labels)

    @torch.no_grad()
    def write(self, b: Batch | None, mask: Tensor | None, soft: Tensor | None, most: int, ask: bool = True) -> tuple[list[str], float]:
        """Greedy answers after the prompt, the soft tokens and "Answer:", and the mean number of tokens written."""
        parts = ([self.embed(b.ids)] if b else []) + ([soft.to(self.embed.weight.dtype)] if soft is not None else [])
        n = len(parts[0])
        if ask:
            parts.append(self.embed(torch.tensor([self.ask], device="cuda")).expand(n, -1, -1))
        x = torch.cat(parts, 1)
        seen = F.pad(mask, (0, x.shape[1] - mask.shape[1]), value=1) if b else x.new_ones(x.shape[:2]).long()
        out = self.model.generate(inputs_embeds=x, attention_mask=seen, max_new_tokens=most, do_sample=False, temperature=None, top_p=None,
                                  top_k=None, repetition_penalty=1.0, pad_token_id=self.eos, eos_token_id=self.eos)  # fmt: skip
        counts = ((out == self.eos).cumsum(-1) == 0).sum(-1) + 1
        return self.tok.batch_decode(out, skip_special_tokens=True), counts.clamp(max=out.shape[1]).float().mean().item()


class Words:
    """The tokens that occur in the written steps, as the small vocabulary of the Rosetta head."""

    def __init__(self, lab: Lab, rows: list[Row]):
        steps = encode(lab.tok, [s for r in rows for s in r.steps])
        self.tokens = min(32, max(map(len, steps)))
        # shortcut: rarer words are not taught, or one batch of long steps would need several GB; sample wrong words if they matter.
        used = sorted(t for t, _ in Counter(t for s in steps for t in s).most_common(16384))
        self.vectors = lab.embed.weight[used].detach().float()
        self.row = {t: i for i, t in enumerate(used)}

    def rows(self, b: Batch, ticks: int = 0, unknown: int = -100) -> Tensor:
        """(n, K, tokens) rows of ``vectors``; padding is -100. Too long steps keep their end, where the result stands.

        With ``ticks`` every problem gets that many steps: after its last one it holds on to it.
        """
        fill = lambda s: ([self.row.get(t, unknown) for t in s[-self.tokens :]] + [-100] * self.tokens)[: self.tokens]  # noqa: E731
        whole = [(steps + steps[-1:] * ticks)[:ticks] if ticks else steps for steps in b.steps]
        return torch.tensor([[fill(s) for s in steps] for steps in whole], device=self.vectors.device)


def same(text: str, row: Row) -> bool:
    return text.split("Answer:")[-1].strip() == row.answer.strip()


def said(logits: Tensor, target: Tensor) -> Tensor:
    """(..., tokens, V), (..., tokens) -> (...) bool: every word of the step is right."""
    return ((logits.argmax(-1) == target) | (target == -100)).all(-1)
