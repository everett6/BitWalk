"""Shared LoRA training and decoding for the benchmark scripts."""

from __future__ import annotations

import json
import math
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]


def out_path(out: str) -> Path:
    """Output path without extension, its folder made now so that a typo fails before the work. Absolute paths are kept."""
    dest = ROOT / out
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def replace(path: Path, write: Callable[[Path], object]) -> None:
    """``write(file)``, then moves the file to ``path`` in one step, so that a run killed while writing leaves the old one whole."""
    new = Path(f"{path}.new")
    write(new)
    os.replace(new, path)


def save(dest: Path, record: dict, text: str | None = None) -> None:
    """Writes ``dest``.json and .md. Without ``text`` the run is unfinished: only .partial.json, older results stay."""
    # Not with_suffix, which would turn both x_0.5 and x_0.6 into x_0.
    partial = Path(f"{dest}.partial.json")
    if text is None:
        replace(partial, lambda p: p.write_text(json.dumps(record, indent=2)))
        return
    replace(Path(f"{dest}.json"), lambda p: p.write_text(json.dumps(record, indent=2)))
    replace(Path(f"{dest}.md"), lambda p: p.write_text(text))
    partial.unlink(missing_ok=True)


class Stages:
    """Takes one more written step away whenever the last 25 losses average below 0.1."""

    def __init__(self, last: int):
        self.now, self.last, self.recent, self.reached = 0, last, [], []

    def update(self, step: int, loss: float) -> None:
        self.recent = [*self.recent[-24:], loss]
        if self.now < self.last and len(self.recent) == 25 and sum(self.recent) < 2.5:
            self.now, self.recent = self.now + 1, []
            self.reached.append(step)
            print(f"    stage {self.now} from step {step}", flush=True)


def keep_weights(last: Path) -> None:
    """Stops a run that would write over trained weights. ``last`` is the file that a finished training writes last."""
    if last.exists():
        raise SystemExit(f"{last.parent} holds trained weights. Use another --out (or --eval_only, where the script has it), or delete that folder first.")


def finished_arms(dest: Path, args: dict) -> tuple[dict, dict]:
    """Results and training logs of the arms an interrupted run with the same arguments had finished."""
    partial = Path(f"{dest}.partial.json")
    old = json.loads(partial.read_text()) if partial.exists() else {}
    return (old["results"], old["train_log"]) if old.get("args") == args else ({}, {})


def words(text: str) -> frozenset:
    """Its groups of three words, without case and punctuation."""
    found = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    return frozenset(zip(found, found[1:], found[2:])) or frozenset([tuple(found)])


def overlaps(train: Iterable[frozenset], test: list[frozenset], near: float) -> list[tuple[float, int, int]]:
    """(best similarity, its training problem, test problem) for every test problem that reaches ``near``; 1.0 is the same problem."""
    holders, best = defaultdict(list), {}
    for j, parts in enumerate(test):
        for part in parts:
            holders[part].append(j)
    for i, parts in enumerate(train):
        for j, n in Counter(j for part in parts for j in holders.get(part, ())).items():
            alike = n / (len(parts) + len(test[j]) - n)
            if alike >= near and alike > best.get(j, (0,))[0]:
                best[j] = alike, i, j
    return sorted(best.values(), reverse=True)


def load_lm(model_id: str, adapters: list[str], allow_download: bool = False):
    """BF16 model with one fresh rank-16 LoRA (q_proj, v_proj) per name, and its tokenizer."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_per_process_memory_fraction(0.8)  # fail here rather than starve the desktop
    local = {"local_files_only": not allow_download}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **local)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **local).to("cuda")
    config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, config, adapter_name=adapters[0])
    for name in adapters[1:]:
        model.add_adapter(name, config)
    return tokenizer, model


def encode(tokenizer, texts: list[str]) -> list[list[int]]:
    return tokenizer(texts, add_special_tokens=False).input_ids


def collate(prompts: list[list[int]], targets: list[list[int]], eos: int) -> tuple[Tensor, Tensor, Tensor]:
    """ids, labels, mask with prompts padded left and targets padded right, so answers line up."""
    p, t = max(map(len, prompts)), max(map(len, targets))
    ids = [[eos] * (p - len(a)) + a + b + [eos] * (t - len(b)) for a, b in zip(prompts, targets)]
    mask = [[0] * (p - len(a)) + [1] * (len(a) + len(b)) + [0] * (t - len(b)) for a, b in zip(prompts, targets)]
    labels = [[-100] * p + b + [-100] * (t - len(b)) for b in targets]
    return tuple(torch.tensor(x, device="cuda") for x in (ids, labels, mask))


def answer_loss(model, ids: Tensor, labels: Tensor, mask: Tensor) -> Tensor:
    """Mean cross-entropy on answer tokens; computes logits only from the first answer token on."""
    span = labels.shape[1] - int((labels != -100).any(0).int().argmax()) + 1
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=span).logits[:, :-1]
    labels = labels[:, -span + 1 :]
    keep = labels != -100
    return F.cross_entropy(logits[keep].float(), labels[keep])


def warm_cosine(step: int, warmup: float, steps: int) -> float:
    """Share of the full learning rate."""
    if step < warmup:
        return (step + 1) / (warmup + 1)
    return 0.5 + 0.5 * math.cos(math.pi * min(1.0, (step - warmup) / max(1.0, steps - warmup)))


def fit(
    name: str,
    loss_fn: Callable[[int], Tensor],
    groups: list[dict],
    steps: int,
    accumulate: int = 1,
    after: Callable[[int], None] | None = None,
) -> list[dict]:
    """AdamW + one-cycle training. ``loss_fn(i)`` returns the loss of micro-batch ``i``.

    If any group has a "warmup", each group rises in a straight line over its own number of steps (5% by default), then
    falls along a cosine. Groups with the same "clip" name are clipped together, those without one form a group of their own.
    """
    own = [g.get("warmup", 0.05 * steps) for g in groups] if any("warmup" in g for g in groups) else None
    clips: dict = {}
    for g in groups:
        g["params"] = list(g["params"])
        clips.setdefault(g.get("clip"), []).extend(g["params"])
    groups = [{k: v for k, v in g.items() if k not in ("warmup", "clip")} for g in groups]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    # A warm-up of exactly one step makes PyTorch divide by zero, which 5% of 20 steps would be.
    if own is None:
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, [g["lr"] for g in groups], total_steps=steps, pct_start=0.050001
        )
    else:
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, [partial(warm_cosine, warmup=w, steps=steps) for w in own])
    log, begin, recent = [], time.time(), []
    for step in range(1, steps + 1):
        for micro in range(accumulate):
            loss = loss_fn((step - 1) * accumulate + micro) / accumulate
            loss.backward()
            recent.append(loss.detach() * accumulate)
        for params in clips.values():
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        if step % max(1, steps // 10) == 0:
            value = torch.stack(recent).mean().item()
            log.append({"step": step, "loss": round(value, 4), "seconds": round(time.time() - begin)})
            print(f"  {name}: {log[-1]}", flush=True)
            recent = []
        if after is not None:
            after(step)
    return log


@torch.no_grad()
def decode(
    tokenizer,
    model,
    prompts: list[list[int]],
    max_new: int,
    soft: Tensor | None = None,
    soft_from_end: int = 0,
    samples: int = 1,
    temperature: float | None = None,
) -> tuple[list[str], list[int]]:
    """Answers and generated token counts: greedy, or ``samples`` random ones per prompt in a row.

    Giving a ``temperature`` samples even for a single answer.

    ``soft`` goes ``soft_from_end`` tokens before the end.
    """
    from bitwalk.bridge import splice_soft_token

    eos = tokenizer.eos_token_id
    ids, _, mask = collate(prompts, [[]] * len(prompts), eos)
    embeds = model.get_input_embeddings()(ids)
    if soft is not None:
        embeds = splice_soft_token(embeds, soft, ids.shape[1] - soft_from_end)
        cut = ids.shape[1] - soft_from_end
        mask = torch.cat([mask[:, :cut], mask.new_ones(len(mask), 1), mask[:, cut:]], 1)
    out = model.generate(
        inputs_embeds=embeds,
        attention_mask=mask,
        max_new_tokens=max_new,
        num_return_sequences=samples,
        **(
            {"do_sample": True, "temperature": temperature or 1.0, "top_p": 1.0, "top_k": 0}
            if samples > 1 or temperature
            else {"do_sample": False}
        ),
        repetition_penalty=1.0,
        pad_token_id=eos,
        eos_token_id=eos,
    )
    ended = (out == eos).int()
    counts = (ended.cumsum(-1) - ended == 0).sum(-1)  # up to and including the first end token
    return tokenizer.batch_decode(out, skip_special_tokens=True), counts.tolist()


def timed(run: Callable, *args) -> tuple[object, float]:
    """Result and wall-clock milliseconds, with the GPU synchronised on both sides."""
    torch.cuda.synchronize()
    begin = time.perf_counter()
    out = run(*args)
    torch.cuda.synchronize()
    return out, (time.perf_counter() - begin) * 1000


def param_count(params) -> int:
    return sum(p.numel() for p in params)
