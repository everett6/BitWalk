"""Weight sliders inside an LLM: (1) as a plan channel against the soft token, (2) as fixed-size long-context memory.

Part 1 trains both channels on the Phase 1 task with the same objective, with and without a LoRA.
Part 2 puts four rules in the first chunk of a stream, then filler, then asks for one rule. The recurrent arm keeps
only 32 sliders between 512-token chunks; the baseline keeps the full KV cache.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from bench_paper1_ablation import Task, random_walk  # noqa: E402
from common import decode, fit, load_lm, out_path, param_count, save, timed  # noqa: E402

from bitwalk import (  # noqa: E402
    BitWalkSoftTokenBridge,
    RecurrentBitWalkHyperContext,
    RoPEBitWalkCodec,
    ZeroBloatBitWalkHyperAdapter,
    forced_latent_alignment_step,
)
from bitwalk.bridge import corrupt_paths, symmetric_kl  # noqa: E402

COLORS = "red blue green black white orange yellow pink".split()
LENGTHS = (512, 2048, 8192, 16384)
CHUNK = 512
MB = 2**20


def wrap_layers(model) -> list[ZeroBloatBitWalkHyperAdapter]:
    """Adds sliders to the two output projections of every layer; the LoRA uses other projections."""
    adapters = []
    for layer in model.get_base_model().model.layers:
        for parent, name in ((layer.self_attn, "o_proj"), (layer.mlp, "down_proj")):
            setattr(parent, name, ZeroBloatBitWalkHyperAdapter(getattr(parent, name)))
            adapters.append(getattr(parent, name))
    return adapters


def set_sliders(adapters, sliders: Tensor | None) -> None:
    for a in adapters:
        a.sliders = sliders


def part1(tok, model, adapters, args, rng) -> dict:
    task = Task(tok, "cuda")
    codec = RoPEBitWalkCodec(256, 12).to("cuda")
    held: dict = {}
    while len(held) < args.n_eval + 128:
        held[random_walk(12, rng)] = None
    dev, test = list(held)[:128], list(held)[128:]
    prompt = task.prompt_ids(dev[0], False)
    weights = torch.cuda.memory_allocated()

    def run(arm: str) -> dict:
        lora, hyper = "LoRA" in arm, "sliders" in arm
        model.set_adapter("hyper" if hyper else "soft")
        for a in adapters:
            a.head.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
            torch.nn.init.zeros_(a.head[-1].weight)
            torch.nn.init.zeros_(a.head[-1].bias)
        bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")
        channel = [p for a in adapters for p in a.head.parameters()] if hyper else list(bridge.parameters())
        groups = [{"params": channel, "lr": 1e-3}]
        if lora:
            groups.append({"params": [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad],
                           "lr": 2e-4})  # fmt: skip

        def encode(walks) -> Tensor:
            return codec.pack_int64(torch.tensor(walks, device="cuda"))

        def loss(_: int) -> Tensor:
            walks = []
            while len(walks) < args.batch_size:
                walk = random_walk(12, rng)
                if walk not in held:
                    walks.append(walk)
            ids, labels, mask = task.batch(walks, as_text=False)
            paths = encode(walks)
            if not hyper:
                return forced_latent_alignment_step(
                    model, bridge, codec, paths, ids, labels, mask, len(task.prefix)
                )["loss"]
            v = codec.encode(torch.cat([paths, corrupt_paths(paths)]))
            for a in adapters:
                a.condition(v)
            span = labels.shape[1] - int((labels != -100).any(0).int().argmax()) + 1
            logits = model(
                input_ids=ids.repeat(2, 1), attention_mask=mask.repeat(2, 1), use_cache=False, logits_to_keep=span
            ).logits
            target = labels[:, -span + 1 :]
            clean, corrupt = (x[target != -100].float() for x in logits[:, :-1].chunk(2))
            ce = F.cross_entropy(clean, target[target != -100])
            return ce - 0.1 * symmetric_kl(clean, corrupt).clamp(max=2.0)

        @torch.no_grad()
        def answer(walks) -> list[str]:
            v = codec.encode(encode(walks))
            if hyper:
                for a in adapters:
                    a.condition(v)
            soft = None if hyper else bridge(v)
            return decode(tok, model, [prompt] * len(walks), 26, soft, len(task.suffix))[0]

        def score(walks) -> float:
            outs = [o for i in range(0, len(walks), 64) for o in answer(walks[i : i + 64])]
            return sum(o.strip() == task.answer(w) for o, w in zip(outs, walks)) / len(walks)

        curve = []

        def after(step: int) -> None:
            if step % 100 == 0:
                curve.append({"step": step, "pass": score(dev)})

        set_sliders(adapters, None)
        with nullcontext() if lora else model.disable_adapter():
            torch.cuda.reset_peak_memory_stats()
            log = fit(arm, loss, groups, args.steps1, after=after)
            train_peak = torch.cuda.max_memory_allocated()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            final = score(test)
            eval_peak = torch.cuda.max_memory_allocated()
            answer(test[:1])
            ms = sorted(timed(answer, [w])[1] for w in test[:20])[10]
        set_sliders(adapters, None)
        state = sum(p.numel() * 4 for p in channel)
        if hyper:
            state += sum((a.U.numel() + a.V.numel()) * 4 for a in adapters)
        row = {
            "pass": final,
            "steps_to_95": next((c["step"] for c in curve if c["pass"] >= 0.95), None),
            "channel_params": param_count(channel),
            "lora_params": param_count(groups[1]["params"]) if lora else 0,
            "channel_mb": state / MB,
            "train_vram_mb": train_peak / MB,
            "eval_vram_mb": eval_peak / MB,
            "latency_ms": ms,
            "curve": curve,
            "log": log,
        }
        print(f"  {arm}: pass {final:.1%}, 95% at step {row['steps_to_95']}", flush=True)
        return row

    arms = ["Soft token + LoRA", "Weight sliders + LoRA", "Soft token only", "Weight sliders only"]
    return {"arms": {arm: run(arm) for arm in arms}, "model_mb": weights / MB}


class Streams:
    """Token streams of an exact length: one to four rules, then filler. The query is asked separately."""

    def __init__(self, tok, rng: random.Random):
        self.rng = rng
        self.ids = lambda text: tok(text, add_special_tokens=False).input_ids
        who, did = "Ana Ben Cleo Dan Eva Finn".split(), "closed opened moved checked painted cleaned".split()
        what = "the gate|the boat|a small box|the north door|two chairs|the old lamp".split("|")
        when = "at noon|before lunch|on Monday|after the rain|late at night".split("|")
        self.filler = [self.ids(f" {a} {b} {c} {d}.") for a in who for b in did for c in what for d in when]
        self.digits = [self.ids(str(d))[0] for d in range(10)]
        self.query = {c: self.ids(f"\nQuestion: what is the code for {c}?\nAnswer: the code for {c} is ") for c in COLORS}
        assert len({len(q) for q in self.query.values()}) == 1, "queries must have equal length"

    def batch(self, size: int, length: int, rules: int = 4) -> tuple[Tensor, Tensor, Tensor]:
        rows, queries, targets = [], [], []
        for _ in range(size):
            colors = self.rng.sample(COLORS, rules)
            codes = [self.rng.randrange(10) for _ in colors]
            row = self.ids("Rules:" + "".join(f" The code for {c} is {d}." for c, d in zip(colors, codes)))
            assert len(row) <= length
            while len(row) < length:
                row += self.rng.choice(self.filler)
            pick = self.rng.randrange(rules)
            rows.append(row[:length])
            queries.append(self.query[colors[pick]])
            targets.append(self.digits[codes[pick]])
        return tuple(torch.tensor(x, device="cuda") for x in (rows, queries, targets))


def part2(tok, model, adapters, args, rng) -> dict:
    streams = Streams(tok, rng)
    body = model.get_base_model().model
    d = body.config.hidden_size
    context = RecurrentBitWalkHyperContext(d).to("cuda")
    suffix = torch.tensor([streams.ids("\nSummary of the rules so far:")], device="cuda")
    set_sliders(adapters, None)
    weights = torch.cuda.memory_allocated()

    def read(ids: Tensor, chunk: int = CHUNK) -> Tensor:
        def encode_chunk(x: Tensor) -> Tensor:
            x = torch.cat([x, suffix.expand(len(x), -1)], 1)
            return body(input_ids=x, use_cache=False).last_hidden_state[:, -1:]

        set_sliders(adapters, None)
        return context.stream(encode_chunk, ids, adapters, chunk)

    def ask(query: Tensor, cache=None) -> Tensor:
        return model(input_ids=query, past_key_values=cache, use_cache=cache is not None, logits_to_keep=1).logits[:, -1]

    def limits(step: int) -> tuple[int, int]:
        """Rules and stream length for a step. Starting with four rules in long streams, the sliders learn nothing."""
        progress = min(1.0, step / (0.6 * args.steps2))
        return rng.randint(1, 1 + round(3 * progress)), 64 * 2 ** round(5 * progress)

    def recurrent_loss(step: int) -> Tensor:
        rules, longest = limits(step)
        n, chunk = rng.choice([(n, c) for n in (1, 2, 4, 8) for c in (64, 128, 256, 512) if n * c <= longest])
        ids, query, target = streams.batch(min(32, args.tokens // (n * chunk)), n * chunk, rules)
        read(ids, chunk)
        loss = F.cross_entropy(ask(query).float(), target)
        return loss

    def kv_loss(step: int) -> Tensor:
        rules, longest = limits(step)
        length = rng.choice([n for n in (64, 128, 256, 512, 1024, 2048) if n <= longest])
        ids, query, target = streams.batch(min(32, args.tokens // length), length, rules)
        return F.cross_entropy(ask(torch.cat([ids, query], 1)).float(), target)

    logs = {}
    for name, loss in (("recurrent", recurrent_loss), ("kv", kv_loss)):
        model.set_adapter(name)
        set_sliders(adapters, None)
        groups = [{"params": [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad], "lr": 2e-4}]
        if name == "recurrent":
            groups.append({"params": list(context.parameters()), "lr": 1e-3})
        torch.cuda.reset_peak_memory_stats()
        logs[name] = fit(name, loss, groups, args.steps2)
        logs[name + "_train_vram_mb"] = torch.cuda.max_memory_allocated() / MB
        torch.cuda.empty_cache()

    def load_recurrent(ids: Tensor):
        read(ids)

    def load_nothing(ids: Tensor):
        set_sliders(adapters, None)

    def load_kv(ids: Tensor):
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values

    arms = {
        "Recurrent sliders, 32 numbers": ("recurrent", load_recurrent),
        "Full KV cache, trained": ("kv", load_kv),
        "Full KV cache, no training": (None, load_kv),
        "Control: no memory": ("recurrent", load_nothing),
    }
    rows = []
    for arm, (adapter, load) in arms.items():
        if adapter:
            model.set_adapter(adapter)
        set_sliders(adapters, None)
        with torch.no_grad(), nullcontext() if adapter else model.disable_adapter():
            for length in LENGTHS:
                streams.rng = random.Random(args.seed + 1000 + length)  # the same streams for every arm
                size, right = max(1, 16384 // length // 2), {1: 0, 4: 0}
                for rules in right:
                    for i in range(0, args.n_streams, size):
                        ids, query, target = streams.batch(min(size, args.n_streams - i), length, rules)
                        right[rules] += int((ask(query, load(ids)).argmax(-1) == target).sum())
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                load_ms, ask_ms = [], []
                for _ in range(8):
                    ids, query, _t = streams.batch(1, length)
                    cache, ms = timed(load, ids)
                    load_ms.append(ms)
                    ask_ms.append(timed(ask, query, cache)[1])
                    del cache
                rows.append({
                    "arm": arm, "length": length,
                    "accuracy": right[4] / args.n_streams, "one_rule": right[1] / args.n_streams,
                    "vram_mb": torch.cuda.max_memory_allocated() / MB,
                    "read_ms": sorted(load_ms)[4], "query_ms": sorted(ask_ms)[4],
                })  # fmt: skip
                print(f"  {rows[-1]}", flush=True)
    set_sliders(adapters, None)
    return {"rows": rows, "model_mb": weights / MB, "logs": logs, "context_params": param_count(context.parameters())}


def report(record: dict) -> str:
    lines = ["# Weight sliders: plan channel and long-context memory", ""]
    if "part1" in record:
        lines += [
            "## Sliders against the soft token (12-move plans, unseen)",
            "",
            "| Arm | Pass@1 | Steps to 95% (dev) | Channel parameters | LoRA parameters | Channel size (MB) "
            "| Peak training VRAM (MB) | Peak eval VRAM (MB) | Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        lines += [
            f"| {a} | {r['pass']:.1%} | {r['steps_to_95'] or 'not reached'} | {r['channel_params']:,} "
            f"| {r['lora_params']:,} | {r['channel_mb']:.1f} | {r['train_vram_mb']:.0f} | {r['eval_vram_mb']:.0f} "
            f"| {r['latency_ms']:.0f} |"
            for a, r in record["part1"]["arms"].items()
        ]
        a = record["part1"]["args"]
        lines += ["", f"{a['n_eval']} test plans, {a['steps1']} steps x batch {a['batch_size']}, seed {a['seed']}.", ""]
    if "part2" in record:
        lines += [
            "## Rules from the first chunk, asked at the end",
            "",
            "| Arm | Context tokens | Retention, 4 rules | Retention, 1 rule | Peak VRAM (MB) | Read + query (ms) | Query after reading (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        lines += [
            f"| {r['arm']} | {r['length']:,} | {r['accuracy']:.1%} | {r['one_rule']:.1%} | {r['vram_mb']:.0f} "
            f"| {r['read_ms'] + r['query_ms']:.0f} | {r['query_ms']:.0f} |"
            for r in record["part2"]["rows"]
        ]
        a = record["part2"]["args"]
        lines += [
            "",
            f"Chance is 10%. The model alone takes {record['part2']['model_mb']:.0f} MB of the VRAM. "
            f"{a['n_streams']} streams per length, {a['steps2']} steps x at most {a['tokens']} tokens, training streams "
            f"grow from one rule in 64 tokens to four rules in 2,048, seed {a['seed']}.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--parts", type=int, nargs="*", default=[1, 2])
    parser.add_argument("--n_eval", type=int, default=128)
    parser.add_argument("--steps1", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--steps2", type=int, default=6000)
    parser.add_argument("--tokens", type=int, default=4096, help="most stream tokens per training step in part 2")
    parser.add_argument("--n_streams", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true")
    parser.add_argument("--out", default="results/hypernet_and_context")
    args = parser.parse_args()
    out = out_path(args.out)
    old = Path(f"{out}.json")
    record = json.loads(old.read_text()) if old.exists() else {}
    tok, model = load_lm(args.model_id, ["soft", "hyper", "recurrent", "kv"], args.allow_download)
    adapters = wrap_layers(model)
    for n, part in ((1, part1), (2, part2)):
        if n in args.parts:
            torch.manual_seed(args.seed)
            record[f"part{n}"] = part(tok, model, adapters, args, random.Random(args.seed)) | {"args": vars(args)}
            save(out, record, report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    begin = time.time()
    main()
    print(f"Total {time.time() - begin:.0f}s")
