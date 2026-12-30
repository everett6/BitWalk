"""Long-context rules again: 8 key-value nodes per 512-token chunk against 32 sliders and the full KV cache.

The rules stand in the first chunk (as in bench_hypernet_and_context.py) or are spread over the whole stream. Every
memory is asked for one rule at the end.
"""

from __future__ import annotations

import argparse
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
from bench_hypernet_and_context import CHUNK, COLORS, MB, Streams, set_sliders, wrap_layers  # noqa: E402
from common import finished_arms, fit, keep_weights, load_lm, out_path, save, timed  # noqa: E402

from bitwalk import KVNodeGraph, RecurrentBitWalkHyperContext  # noqa: E402

LENGTH, RULES = 32 * CHUNK, (1, 4, 8)
PLACES = {"first": "rules in the first chunk", "spread": "rules spread over the stream"}


class SpreadStreams(Streams):
    def spread(self, size: int, length: int, rules: int) -> tuple[Tensor, Tensor, Tensor]:
        """Like ``batch``, but every rule stands between two random filler sentences."""
        rows, queries, targets = [], [], []
        for _ in range(size):
            colors = self.rng.sample(COLORS, rules)
            codes = [self.rng.randrange(10) for _ in colors]
            facts = [self.ids(f" The code for {c} is {d}.") for c, d in zip(colors, codes)]
            text, total = [], sum(map(len, facts))
            while total < length:
                text.append(self.rng.choice(self.filler))
                total += len(text[-1])
            for fact in facts:  # never last, so cutting to length only cuts filler
                text.insert(self.rng.randrange(len(text)), fact)
            pick = self.rng.randrange(rules)
            rows.append(sum(text, [])[:length])
            queries.append(self.query[colors[pick]])
            targets.append(self.digits[codes[pick]])
        return tuple(torch.tensor(x, device="cuda") for x in (rows, queries, targets))


def report(record: dict) -> str:
    a, results = record["args"], record["results"]
    lines = [
        f"# Key-value node graph: rules kept over {LENGTH:,} tokens",
        "",
        "| Memory | Place of the rules | 1 rule | 4 rules | 8 rules | Memory size (MB) | Peak VRAM (MB) | Read (ms) | Query (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, r in results.items():
        for place, name in PLACES.items():
            cells = " | ".join(f"{r[place][str(n)]:.1%}" for n in RULES)
            lines.append(
                f"| {arm} | {name} | {cells} | {r['memory_mb']:.2f} | {r['vram_mb']:.0f} | {r['read_ms']:.0f} | {r['query_ms']:.0f} |"
            )
    return "\n".join(lines) + (
        f"\n\nChance is 10%. {a['n_streams']} streams per cell, one question each. Peak VRAM is for one stream and includes the "
        f"model ({record['model_mb']:.0f} MB). Training: {a['steps']} steps for the sliders, {a['graph_steps']} for each graph, at most {a['tokens']} "
        f"tokens per step, up to 8 rules and streams of at most 4,096 tokens, both places mixed; seed {a['seed']}. "
        "A chunk border can cut through a spread rule.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6000, help="training steps of the sliders, as in the older benchmark")
    parser.add_argument("--graph_steps", type=int, default=3000, help="training steps of each graph")
    parser.add_argument("--tokens", type=int, default=4096, help="most stream tokens per training step")
    parser.add_argument("--n_streams", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/kv_graph")
    args = parser.parse_args()
    dest = out_path(args.out)
    results, logs = finished_arms(dest, vars(args))
    if not results:  # not an interrupted run that goes on
        keep_weights(ROOT / "checkpoints" / dest.name / "sliders.pt")

    tok, model = load_lm(args.model_id, ["sliders", "graph", "graph_no_edges"])
    adapters = wrap_layers(model)
    body = model.get_base_model().model
    context = RecurrentBitWalkHyperContext(body.config.hidden_size).to("cuda")
    memories = {name: KVNodeGraph(body.config, args.k, edges=name == "graph").to("cuda") for name in ("graph", "graph_no_edges")}
    model_mb = torch.cuda.memory_allocated() / MB
    rng = random.Random(args.seed)
    streams = SpreadStreams(tok, rng)
    suffix = torch.tensor([streams.ids("\nSummary of the rules so far:")], device="cuda")

    def encode_chunk(x: Tensor) -> Tensor:
        return body(input_ids=torch.cat([x, suffix.expand(len(x), -1)], 1), use_cache=False).last_hidden_state[:, -1:]

    def read_sliders(ids: Tensor, chunk: int = CHUNK, **_) -> None:
        """The memory stays in the adapters, so there is no cache to return."""
        set_sliders(adapters, None)
        context.stream(encode_chunk, ids, adapters, chunk)

    def ask_plain(query: Tensor, cache, length: int) -> Tensor:
        return model(input_ids=query, past_key_values=cache, use_cache=cache is not None, logits_to_keep=1).logits[:, -1]

    def reader(name: str, **options):
        return lambda ids, chunk=CHUNK, soft=False: memories[name].read(body, ids, chunk, soft, **options)

    def ask_graph(query: Tensor, graph, length: int) -> Tensor:
        return KVNodeGraph.ask(model, graph[0], query, length, graph[1])

    def read_all(ids: Tensor):
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values

    # name: LoRA, read, ask, parameters to train besides the LoRA (None: use the LoRA as it is)
    arms = {
        "Full KV cache, no training": (None, read_all, ask_plain, None),
        "KV node graph, no edges": ("graph_no_edges", reader("graph_no_edges"), ask_graph, memories["graph_no_edges"]),
        "KV node graph + BitWalk edges": ("graph", reader("graph"), ask_graph, memories["graph"]),
        "Control: same graph, random nodes": ("graph", reader("graph", at_random=True), ask_graph, None),
        "Recurrent sliders, 32 numbers": ("sliders", read_sliders, ask_plain, context),
        "Control: no memory": ("sliders", lambda ids: None, ask_plain, None),
    }

    def make_loss(read, ask, graph: bool, steps: int):
        def loss(step: int) -> Tensor:
            # Starting with many rules in long streams, the sliders learn nothing; every memory gets the same schedule.
            progress = min(1.0, step / (0.6 * steps))
            longest = 64 * 2 ** round(6 * progress)
            n, chunk = rng.choice([(n, c) for n in (1, 2, 4, 8) for c in (64, 128, 256, 512) if n * c <= longest])
            length = n * chunk
            rules = min(rng.randint(1, 1 + round(7 * progress)), length // 16)  # as many as fit
            make = rng.choice([streams.batch, streams.spread])
            ids, query, target = make(min(32, args.tokens // length), length, rules)
            # The gate learns on even steps, where it only weights the tokens; the edges learn on odd steps.
            memory = read(ids, chunk, soft=graph and step % 2 == 0)
            return F.cross_entropy(ask(query, memory, length).float(), target)

        return loss

    for arm, (lora, read, ask, train) in arms.items():
        if arm in results:
            continue
        set_sliders(adapters, None)
        if lora:
            model.set_adapter(lora)
        checkpoint = ROOT / "checkpoints" / dest.name / f"{lora}.pt"
        if train is not None:
            torch.manual_seed(args.seed)
            rng.seed(args.seed)
            streams.rng = rng
            learn = {n: p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad}
            groups = [{"params": list(learn.values()), "lr": 2e-4}, {"params": list(train.parameters()), "lr": 1e-3}]
            steps = args.graph_steps if ask is ask_graph else args.steps
            logs[arm] = fit(arm, make_loss(read, ask, ask is ask_graph, steps), groups, steps)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"lora": learn, "memory": train.state_dict()}, checkpoint)
            torch.cuda.empty_cache()
        elif lora and checkpoint.exists():  # after a restart
            state = torch.load(checkpoint)
            model.load_state_dict(state["lora"], strict=False)
            (context if lora == "sliders" else memories[lora]).load_state_dict(state["memory"])
        row = {}
        with torch.no_grad(), nullcontext() if lora else model.disable_adapter():
            for place, make in (("first", streams.batch), ("spread", streams.spread)):
                row[place] = {}
                for rules in RULES:
                    streams.rng = random.Random(args.seed + 1000 + rules)  # the same streams for every arm
                    right = 0
                    for i in range(0, args.n_streams, 2):
                        set_sliders(adapters, None)
                        ids, query, target = make(2, LENGTH, rules)
                        right += int((ask(query, read(ids), LENGTH).argmax(-1) == target).sum())
                    row[place][str(rules)] = right / args.n_streams
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(8):
                set_sliders(adapters, None)
                ids, query, _t = streams.batch(1, LENGTH, 4)
                before = torch.cuda.memory_allocated()
                memory, read_ms = timed(read, ids)
                row["memory_mb"] = (torch.cuda.memory_allocated() - before) / MB
                times.append((read_ms, timed(ask, query, memory, LENGTH)[1]))
                del memory
            row["vram_mb"] = torch.cuda.max_memory_allocated() / MB
            row["read_ms"], row["query_ms"] = (sorted(t)[4] for t in zip(*times))
        results[arm] = row
        print(f"  {arm}: {row}", flush=True)
        save(dest, {"args": vars(args), "results": results, "train_log": logs})
    record = {"args": vars(args), "results": results, "train_log": logs, "model_mb": model_mb}
    save(dest, record, report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    begin = time.time()
    main()
    print(f"Total {time.time() - begin:.0f}s")
