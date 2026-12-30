"""Does the meaning of an English sentence survive in a few int64 numbers?

A frozen LLM reads a sentence such as "Twice a number plus five equals seventeen." or the equation itself. The codec turns that
into N int64 codes, and the LLM, now with a LoRA, writes the equation or a different English sentence from the codes alone. The
English comes from meanings.py, which also reads it back exactly, so no model judges the results.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import collate, encode, finished_arms, fit, keep_weights, load_lm, out_path, param_count, save  # noqa: E402
from meanings import DEMO, Meaning, draw, equation, parse, say, solution, split  # noqa: E402
from textplans import versus  # noqa: E402
from thoughts import Batch, Lab  # noqa: E402

from bitwalk.fsq_language import bit_usage_loss  # noqa: E402
from bitwalk.semantic_codec import SemanticCodec  # noqa: E402

DEPTHS = 5  # operations in training
MATHS, ENGLISH = "\nEquation: ", "\nEnglish: "
BF16 = {"device_type": "cuda", "dtype": torch.bfloat16}  # the codec's weights stay float32


class Arm(NamedTuple):
    registers: int  # 0: no codec, the LLM reads the text itself
    snap: bool = True
    other: bool = True  # English targets are another wording than the input


ARMS = {
    "1 int64": Arm(1), "2 int64": Arm(2), "4 int64": Arm(4), "4 free vectors": Arm(4, snap=False),
    "4 int64, never asked for another wording": Arm(4, other=False), "Text: the LLM reads the input itself": Arm(0),
}  # fmt: skip
COLUMNS = {"valid": "Validation", "new": "New equations", "wording": "Unseen wordings", "deep": "6 operations, trained on 1-5"}
SCORES = {"maths": "English to equation", "same_x": "English to an equation with the same x", "english": "English to other English",
          "pair": "Two wordings, same right equation", "back": "Equation to English", "swapped": "Control: equation from another sentence's codes"}  # fmt: skip


def meaning(rng: random.Random, part: str, depth: int | None = None) -> Meaning:
    while split(m := draw(rng, depth or rng.randint(1, DEPTHS))) != part:
        pass
    return m


def column(name: str, n: int) -> list[tuple[Meaning, str, str]]:
    """``n`` different equations, each with two different wordings."""
    rng, rows = random.Random(f"test {name}"), {}
    while len(rows) < n:
        m = meaning(rng, "valid" if name == "valid" else "test", DEPTHS + 1 if name == "deep" else None)
        a = b = say(rng, m, name == "wording")
        while b == a:
            b = say(rng, m, name == "wording")
        rows.setdefault(equation(m), (m, a, b))
    return list(rows.values())


class Bench:
    """The LLM with one LoRA per arm, and the codecs that belong to them."""

    def __init__(self, model_id: str, allow_download: bool = False, arms: dict[str, Arm] = ARMS):
        self.tok, self.model = load_lm(model_id, [f"arm{i}" for i in range(len(arms))], allow_download)
        self.lab, self.arms = Lab(self.tok, self.model), arms
        rng = random.Random("words")
        texts = [t for i in range(4000) for m in [meaning(rng, "train")] for t in (say(rng, m), equation(m))]
        used = sorted({t for ids in encode(self.tok, texts) for t in ids})
        self.words = self.lab.embed.weight[used].detach().float()

    def use(self, name: str) -> None:
        self.model.set_adapter(f"arm{list(self.arms).index(name)}")

    def lora(self) -> dict[str, Tensor]:
        """The weights of the LoRA in use."""
        return {n: p for n, p in self.model.named_parameters() if p.requires_grad}

    def codec(self, arm: Arm) -> SemanticCodec | None:
        return SemanticCodec(self.lab.embed.weight, arm.registers, snap=arm.snap, words=self.words) if arm.registers else None

    def look(self, codec: SemanticCodec, texts: list[str]):
        """One pass of the LLM without its LoRA, then the codes."""
        ids, _, mask = collate(encode(self.tok, texts), [[]] * len(texts), self.lab.eos)
        with torch.no_grad(), self.model.disable_adapter():
            hidden = self.lab.core.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        with torch.autocast(**BF16):
            return codec.encode(hidden, self.lab.embed(ids).detach(), mask)

    def tail(self, tag: str, targets: list[str]) -> tuple[Tensor, Tensor]:
        start = encode(self.tok, [tag])[0]
        rows = [[*x, self.lab.eos] for x in encode(self.tok, targets)]
        wide = max(map(len, rows))
        ids = [start + r + [self.lab.eos] * (wide - len(r)) for r in rows]
        labels = [[-100] * len(start) + r + [-100] * (wide - len(r)) for r in rows]
        return torch.tensor(ids, device="cuda"), torch.tensor(labels, device="cuda")

    def prompt(self, texts: list[str]) -> Batch:
        ids, _, mask = collate(encode(self.tok, texts), [[]] * len(texts), self.lab.eos)
        return Batch(ids, mask, mask, [], [])

    @torch.no_grad()
    def write(self, tag: str, soft: Tensor | None, texts: list[str] | None = None, most: int = 90) -> list[str]:
        """What the LLM writes after the soft tokens or, without a codec, after the text itself."""
        n = len(soft) if texts is None else len(texts)
        start = self.lab.embed(torch.tensor([encode(self.tok, [tag])[0]], device="cuda")).expand(n, -1, -1)
        b = None if texts is None else self.prompt(texts)
        soft = start if soft is None else torch.cat([soft.to(start.dtype), start], 1)
        return [t.strip() for t in self.lab.write(b, b and b.mask, soft, most, ask=False)[0]]

    def train(self, name: str, steps: int, batch: int, balance: float, seed: int) -> tuple[SemanticCodec | None, list[dict]]:
        arm, rng = self.arms[name], random.Random(f"train {seed}")  # every arm sees the same meanings
        torch.manual_seed(seed)
        self.use(name)
        self.model.train()
        codec = self.codec(arm)

        def loss(_: int) -> Tensor:
            sources, others, maths = [], [], []
            for _ in range(batch):
                m = meaning(rng, "train")
                a, b, flip = say(rng, m), say(rng, m), rng.random() < 0.25
                sources.append(equation(m) if flip else a)
                others.append(b if arm.other or flip else a)
                maths.append(equation(m))
            total, state = 0, None
            if codec is not None:
                state = self.look(codec, sources)
                with torch.autocast(**BF16):
                    soft = codec.decode(state.v[:, 0])
            for tag, targets in ((MATHS, maths), (ENGLISH, others)):
                tail, labels = self.tail(tag, targets)
                b = None if codec is not None else self.prompt(sources)
                value = self.lab.read(b, b and b.mask, None if codec is None else soft, tail, labels)
                total = total + value * len(labels) / (labels != -100).sum()  # per token
            return total + (balance * bit_usage_loss(state.bits) if codec is not None and arm.snap else 0)

        groups = [{"params": list(self.lora().values()), "lr": 2e-4, "clip": "llm"}]
        if codec is not None:
            groups += [{"params": list(codec.parameters()), "lr": 4e-4, "warmup": 200, "clip": "codec"}]
        return codec, fit(name, loss, groups, steps)

    @torch.no_grad()
    def evaluate(self, name: str, codec: SemanticCodec | None, rows: list, size: int = 128) -> dict:
        """A pass or fail per row for every score, and how many bits differ between codes."""
        self.use(name)
        self.model.eval()
        out, near, far = {k: [] for k in SCORES}, [], []
        for i in range(0, len(rows), size):
            meanings, a, b = zip(*rows[i : i + size])
            truth = [equation(m) for m in meanings]
            if codec is None:
                write = lambda tag, texts: self.write(tag, None, list(texts))  # noqa: E731
                first, second, swapped = write(MATHS, a), write(MATHS, b), None
                english, back = write(ENGLISH, a), write(ENGLISH, truth)
            else:
                codec.eval()
                states = [self.look(codec, list(x)) for x in (a, b, truth)]
                with torch.autocast(**BF16):
                    one, two, three = (codec.decode(s.v[:, 0]) for s in states)
                first, second, swapped = self.write(MATHS, one), self.write(MATHS, two), self.write(MATHS, one.roll(1, 0))
                english, back = self.write(ENGLISH, one), self.write(ENGLISH, three)
                if codec.snap:
                    bits = [s.bits.flatten(1) > 0.5 for s in states[:2]]
                    near.append((bits[0] != bits[1]).float().mean(1))
                    far.append((bits[0] != bits[0].roll(1, 0)).float().mean(1))
            x = [solution(t) for t in truth]
            out["maths"] += [g == t for g, t in zip(first, truth)]
            out["same_x"] += [solution(g) == t for g, t in zip(first, x)]
            out["english"] += [parse(g) == m for g, m in zip(english, meanings)]
            out["pair"] += [g == h == t for g, h, t in zip(first, second, truth)]
            out["back"] += [parse(g) == m for g, m in zip(back, meanings)]
            out["swapped"] += [g == t for g, t in zip(swapped, truth)] if swapped else []
        if near:
            out["bits"] = [torch.cat(near).mean().item(), torch.cat(far).mean().item()]
        out["sample"] = [[a[0], truth[0], first[0], english[0]]]
        return out

    @torch.no_grad()
    def demo(self, name: str, codec: SemanticCodec) -> list[dict]:
        """The two sentences from the first idea of this codec."""
        texts = ["Twice a number plus five equals seventeen.", "Five added to two times a number is seventeen."]
        self.use(name)
        self.model.eval()
        codec.eval()
        state = self.look(codec, texts)
        with torch.autocast(**BF16):
            soft = codec.decode(state.v[:, 0])
        got = zip(texts, state.codes[:, 0].tolist(), self.write(MATHS, soft), self.write(ENGLISH, soft))
        return [{"text": t, "codes": c, "maths": m, "english": e} for t, c, m, e in got]


def share(x: list) -> float:
    return sum(x) / len(x)


def chosen(results: dict) -> str | None:
    """The fewest codes that keep 90% of the meanings of the validation sentences."""
    fits = lambda r: min(share(r["valid"]["maths"]), share(r["valid"]["english"])) >= 0.9  # noqa: E731
    return next((n for n in ("1 int64", "2 int64", "4 int64") if n in results and fits(results[n])), None)


def report(record: dict) -> str:
    a, results, lines = record["args"], record["results"], []
    for key in ("new", "wording", "deep", "valid"):
        shown = [s for s in SCORES if any(r[key][s] for r in results.values())]
        lines += [f"## {COLUMNS[key]}", "", "| Arm | " + " | ".join(SCORES[s] for s in shown) + " | Bits that differ, same meaning / other meaning |", "|---|" + "---:|" * (len(shown) + 1)]
        for name, r in results.items():
            cells = [f"{share(r[key][s]):.1%}" if r[key][s] else "" for s in shown]
            bits = "{:.1%} / {:.1%}".format(*r[key]["bits"]) if "bits" in r[key] else ""
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {bits} |")
        lines.append("")
    best = chosen(results)
    if best is None:
        lines += ["**Stop rule:** no number of codes kept 90% of the validation meanings, so reasoning on codes is not tested."]
    else:
        r = results[best]["new"]
        maths, english, swapped = (share(r[s]) for s in ("maths", "english", "swapped"))
        passed = maths >= 0.9 and english >= 0.9 and swapped < 0.05
        lines += [f"**Stop rule: {'passed' if passed else 'failed'}.** \"{best}\" is the smallest that kept 90% on validation. On new equations: {maths:.1%} to equations, "
                  f"{english:.1%} to English, {swapped:.1%} with another sentence's codes. Needed: 90%, 90%, below 5%."]  # fmt: skip
    lines += ["", "Paired differences, English to equation:", ""]
    for key in ("new", "wording", "deep"):
        for other in ("4 free vectors", "4 int64, never asked for another wording", "Text: the LLM reads the input itself"):
            if {"4 int64", other} <= {*results}:
                lines.append(versus(f"{COLUMNS[key]}: 4 int64", results["4 int64"][key]["maths"], other, results[other][key]["maths"]))
    lines += ["", f"## Two wordings of {DEMO}, never in training", ""]
    for name, r in results.items():
        for d in r.get("demo", []):
            lines.append(f"- {name}: \"{d['text']}\" → `{d['codes'] if any(d['codes']) else 'free vectors'}` → `{d['maths']}` and \"{d['english']}\"")
    minutes = sum(x[-1]["seconds"] for x in record["train_log"].values()) / 60
    lines += [
        "",
        f"{a['n_eval']} different equations per column, none of them in training; every score needs the whole output to be right. English output counts if meanings.py reads exactly the right "
        "equation from it. The sentences come from a fixed set of wordings, so this says nothing about free English. The free vectors hold 256 numbers each instead of 64 bits.",
        f"{a['steps']} steps x {a['batch']} per arm on the same meanings; {a['model_id']}, frozen when it reads, one LoRA per arm when it writes; codec {record['parameters'] / 1e6:.1f} million weights; "
        f"seed {a['seed']}; {minutes:.0f} minutes of training.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n_eval", type=int, default=1000, help="equations per column")
    parser.add_argument("--balance", type=float, default=0.02, help="weight of the bit usage loss")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/semantic_codec", help="output path without extension")
    args = parser.parse_args()
    if args.n_eval % 128 == 1:
        parser.error("--n_eval would leave one sentence alone, with nobody to swap codes with")
    dest = out_path(args.out)
    folder = ROOT / "checkpoints" / dest.name
    results, logs = finished_arms(dest, vars(args))
    if not results:
        keep_weights(folder / f"arm{len(ARMS) - 1}.pt")
    folder.mkdir(parents=True, exist_ok=True)
    bench = Bench(args.model_id, args.allow_download)
    record = {"args": vars(args), "results": results, "train_log": logs, "parameters": param_count(bench.codec(Arm(4)).parameters())}
    tests = {c: column(c, args.n_eval) for c in COLUMNS}
    for i, name in enumerate(ARMS):
        if name in results:
            continue
        torch.cuda.reset_peak_memory_stats()
        codec, logs[name] = bench.train(name, args.steps, args.batch, args.balance, args.seed)
        torch.save({"lora": bench.lora(), "codec": codec and codec.state_dict()}, folder / f"arm{i}.pt")
        begin = time.time()
        results[name] = {c: bench.evaluate(name, codec, rows) for c, rows in tests.items()}
        if codec is not None:
            results[name]["demo"] = bench.demo(name, codec)
        results[name]["mb"] = torch.cuda.max_memory_reserved() / 2**20
        shown = {c: {s: round(share(v), 3) for s, v in r.items() if s in SCORES and v} for c, r in results[name].items() if c in COLUMNS}
        print(f"  {name}: {shown}, {results[name]['mb']:.0f} MB, tests {time.time() - begin:.0f} s", flush=True)
        save(dest, record)
        torch.cuda.empty_cache()
    text = report(record)
    save(dest, record, "# English and maths through int64 codes\n\n" + text)
    print("\n" + text)


if __name__ == "__main__":
    main()
