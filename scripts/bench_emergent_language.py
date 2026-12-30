"""Can the LLM invent its own 64-bit language for hidden thoughts, and does tying it to written steps help?

Tasks: follow a map (chain), add up numbers that wrap at 10 on the way (sums), and name the Triton kernel that PyTorch's
compiler makes of a real module (kernels, one thought per 8 tokens of the compiler's notes). Every thinking arm starts from
written steps that are taken away one by one. Then the question is hidden from everything after the first thought, and in
"kernels" the answer is written from the thoughts alone, so what they do not hold is lost.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import thoughts as tasks  # noqa: E402
from common import Stages, finished_arms, fit, load_lm, out_path, save  # noqa: E402
from thoughts import Batch, Lab, Row, Words, pieces, said, same  # noqa: E402

from bitwalk.bridge import BitWalkSoftTokenBridge  # noqa: E402
from bitwalk.fsq_language import LearnedBitWalkFSQ, RunningNorm, bit_usage_loss  # noqa: E402

LONGEST = 12  # steps seen in training
HOPS = {"chain": (4, 8, 12, 16, 32), "sums": (4, 8, 12, 16, 32), "kernels": (1, 2, 3, 4, 5)}
ARMS = ("direct_answer", "text_cot", "coconut_free_vector", "bitwalk_emergent_no_rosetta", "bitwalk_emergent_rosetta")


class Thinker(nn.Module):
    """Last hidden state -> next input vector, through 64 learned bits or through 256 free numbers."""

    def __init__(self, embedding: Tensor, arm: str, words: Words):
        super().__init__()
        free, d = arm == "coconut_free_vector", 256
        self.norm = RunningNorm(embedding.shape[1])
        self.free = nn.Linear(embedding.shape[1], d) if free else None
        named = words.vectors if arm == "bitwalk_emergent_rosetta" else None
        self.fsq = None if free else LearnedBitWalkFSQ(embedding.shape[1], d, named, words.tokens)
        self.bridge = BitWalkSoftTokenBridge(d, embedding)
        self.to(embedding.device)

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor | None]:
        """(n, d_llm) -> soft token (n, 1, d_llm) and the bits (n, 64), or None for free vectors"""
        hidden = self.norm(hidden)
        if self.fsq is None:
            return self.bridge(self.free(hidden)), None
        v, _, bits, _ = self.fsq(hidden)
        return self.bridge(v), bits


def think(lab: Lab, thinker: Thinker, b: Batch, mask: Tensor, n: int) -> tuple[Tensor, Tensor | None, object, Tensor]:
    """``n`` thoughts after the prompt: soft tokens (rows, n, d_llm), bits (rows, n, 64), and the LLM output with its cache and mask.

    ``mask`` holds from the first thought on.
    """
    out = lab.core.model(input_ids=b.ids, attention_mask=b.mask, use_cache=True)
    soft, bits = [], []
    for i in range(n):
        s, x = thinker(out.last_hidden_state[:, -1])
        soft.append(s.to(lab.embed.weight.dtype))
        bits.append(x)
        seen = nn.functional.pad(mask, (0, i + 1), value=1)
        out = lab.core.model(inputs_embeds=soft[-1], past_key_values=out.past_key_values, attention_mask=seen, use_cache=True)
    return torch.cat(soft, 1), None if bits[0] is None else torch.stack(bits, 1), out, seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n_eval", type=int, default=256, help="unseen problems per task and number of steps")
    parser.add_argument("--tasks", nargs="+", default=list(HOPS), choices=list(HOPS))
    parser.add_argument("--rate", type=float, default=0.25, help="factor on the learning rates of the thinking arms")
    parser.add_argument("--balance", type=float, default=0.1, help="weight of the bit usage loss")
    parser.add_argument("--rosetta", type=float, default=0.5, help="weight of the Rosetta loss")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/emergent_language", help="output path without extension")
    args = parser.parse_args()
    if args.n_eval % 64 == 1:
        parser.error("--n_eval would leave one problem alone, with nobody to swap thoughts with")
    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, [f"{t}_{a}" for t in args.tasks for a in ARMS], args.allow_download)
    lab = Lab(tok, model)
    book = tasks.kernels(tok) if "kernels" in args.tasks else None

    def problems(task: str, rng: random.Random, n: int, hops: int, test: bool = False) -> list[Row]:
        if task != "kernels":
            return [getattr(tasks, task)(rng, hops) for _ in range(n)]
        rows = book[test][hops]
        return rng.sample(rows, min(n, len(rows))) if test else rng.choices(rows, k=n)

    def lengths(task: str) -> tuple[list[int], list[int]]:
        """Numbers of steps in training and how often each is drawn; real modules keep their natural mix."""
        if task != "kernels":
            return list(range(1, LONGEST + 1)), [1] * LONGEST
        return list(book[0]), [len(x) for x in book[0].values()]

    def vocabulary(task: str) -> Words:
        rng, (ks, _) = random.Random("words"), lengths(task)
        return Words(lab, [r for x in book[0].values() for r in x] if task == "kernels" else problems(task, rng, 300, max(ks)))

    def train(task: str, arm: str, words: Words) -> tuple[Thinker | None, list[dict]]:
        torch.manual_seed(args.seed)
        rng, (ks, often) = random.Random(f"train {args.seed}"), lengths(task)  # every arm sees the same problems
        thinks = arm not in ARMS[:2]
        thinker, stages = Thinker(lab.embed.weight, arm, words) if thinks else None, Stages(max(ks) if thinks else 0)
        model.set_adapter(f"{task}_{arm}")
        model.train()

        (parts, size), plain = pieces(task, args.batch), []

        def loss(piece: int) -> Tensor:
            k = rng.choices(ks, often)[0]
            b = lab.pack(problems(task, rng, size, k))
            if not thinks:
                return lab.read(b, b.mask, None, *lab.tail(b, k if arm == "direct_answer" else 0)) / (1 if arm == "direct_answer" else k + 1)
            gone = min(k, stages.now)
            alone = task == "kernels"
            soft = bits = None
            if gone:
                soft, bits, out, seen = think(lab, thinker, b, b.mask if alone else b.hidden, gone)
            write = (lambda *x: lab.follow(out, seen, *x)) if gone else (lambda *x: lab.read(b, b.mask, None, *x))
            tail, labels = lab.tail(b, gone)
            if alone:  # steps are written with the module in sight, the answer without it
                written, steps = lab.tail(b, gone, answer=False)
                value = write(written, steps) if gone < k else 0
                only_answer = labels.clone()
                only_answer[:, : steps.shape[1]][steps[:, : labels.shape[1]] != -100] = -100
                value = value + lab.read(None, None, soft, tail, only_answer)
            else:
                value = write(tail, labels)
            value = value / (k - gone + 1)  # per step, so that easy words in between do not hide a wrong one
            plain.append(value.item())
            if len(plain) % parts == 0:
                stages.update(piece // parts + 1, sum(plain[-parts:]) / parts)
            if bits is not None:
                value = value + args.balance * bit_usage_loss(bits)
                if thinker.fsq.rosetta is not None:
                    value = value + args.rosetta * thinker.fsq.rosetta_loss(bits, words.rows(b)[:, :gone])
            return value

        rate = args.rate if thinks else 1.0
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4 * rate}]
        if thinks:
            groups.append({"params": list(thinker.parameters()), "lr": 1e-3 * rate})
        log = fit(f"{task} {arm}", loss, groups, args.steps, parts)
        log[-1]["stages"] = stages.reached
        return thinker, log

    @torch.no_grad()
    def evaluate(task: str, arm: str, thinker: Thinker | None, words: Words) -> dict:
        model.eval()
        out = {"right": {}, "swapped": {}, "n": {}, "read_back": {}, "tokens": {}}
        codes, used = [], []
        if thinker is not None:
            thinker.eval()
        begin = time.time()
        for hops in HOPS[task]:
            rows = problems(task, random.Random(f"test {args.seed} {task} {hops}"), args.n_eval, hops, test=True)
            hits = kept = told = tokens = 0
            for i in range(0, len(rows), 64):
                part = rows[i : i + 64]
                b, most = lab.pack(part), 48
                if thinker is None:
                    texts, count = lab.write(b, b.mask, None, most + (arm == "text_cot") * hops * (words.tokens + 1), ask=arm != "text_cot")
                else:
                    alone = task == "kernels"
                    soft, bits, *_ = think(lab, thinker, b, b.mask if alone else b.hidden, hops)
                    where = (None, None) if alone else (b, b.hidden)
                    texts, count = lab.write(*where, soft, most)
                    other, _ = lab.write(*where, soft.roll(1, 0), most)
                    kept += sum(map(same, other, part))
                    if bits is not None:
                        codes.append(thinker.fsq.pack(bits).flatten())
                        used.append(bits.flatten(0, 1))
                        if thinker.fsq.rosetta is not None:  # a look inside; the answers above never used the head
                            told += said(thinker.fsq.read_back(bits), words.rows(b)).float().mean(1).sum().item()
                hits += sum(map(same, texts, part))
                tokens += count * len(part)
            n = len(rows)
            out["n"][hops], out["right"][hops], out["tokens"][hops] = n, hits / n, tokens / n
            if thinker is not None:
                out["swapped"][hops] = kept / n
                if thinker.fsq is not None and thinker.fsq.rosetta is not None:
                    out["read_back"][hops] = told / n
        if codes:
            codes, p = torch.cat(codes), torch.cat(used).mean(0).clamp(1e-6, 1 - 1e-6)
            out["thoughts"], out["different"] = len(codes), len(codes.unique())
            out["bit_entropy"] = -(p * p.log2() + (1 - p) * (1 - p).log2()).mean().item()
        return {**out, "seconds": time.time() - begin}

    results, logs = finished_arms(dest, vars(args))  # each arm sets its own seeds, so stopping changes nothing
    for task in args.tasks:
        words = vocabulary(task)
        for arm in ARMS:
            name = f"{task} | {arm}"
            if name in results:
                continue
            thinker, logs[name] = train(task, arm, words)
            results[name] = evaluate(task, arm, thinker, words)
            print(f"  {name}: {results[name]}", flush=True)
            save(dest, {"args": vars(args), "results": results, "train_log": logs})
            torch.cuda.empty_cache()
    results = {k: {x: {int(h): y for h, y in v.items()} if isinstance(v, dict) else v for x, v in r.items()} for k, r in results.items()}

    lines = []
    for task in args.tasks:
        ks, head = lengths(task)[0], HOPS[task]
        lines += [f"## {task}", "", "| Arm | " + " | ".join(f"{h} step{'s' * (h > 1)}{'' if h in ks else ', never trained'}" for h in head) + " | Tokens written, longest |", "|---|" + "---:|" * (len(head) + 1)]
        cells = lambda x: " | ".join(f"{x[h]:.1%}" for h in head)  # noqa: E731
        for arm in ARMS:
            r = results[f"{task} | {arm}"]
            lines.append(f"| `{arm}` | {cells(r['right'])} | {r['tokens'][head[-1]]:.0f} |")
        lines.append(f"| `control_shuffled_thoughts` (Rosetta arm) | {cells(results[f'{task} | {ARMS[-1]}']['swapped'])} | |")
        lines += ["", "| Thinking arm | Hidden steps reached in training | With another problem's thoughts | Different int64 among all thoughts | Mean entropy per bit | Steps read back from the int64 |", "|---|---:|---:|---:|---:|---:|"]
        for arm in ARMS[2:]:
            r, reached = results[f"{task} | {arm}"], len(logs[f"{task} | {arm}"][-1]["stages"])
            mean = lambda x: f"{sum(x.values()) / len(x):.1%}" if x else ""  # noqa: E731
            variety = f"{r['different']:,} of {r['thoughts']:,} | {r['bit_entropy']:.2f}" if "thoughts" in r else " | "
            lines.append(f"| `{arm}` | {reached} of {max(ks)} | {mean(r['swapped'])} | {variety} | {mean(r['read_back'])} |")
        if task == "kernels":
            names = [r.answer for x in book[0].values() for r in x]
            common = max(set(names), key=names.count)
            share = [sum(r.answer == common for r in book[1][h]) / len(book[1][h]) for h in head]
            lines += ["", f"Always answering the commonest kernel name of the training set is right for {', '.join(f'{x:.1%}' for x in share)}. Problems per column: {', '.join(str(results[f'{task} | {ARMS[0]}']['n'][h]) for h in head)}, from repositories that are not in training."]
        lines.append("")
    lines += [
        f"{args.n_eval} unseen problems per column unless noted. A guess is right about 5% of the time on chain and 10% on sums. The shuffled control and "
        "the direct arm show what is possible without the right thoughts. An arm that did not reach all hidden steps was tested with more thoughts than it was trained on.",
        f"{args.steps} steps x {args.batch} per arm on the same problems; learning rate x {args.rate:g} for the thinking arms; {args.model_id}; seed {args.seed}; "
        f"{sum(x[-1]['seconds'] for x in logs.values()) / 60:.0f} minutes of training.",
    ]
    print("\n" + "\n".join(lines))
    save(dest, {"args": vars(args), "results": results, "train_log": logs}, "# A language of 64-bit thoughts that the model invents\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
