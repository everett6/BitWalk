"""Hidden thoughts on a 1.5B reasoning model: deduction in the style of ProsQA, and real GSM8K problems.

Arms: direct answer, written steps, Vanilla Coconut (the hidden state itself is the next input) and BitWalk-Coconut (each
thought is one int64 behind an exact rotary code). In all Coconut arms no token after the first thought can see the question.
The arm with learned bits was added after the first BitWalk arm had failed on deduction: during training a small head must read
the written step and the hidden question's options back out of every int64, what all states have in common is taken away
before the snap, and the learning rates are split.
Every arm is LoRA-trained on the same problems; the untrained model with its own long reasoning is there for comparison.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from bench_latent_tree_search import OOD_HOPS, TRAIN_HOPS, deduction  # noqa: E402
from common import Stages, encode, finished_arms, fit, load_lm, out_path, save, timed  # noqa: E402

from bitwalk import BitWalkSoftTokenBridge, LearnedBitWalkFSQ, RoPEBitWalkCodec, ThoughtQuantizerHead  # noqa: E402
from bitwalk.fsq_language import RunningNorm, bit_usage_loss  # noqa: E402
from bitwalk.verifiers import boxed  # noqa: E402

TICKS = {"deduction": 4, "gsm8k": 6}
NOTE = 16  # most tokens a thought is asked to repeat
Problem = tuple[str, str, list[str], str]  # facts, question, written steps, answer


class Thinker(nn.Module):
    """Hidden state -> next input. Without ``int64`` it is the hidden state itself at the length of a word embedding."""

    def __init__(self, embedding: Tensor, int64: bool, d: int = 256, symbols: int = 32):
        super().__init__()
        self.int64, self.shift = int64, 0
        self.register_buffer("norm", embedding.detach().float().norm(dim=-1).mean())
        if int64:
            self.head = ThoughtQuantizerHead(embedding.shape[1], symbols, 1.0)
            self.codec = RoPEBitWalkCodec(d, symbols)
            self.bridge = BitWalkSoftTokenBridge(d, embedding)

    def forward(self, hidden: Tensor) -> Tensor:
        """(B, 1, d_llm) -> (B, 1, d_llm). ``shift`` gives every problem the thought of another one, as a control."""
        if self.int64:
            hard = self.head(hidden[:, 0], 1)[0][:, 0]
            out = self.bridge(hard.flatten(-2) @ self.codec.atoms.flatten(0, 1) / self.codec.steps**0.5)
        else:
            out = F.normalize(hidden.float(), dim=-1) * self.norm
        return out.roll(self.shift, 0)


class LearnedThinker(nn.Module):
    """Hidden state -> 64 learned bits -> next input. ``bits`` collects what the training losses need."""

    def __init__(self, embedding: Tensor, used: list[int]):
        super().__init__()
        self.shift, self.bits, self.states = 0, [], None
        self.norm = RunningNorm(embedding.shape[1])
        self.fsq = LearnedBitWalkFSQ(embedding.shape[1], words=embedding[used], tokens=NOTE)
        self.bridge = BitWalkSoftTokenBridge(256, embedding)
        self.row = {t: i for i, t in enumerate(used)}

    def forward(self, hidden: Tensor) -> Tensor:
        if self.states is not None:
            self.states.append(hidden[:, 0].float())
        v, _, bits, _ = self.fsq(self.norm(hidden[:, 0]))
        if self.training:
            self.bits.append(bits)
        return self.bridge(v).roll(self.shift, 0)

    def loss(self, notes: list[list[list[int]]]) -> Tensor:
        """Reads the notes (problem, thought, tokens) back out of the thoughts made since the last call."""
        bits = torch.stack(self.bits, 1)
        self.bits = []
        return self.fsq.rosetta_loss(bits, self.goal(notes, bits.shape[1])) + 0.1 * bit_usage_loss(bits)

    def goal(self, notes: list[list[list[int]]], thoughts: int) -> Tensor:
        fill = lambda note: ([self.row.get(t, -100) for t in note] + [-100] * NOTE)[:NOTE]  # noqa: E731
        return torch.tensor([[fill(n) for n in ([*notes_, *[[]] * thoughts])[:thoughts]] for notes_ in notes], device=self.fsq.words.device)

    def fit(self, states: Tensor, goal: Tensor, steps: int = 1000) -> float:
        """Trains only encoder and read-back head, on finished states (N, d_llm) and their notes (N, NOTE)."""
        self.train()
        self.norm.seen.zero_()
        for part in states.split(256):
            self.norm(part)
        x = self.norm.eval()(states)
        self.norm.train()
        optimizer = torch.optim.AdamW(self.fsq.parameters(), 1e-3)
        for _ in range(steps):
            i = torch.randint(len(x), (256,), device=x.device)
            bits = self.fsq.quantize(self.fsq.logits(x[i]))
            loss = self.fsq.rosetta_loss(bits, goal[i])
            optimizer.zero_grad()
            (loss + 0.1 * bit_usage_loss(bits)).backward()
            optimizer.step()
        return loss.item()


def notes_of(problem: Problem) -> list[str]:
    """What each thought must hold: the written step, and on deduction the two options, which later tokens cannot see."""
    options = "".join(re.findall(r" a( \w)(?= or|\?)", problem[1])) if "Is Tom" in problem[1] else ""
    return [step + options for step in problem[2]]


def gsm8k(split: str, allow_download: bool) -> list[Problem]:
    """Problems with 1 to 8 written equations; the last sentence is the question."""
    import datasets

    if not allow_download:
        datasets.config.HF_HUB_OFFLINE = True
    out = []
    for row in datasets.load_dataset("openai/gsm8k", "main", split=split):
        text = " ".join(row["question"].split())
        cut = max(text.rfind(s, 0, -1) for s in (". ", "! ", "? ")) + 1
        steps = [f" {e.replace(' ', '')};" for e in re.findall(r"<<(.*?)>>", row["answer"])]
        answer = row["answer"].split("####")[1].strip().replace(",", "")
        if split == "test" or 1 <= len(steps) <= 8:
            out.append((text[:cut], text[cut:], steps, answer))
    return out


def final_answer(text: str) -> str:
    r"""What the last \boxed{} holds, without units: "18 \text{ hours}" is 18, but "\text{C}" stays C."""
    held = (boxed(text) or "").replace("{,}", ",").split("=")[-1]
    bare = re.sub(r"\\(?:text|mbox|mathrm)\s*\{[^{}]*\}|\\[!,; ]|[\\$%]|[^\W\d_]+", "", held).strip(" .")
    return bare if re.search(r"\d", bare) else re.sub(r"\\text\s*|[{}]", "", held).strip()


def same(made: str, truth: str) -> bool:
    try:
        return float(made.replace(",", "").strip(" .$")) == float(truth)
    except ValueError:
        return made.strip(" .") == truth


def report(record: dict) -> str:
    a, results = record["args"], record["results"]
    lines = [
        "| Arm | Deduction, 2-4 hops | Deduction, 5-6 hops | GSM8K | Tokens written, deduction | Tokens written, GSM8K | ms per problem, deduction | ms per problem, GSM8K |",
        "|---|" + "---:|" * 7,
    ]
    names = list(dict.fromkeys(k.split(" | ")[1] for k in results))
    for name in names:
        ded, gsm = results.get(f"deduction | {name}", {}), results.get(f"gsm8k | {name}", {})
        for label, key in ((name, "right"), (f"Control: {name}, thoughts of another problem", "swapped")):
            cells = [ded.get(key, {}).get("2-4"), ded.get(key, {}).get("5-6"), gsm.get(key, {}).get("test")]
            if any(c is not None for c in cells):
                extra = [f"{ded['tokens']:.0f}", f"{gsm['tokens']:.0f}", f"{ded['ms']:.0f}", f"{gsm['ms']:.0f}"] if key == "right" and ded and gsm else [""] * 4
                lines.append(f"| {label} | " + " | ".join("" if c is None else f"{c:.1%}" for c in cells) + " | " + " | ".join(extra) + " |")
    minutes = sum(x[-1]["seconds"] for x in record["train_log"].values()) / 60
    lines += [
        "",
        f"{a['n_eval']} unseen deduction problems per number of hops and {a['n_eval']} random problems from the GSM8K test split; {a['model_id']}; seed {a['seed']}. "
        "Guessing gives 50% on deduction. The deduction problems are made in the style of ProsQA, not taken from it. "
        f"Trained arms: LoRA, {a['steps']} steps x {a['batch']} on deduction (twice as many for the thinking arms), {a['gsm_steps']} x {a['batch']} on the GSM8K training split (7,335 problems; Coconut's paper used 385,000 made-up ones); "
        f"{minutes:.0f} minutes in all. Thinking arms: {TICKS['deduction']} thoughts on deduction, {TICKS['gsm8k']} on GSM8K. In both, no token after the first thought sees the question "
        "(on GSM8K the last sentence; the story stays visible). The arm with learned bits was designed after the first BitWalk arm had failed on deduction, and 3,200 more "
        "problems teach its reader before each new thought. The untrained model may write "
        f"{a['native_tokens']} tokens; cut-off answers count as wrong. ms: one problem at a time, for the untrained model the time of a batch divided by its size.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--n_eval", type=int, default=128)
    parser.add_argument("--steps", type=int, default=6000, help="on deduction")
    parser.add_argument("--gsm_steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--native_tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model and GSM8K if they are not cached")
    parser.add_argument("--out", default="results/coconut_showdown_1_5b", help="output path without extension")
    args = parser.parse_args()
    if args.n_eval % 32 == 1:
        parser.error("--n_eval would leave one problem alone, with nobody to swap thoughts with")
    dest = out_path(args.out)
    arms = {"Base, direct answer": "direct", "Base + text chain of thought": "text", "Vanilla Coconut": "coconut", "BitWalk-Coconut (int64 thoughts)": "bitwalk", "BitWalk-Coconut, learned bits": "learned"}
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, [f"{t}_{a}" for t in TICKS for a in arms.values()], args.allow_download)
    core, eos = model.get_base_model(), tok.eos_token_id
    weight = core.get_input_embeddings().weight
    train_set = gsm8k("train", args.allow_download)
    test_set = random.Random(args.seed).sample(gsm8k("test", args.allow_download), args.n_eval)
    ask = tok("\nAnswer:", add_special_tokens=False).input_ids

    def draw(rng: random.Random, task: str, hops: int = 0) -> Problem:
        if task == "gsm8k":
            return rng.choice(train_set)
        text, steps, answer = deduction(rng, hops or rng.choice(TRAIN_HOPS))
        facts, question = text.split("\n")
        return facts, "\n" + question, [f" {s}" for s in steps], f" {answer}"

    def prompts_of(problems: list[Problem], hide: bool) -> tuple[Tensor, Tensor, Tensor]:
        """Left-padded ids, their mask, and the mask for every token after the first thought."""
        facts, questions = encode(tok, [p[0] for p in problems]), encode(tok, [p[1] + "\nThoughts:" for p in problems])
        longest = max(len(f) + len(q) for f, q in zip(facts, questions))
        pads = [longest - len(f) - len(q) for f, q in zip(facts, questions)]
        ids = [[eos] * n + f + q for n, f, q in zip(pads, facts, questions)]
        seen = [[0] * n + [1] * (len(f) + len(q)) for n, f, q in zip(pads, facts, questions)]
        later = [[0] * n + [1] * len(f) + [int(not hide)] * len(q) for n, f, q in zip(pads, facts, questions)]
        return tuple(torch.tensor(x, device="cuda") for x in (ids, seen, later))

    def think(thinker: Thinker | LearnedThinker | None, problems: list[Problem], ticks: int):
        """Last hidden state, cache and mask after ``ticks`` thoughts."""
        ids, seen, later = prompts_of(problems, ticks > 0)  # with all steps still written, their number depends on the question
        out = core.model(input_ids=ids, attention_mask=seen, use_cache=True)
        for _ in range(ticks):
            later = F.pad(later, (0, 1), value=1)
            x = thinker(out.last_hidden_state[:, -1:]).to(weight.dtype)
            out = core.model(inputs_embeds=x, attention_mask=later, past_key_values=out.past_key_values, use_cache=True)
        return out.last_hidden_state[:, -1:], out.past_key_values, later

    def train(task: str, arm: str) -> tuple[Thinker | None, list[dict]]:
        torch.manual_seed(args.seed)
        rng = random.Random(f"train {args.seed} {task}")  # every arm sees the same problems
        thinks = arm in ("coconut", "bitwalk", "learned")
        steps = args.steps * (2 if thinks else 1) if task == "deduction" else args.gsm_steps  # four stages take longer
        parts = 4 if task == "gsm8k" else 2 if thinks else 1  # the full batch does not fit into 12 GB
        size = args.batch // parts
        thinker = Thinker(weight, arm == "bitwalk").cuda() if thinks and arm != "learned" else None
        if arm == "learned":
            some = train_set if task == "gsm8k" else [draw(random.Random(i), task) for i in range(500)]
            thinker = LearnedThinker(weight, sorted({t for row in encode(tok, [n for p in some for n in notes_of(p)]) for t in row})).cuda()
        stages, most, fitted = Stages(max(TRAIN_HOPS)), 8, 0
        model.set_adapter(f"{task}_{arm}")
        model.train()

        @torch.no_grad()
        def fit_reader(ticks: int) -> None:
            """Before a new thought is used: 16 problems per step are far too few to learn what 64 bits should mean."""
            own, states, goals = random.Random(f"reader {args.seed} {task} {ticks}"), [], []
            model.eval()
            thinker.eval()
            for _ in range(100):
                problems, thinker.states = [draw(own, task) for _ in range(32)], []
                think(thinker, problems, ticks)
                states.append(torch.stack(thinker.states, 1))
                goals.append(thinker.goal([encode(tok, notes_of(p)) for p in problems], ticks))
            thinker.states = None
            with torch.enable_grad():
                left = thinker.fit(torch.cat(states).flatten(0, 1), torch.cat(goals).flatten(0, 1))
            model.train()
            print(f"    reader for {ticks} thoughts: loss {left:.2f}", flush=True)

        def loss(step: int) -> Tensor:
            nonlocal fitted
            problems = [draw(rng, task) for _ in range(size)]
            if arm in ("direct", "text"):
                gone, ticks = {"direct": 99, "text": 0}[arm], 0
            else:
                # Loss decides on deduction; on GSM8K it never gets that low, so written steps go by the clock, all by 60%.
                gone = stages.now if task == "deduction" else min(most, max(0, int((step / parts / steps - 0.1) / 0.5 * most) + 1))
                last = max(TRAIN_HOPS) if task == "deduction" else most
                ticks = TICKS[task] if gone >= last else min(gone, TICKS[task])
            tails = [encode(tok, ["".join(steps_[gone:])])[0] + ask + encode(tok, [answer])[0] + [eos] for _, _, steps_, answer in problems]
            longest = max(map(len, tails))
            tail = torch.tensor([t + [-100] * (longest - len(t)) for t in tails], device="cuda")
            if arm == "learned" and ticks > fitted:
                fitted = ticks
                fit_reader(ticks)
            hidden, cache, seen = think(thinker, problems, ticks)
            fed = tail[:, :-1].masked_fill(tail[:, :-1] < 0, eos)
            seen = F.pad(seen, (0, fed.shape[1]), value=1)
            rest = core.model(input_ids=fed, past_key_values=cache, attention_mask=seen, use_cache=True).last_hidden_state
            real = tail >= 0
            value = F.cross_entropy(core.lm_head(torch.cat([hidden, rest], 1)[real]).float(), tail[real], reduction="sum") / size
            left = sum(len(p[2][gone:]) + 1 for p in problems) / size
            if thinker is not None and task == "deduction":
                stages.update(step // parts, value.item() / left)
            if arm == "learned" and ticks:
                value = value + thinker.loss([encode(tok, notes_of(p)) for p in problems])
            return value

        # A long chain of thoughts needs a quarter of the usual rate; the other arms get the usual one.
        rate = 0.25 if thinker is not None else 1.0
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4 * rate}]
        if arm == "bitwalk":
            groups.append({"params": list(thinker.parameters()), "lr": 1e-3 * rate})
        if arm == "learned":
            groups = [{**groups[0], "lr": 1e-4, "warmup": 200}, {"params": list(thinker.parameters()), "lr": 4e-4}]
        log = fit(f"{task} {arm}", loss, groups, steps, parts)
        log[-1]["stages"] = stages.reached
        return thinker, log

    def write(thinker: Thinker | LearnedThinker | None, problems: list[Problem], task: str, arm: str) -> tuple[list[str], int]:
        """Greedy answers behind "Answer:" and the number of tokens written in all."""
        hidden, cache, seen = think(thinker, problems, TICKS[task] if thinker else 0)
        made, done = [], torch.zeros(len(problems), dtype=torch.bool, device="cuda")
        if arm != "text":  # these arms start with the answer itself
            seen = F.pad(seen, (0, len(ask)), value=1)
            fed = torch.tensor([ask], device="cuda").expand(len(problems), -1)
            hidden = core.model(input_ids=fed, past_key_values=cache, attention_mask=seen, use_cache=True).last_hidden_state[:, -1:]
        for _ in range(200 if arm == "text" else 12):
            new = core.lm_head(hidden).argmax(-1).masked_fill(done[:, None], eos)
            made.append(new)
            done |= new[:, 0] == eos
            if done.all():
                break
            seen = F.pad(seen, (0, 1), value=1)
            hidden = core.model(input_ids=new, past_key_values=cache, attention_mask=seen, use_cache=True).last_hidden_state
        rows = torch.cat(made, 1)
        texts = tok.batch_decode(rows, skip_special_tokens=True)
        return [t.split("Answer:")[-1] if arm != "text" or "Answer:" in t else "" for t in texts], int((rows != eos).sum())

    def native(problems: list[Problem], task: str) -> tuple[list[str], int]:
        """The untrained model in its own chat format, free to reason."""
        end = r" Put the final answer, one letter, in \boxed{}." if task == "deduction" else r" Put the final number in \boxed{}."
        texts = [tok.apply_chat_template([{"role": "user", "content": p[0] + p[1] + end}], add_generation_prompt=True, tokenize=False) for p in problems]
        ids = encode(tok, texts)
        longest = max(map(len, ids))
        x = torch.tensor([[eos] * (longest - len(i)) + i for i in ids], device="cuda")
        mask = torch.tensor([[0] * (longest - len(i)) + [1] * len(i) for i in ids], device="cuda")
        out = core.generate(input_ids=x, attention_mask=mask, max_new_tokens=args.native_tokens, do_sample=False, temperature=None, top_p=None, pad_token_id=eos)[:, longest:]
        return [final_answer(t) for t in tok.batch_decode(out, skip_special_tokens=True)], int((out != eos).sum())

    sets = {
        "deduction": {h: [draw(random.Random(f"test {args.seed} {h} {i}"), "deduction", h) for i in range(args.n_eval)] for h in TRAIN_HOPS + OOD_HOPS},
        "gsm8k": {"test": test_set},
    }

    @torch.no_grad()
    def evaluate(task: str, solve, thinker: Thinker | LearnedThinker | None = None, single: bool = True) -> dict:
        model.eval()

        def score() -> tuple[dict, float, float]:
            cells, tokens, total = {}, 0, 0.0
            for name, problems in sets[task].items():
                right = 0
                for i in range(0, args.n_eval, 32):
                    part = problems[i : i + 32]
                    (texts, n), ms = timed(solve, part)
                    right += sum(same(t, p[3].strip()) for t, p in zip(texts, part))
                    tokens, total = tokens + n, total + ms
                cells[name] = right / args.n_eval
            count = args.n_eval * len(cells)
            if task == "deduction":
                mean = lambda hops: sum(cells[h] for h in hops) / len(hops)  # noqa: E731
                cells = {"2-4": mean(TRAIN_HOPS), "5-6": mean(OOD_HOPS)} | {str(h): v for h, v in cells.items()}
            return cells, tokens / count, total / count

        r = dict(zip(("right", "tokens", "ms"), score()))
        if single:
            some = next(iter(sets[task].values()))[:20]
            r["ms"] = sorted(timed(solve, [p])[1] for p in some)[len(some) // 2]
        if thinker is not None:
            thinker.shift = 1
            r["swapped"] = score()[0]
            thinker.shift = 0
        return r

    results, logs = finished_arms(dest, vars(args))
    record = {"args": vars(args), "results": results, "train_log": logs}
    for task in TICKS:
        key = f"{task} | Untrained model, its own long reasoning"
        if key not in results:
            with model.disable_adapter():
                results[key] = evaluate(task, lambda part: native(part, task), single=False)
            print(f"  {key}: {results[key]}", flush=True)
            save(dest, record)
        for name, arm in arms.items():
            key = f"{task} | {name}"
            if key in results:
                continue
            torch.cuda.empty_cache()
            thinker, logs[key] = train(task, arm)
            if thinker is not None:
                thinker.eval()
            results[key] = evaluate(task, lambda part: write(thinker, part, task, arm), thinker)
            print(f"  {key}: {results[key]}", flush=True)
            save(dest, record)
    save(dest, record, "# Hidden thoughts on a 1.5B model: int64 codes against raw Coconut\n\n" + report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    begin = time.time()
    main()
    print(f"Total {time.time() - begin:.0f}s")
