"""Can the LLM reason in hidden vectors that it fills in itself, with no planner, search or solution given?

Task: follow a shuffled map of 20 letters for h steps. Written thinking names one letter per step, so h written tokens and h
hidden thoughts compare at equal length. A hidden thought is made from the LLM's own last hidden state and fed back as the
next input (as in Coconut, arXiv 2412.06769). The BitWalk version squeezes each thought through one int64.

Every arm but one learns with the same schedule: first written steps, which are then taken away one by one from the front
and replaced by hidden thoughts, by constant pause tokens or by nothing.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import Stages, finished_arms, fit, load_lm, out_path, save  # noqa: E402

from bitwalk import RoPEBitWalkCodec  # noqa: E402
from bitwalk.bridge import BitWalkSoftTokenBridge  # noqa: E402
from bitwalk.latent_tree import ThoughtQuantizerHead  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRST"
LONGEST = 12  # steps seen in training
HOPS = (1, 2, 3, 4, 6, 8, 10, 12, 16)


def problem(rng: random.Random, hops: int) -> tuple[list[tuple[int, int]], list[int]]:
    """The map as shuffled (from, to) pairs of one big circle, and the start followed by the letter after each step."""
    circle = rng.sample(range(len(LETTERS)), len(LETTERS))
    pairs = list(zip(circle, circle[1:] + circle[:1]))
    rng.shuffle(pairs)
    return pairs, circle[: hops + 1]


def schedule(step: int, steps: int, hops: int) -> int:
    """Written steps already taken away: none for 10% of training, then one more at a time, all from 60% on."""
    return min(hops, max(0, int((step / steps - 0.1) / 0.5 * LONGEST) + 1)) if step >= 0.1 * steps else 0


class Thinker(nn.Module):
    """Turns the last hidden state into the next input vector."""

    def __init__(self, embedding: Tensor, kind: str, d: int = 256):
        super().__init__()
        self.kind, self.codec = kind, RoPEBitWalkCodec(d, 32)
        self.bridge = BitWalkSoftTokenBridge(d, embedding)
        self.read = ThoughtQuantizerHead(embedding.shape[1], 32, 1.0) if kind == "bitwalk" else nn.Linear(embedding.shape[1], d)
        self.pause = nn.Parameter(embedding.detach().float().mean(0))
        self.to(embedding.device)

    def forward(self, hidden: Tensor) -> Tensor:
        """(n, d_llm) -> (n, 1, d_llm)"""
        if self.kind == "bitwalk":
            hard, _ = self.read(hidden, 1)
            x = hard.flatten(1) @ self.codec.atoms.flatten(0, 1) / self.codec.steps**0.5
        else:
            x = self.read(hidden.float())
        return self.bridge(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n_eval", type=int, default=256, help="unseen maps per number of steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate", type=float, default=1.0, help="factor on every learning rate; long chains of thoughts need 0.25")
    parser.add_argument("--must_use", action="store_true", help="hide the question once thinking starts; control: no thinking")
    parser.add_argument("--show_question", action="store_true", help="with --must_use: same training, but nothing is hidden")
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/latent_reasoning", help="output path without extension")
    args = parser.parse_args()
    if args.n_eval < 64 or args.n_eval % 64:
        parser.error("--n_eval must be a multiple of 64")
    dest = out_path(args.out)
    arms = {
        "No thinking, answers only": "plain",
        "No thinking, written steps taken away": "none",
        "Constant pause tokens": "pause",
        "Hidden thoughts, free vectors (Coconut style)": "free",
        "Hidden thoughts, one BitWalk int64 each": "bitwalk",
        "Written thinking": "written",
    }
    if args.must_use:
        arms = {name: arm for x in ("free", "bitwalk", "none") for name, arm in arms.items() if arm == x}
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, list(arms.values()), args.allow_download)
    core = model.get_base_model()  # the LoRA layers sit inside it
    embed = core.get_input_embeddings()
    ids = lambda text: tok(text, add_special_tokens=False).input_ids  # noqa: E731
    letter = [ids(f" {x}")[0] for x in LETTERS]
    assert all(len(ids(f" {x}")) == 1 for x in LETTERS)
    head, comma, start, count, think, answer = map(ids, ("Map:", ",", "\nStart:", "\nSteps: ", "\nThoughts:", "\nAnswer:"))

    def batch(rng: random.Random, n: int, hops: int) -> tuple[Tensor, Tensor]:
        """Prompts, all of one length, and the letters after each step."""
        prompts, walks = [], []
        for _ in range(n):
            pairs, walk = problem(rng, hops)
            row = head + [t for a, b in pairs for t in (letter[a], letter[b], *comma)]
            prompts.append(row + start + [letter[walk[0]]] + count + ids(f"{hops:02d}") + think)
            walks.append([letter[x] for x in walk[1:]])
        return torch.tensor(prompts, device="cuda"), torch.tensor(walks, device="cuda")

    question = len(start) + 1 + len(count) + len(ids("12")) + len(think)

    def seen(prompt: Tensor, more: int) -> Tensor:
        """Mask for the prompt and ``more`` later tokens, which must not look at the question if thoughts are to carry it."""
        mask = torch.ones_like(prompt)
        if args.must_use and not args.show_question:
            mask[:, -question:] = 0
        return F.pad(mask, (0, more), value=1)

    def thoughts(thinker: Thinker, prompt: Tensor, n: int) -> tuple[Tensor, object]:
        """The n thoughts after a prompt and the cache that holds the prompt and all of them."""
        out, made = core.model(input_ids=prompt, use_cache=True), []
        for i in range(n):
            made.append(thinker(out.last_hidden_state[:, -1]).to(embed.weight.dtype))
            out = core.model(
                inputs_embeds=made[-1], past_key_values=out.past_key_values, attention_mask=seen(prompt, i + 1), use_cache=True
            )
        return torch.cat(made, 1), out

    def tail_logits(arm: str, thinker: Thinker, prompt: Tensor, gone: int, tail: Tensor) -> Tensor:
        """Logits for every token of ``tail``, after ``gone`` steps of the arm's own kind of thinking."""
        n = gone if arm in ("pause", "free", "bitwalk") else 0
        if n and arm != "pause":
            _, out = thoughts(thinker, prompt, n)
            last = out.last_hidden_state[:, -1:]
            mask = seen(prompt, n + tail.shape[1] - 1)
            rest = core.model(input_ids=tail[:, :-1], past_key_values=out.past_key_values, attention_mask=mask, use_cache=True)
            return core.lm_head(torch.cat([last, rest.last_hidden_state], 1))
        pause = thinker.pause.to(embed.weight.dtype).expand(len(prompt), n, -1)
        x = torch.cat([embed(prompt), pause, embed(tail[:, :-1])], 1)
        return core.lm_head(core.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -tail.shape[1] :])

    ask = torch.tensor([answer], device="cuda")

    def train(arm: str) -> tuple[Thinker, list[dict]]:
        torch.manual_seed(args.seed)
        rng = random.Random(f"train {args.seed}")  # every arm sees the same problems
        thinker, stages = Thinker(embed.weight, arm), Stages(LONGEST)
        model.set_adapter(arm)
        model.train()

        def loss(step: int) -> Tensor:
            hops = rng.randint(1, LONGEST)
            prompt, walk = batch(rng, args.batch, hops)
            gone = {"plain": hops, "written": 0}.get(arm, min(hops, stages.now) if args.must_use else schedule(step, args.steps, hops))
            tail = torch.cat([walk[:, gone:], ask.expand(len(walk), -1), walk[:, -1:]], 1)
            logits = tail_logits(arm, thinker, prompt, gone, tail)
            keep = torch.ones(tail.shape[1], dtype=torch.bool, device="cuda")
            keep[hops - gone : -1] = False  # the fixed words "Answer:" teach nothing
            value = F.cross_entropy(logits[:, keep].flatten(0, 1).float(), tail[:, keep].flatten())
            stages.update(step, value.item())
            return value

        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4 * args.rate}]
        if arm in ("pause", "free", "bitwalk"):
            groups.append({"params": list(thinker.parameters()), "lr": 1e-3 * args.rate})
        log = fit(arm, loss, groups, args.steps)
        log[-1]["stages"] = stages.reached
        return thinker, log

    @torch.no_grad()
    def evaluate(arm: str, thinker: Thinker) -> dict:
        model.eval()
        thinker.eval()
        right, swapped, clock = [], [], time.time()
        for hops in HOPS:
            rng, hits, kept = random.Random(f"test {args.seed} {hops}"), 0, 0
            for _ in range(args.n_eval // 64):
                prompt, walk = batch(rng, 64, hops)
                if arm == "written":  # writes h letters itself, then answers
                    for _ in range(hops):
                        prompt = torch.cat([prompt, core.lm_head(core.model(input_ids=prompt).last_hidden_state[:, -1:]).argmax(-1)], 1)
                tail = torch.cat([ask.expand(64, -1), walk[:, -1:]], 1)
                hits += int((tail_logits(arm, thinker, prompt, hops, tail)[:, -1].argmax(-1) == walk[:, -1]).sum())
                if arm in ("free", "bitwalk"):  # the same questions with another question's thoughts
                    other = thoughts(thinker, prompt, hops)[0].roll(1, 0)
                    x = torch.cat([embed(prompt), other, embed(ask.expand(64, -1))], 1)
                    guess = core.lm_head(core.model(inputs_embeds=x, attention_mask=seen(prompt, x.shape[1] - prompt.shape[1])).last_hidden_state[:, -1]).argmax(-1)
                    kept += int((guess == walk[:, -1]).sum())
            right.append(hits / (args.n_eval // 64 * 64))
            swapped.append(kept / (args.n_eval // 64 * 64))
        return {"right": right, "swapped": swapped if arm in ("free", "bitwalk") else None, "seconds": time.time() - clock}

    results, logs = finished_arms(dest, vars(args))  # each arm sets its own seeds, so stopping changes nothing
    for name, arm in arms.items():
        if name in results:
            continue
        thinker, logs[name] = train(arm)
        results[name] = evaluate(arm, thinker)
        print(f"  {name}: {results[name]}", flush=True)
        save(dest, {"args": vars(args), "hops": HOPS, "results": results, "train_log": logs})
    trained = [i for i, h in enumerate(HOPS) if h <= LONGEST]
    lines = [
        "| Arm | " + " | ".join(f"{h} step{'s' * (h > 1)}" for h in HOPS) + f" | Mean, 1-{LONGEST} | Mean with another question's thoughts |",
        "|---|" + "---:|" * (len(HOPS) + 2),
    ]
    mean = lambda x: sum(x[i] for i in trained) / len(trained)  # noqa: E731
    for name, r in results.items():
        swap = f"{mean(r['swapped']):.1%}" if r["swapped"] else ""
        lines.append(f"| {name} | " + " | ".join(f"{x:.0%}" for x in r["right"]) + f" | {mean(r['right']):.1%} | {swap} |")
    lines += [
        "",
        f"Correct final letters on {args.n_eval} unseen maps per column; a guess is right about 5% of the time. {HOPS[-1]} steps never "
        "appear in training. Every thinking arm gets exactly one token or vector per step.",
        f"{args.steps} steps x {args.batch} per arm on the same problems; {args.model_id}; learning rate x {args.rate:g}; seed {args.seed}; {sum(x[-1]['seconds'] for x in logs.values()) / 60:.0f} minutes of training."
        + (" With hidden thoughts, no token after the first thought can see the question." if args.must_use and not args.show_question else "")
        + (" The question stays visible." if args.show_question else ""),
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "hops": HOPS, "results": results, "train_log": logs}
    save(dest, record, "# Reasoning in hidden vectors, with no planner\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
