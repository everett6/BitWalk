"""Does a tree search inside the LLM's own hidden thoughts help it reason? No solver or rule checker is used in any arm.

Tasks, made fresh in the style of ProsQA and of multi-step state tracking:
- deduction: "Every A is a B" facts form two trees of the same shape with dead ends. Which of two classes is the start in?
- tracking: shuffled lines such as "K = C + 4", values wrap at 10. What is the value of one letter?

Training uses 2 to 4 steps, testing 2 to 6. All arms are LoRA-trained on the same problems for the same number of steps. The
thinking arms start from written steps that are taken away one by one (as in Coconut, arXiv 2412.06769). Pause tokens go
through the same schedule, so they show what the schedule and the four extra positions give without any thought in them.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import Stages, finished_arms, fit, load_lm, out_path, save, timed  # noqa: E402

from bitwalk import BitWalkTreeReasoner  # noqa: E402
from bitwalk.latent_tree import Thoughts  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRST"
TRAIN_HOPS, OOD_HOPS = (2, 3, 4), (5, 6)
TASKS = ("deduction", "tracking")
TICKS = 4


def deduction(rng: random.Random, hops: int) -> tuple[str, list[str], str]:
    """Facts and question, the class after each step, and the answer. The wrong option sits equally deep in the other tree."""
    names = rng.sample(LETTERS, len(LETTERS))
    parents = list(range(hops)) + [rng.randrange(hops) for _ in range(9 - hops)]  # node i + 1 hangs under parents[i]
    trees = names[:10], names[10:]
    facts = [f" Every {t[p]} is a {t[i + 1]}." for t in trees for i, p in enumerate(parents)]
    rng.shuffle(facts)
    options = rng.sample([trees[0][hops], trees[1][hops]], 2)
    question = f"\nTom is a {trees[0][0]}. Is Tom a {options[0]} or a {options[1]}?"
    return "Facts:" + "".join(facts) + question, trees[0][1 : hops + 1], trees[0][hops]


def tracking(rng: random.Random, hops: int) -> tuple[str, list[str], str]:
    """Lines and question, the value after each step, and the answer. A second chain distracts."""
    names, lines, walks = rng.sample(LETTERS, 12), [], []
    for chain in (names[: hops + 1], names[hops + 1 :]):
        value = rng.randrange(10)
        lines.append(f" {chain[0]} ={value};")
        walks.append([])
        for a, b in zip(chain, chain[1:]):
            add = rng.randrange(1, 10)
            value = (value + add) % 10
            lines.append(f" {b} = {a} +{add};")
            walks[-1].append(str(value))
    rng.shuffle(lines)
    return "Values wrap at 10:" + "".join(lines) + f"\nWhat is {names[hops]}?", walks[0], walks[0][-1]


def taken_away(progress: float, hops: int) -> int:
    """Written steps replaced so far: none for 10% of training, all from 60% on."""
    return 0 if progress < 0.1 else min(hops, int((progress - 0.1) / 0.5 * max(TRAIN_HOPS)) + 1)


class Pause(nn.Module):
    """The same number of extra positions as the thinking arms, holding learned constants."""

    def __init__(self, embedding: Tensor):
        super().__init__()
        self.vectors = nn.Parameter(embedding.detach().float().mean(0).repeat(TICKS, 1))

    def think(self, lm: nn.Module, prompt: Tensor, ticks: int | None = None, **_: int) -> Thoughts:
        embeds = lm.get_input_embeddings()(prompt)
        extra = self.vectors[: TICKS if ticks is None else ticks].to(embeds.dtype).expand(len(prompt), -1, -1)
        out = lm.model(inputs_embeds=torch.cat([embeds, extra], 1), use_cache=True)
        none = embeds.new_zeros(len(prompt), 1, 0)
        seen = prompt.new_ones(len(prompt), prompt.shape[1] + len(extra[0]))
        return Thoughts(out.past_key_values, out.last_hidden_state[:, -1:], 1, none, embeds.new_zeros(()), seen, none)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n_eval", type=int, default=128, help="unseen problems per task and number of steps")
    parser.add_argument("--n_latency", type=int, default=20, help="problems timed one at a time per task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate", type=float, default=1.0, help="factor on every learning rate; long chains of thoughts need 0.25")
    parser.add_argument("--must_use", action="store_true", help="hide the question once thinking starts; no direct or text arm")
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/latent_tree_search", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)
    arms = {
        "Direct answer": "direct",
        "Text chain-of-thought": "text",
        "Vanilla Coconut (free vectors, one path)": "coconut",
        "BitWalk-Coconut (int64 thoughts, one path)": "single",
        "BitWalk-Tree (8 thoughts, keep 2)": "tree",
        "Control: pause tokens": "pause",
    }
    if args.must_use:
        arms = {name: arm for name, arm in arms.items() if arm not in ("direct", "text")}
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, list(arms.values()), args.allow_download)
    core = model.get_base_model()  # the LoRA layers sit inside it
    weight = core.get_input_embeddings().weight
    ids = lambda text: tok(text, add_special_tokens=False).input_ids  # noqa: E731
    symbol = {x: ids(f" {x}") for x in LETTERS} | {str(d): ids(str(d)) for d in range(10)}
    assert all(len(x) == 1 for x in symbol.values()), "a step must be one token"
    ask = ids("\nAnswer:")

    def hidden_part(task: str) -> int:
        """Length of the question, which no later token may see. Every question of a task has the same length."""
        text, _, _ = globals()[task](random.Random(0), 2)
        return len(ids(text + "\nThoughts:")) - len(ids(text[: text.index("\n")])) if args.must_use else 0

    hide = {task: hidden_part(task) for task in TASKS}

    def batch(rng: random.Random, n: int, task: str, hops: int) -> tuple[Tensor, Tensor]:
        """Prompts of one length and what follows without any hidden thinking: the steps, "Answer:", the answer."""
        rows = [globals()[task](rng, hops) for _ in range(n)]
        prompts = [ids(text + "\nThoughts:") for text, _, _ in rows]
        tails = [[symbol[s][0] for s in steps] + ask + symbol[answer] for _, steps, answer in rows]
        return torch.tensor(prompts, device="cuda"), torch.tensor(tails, device="cuda")

    def follow(t: Thoughts, tail: Tensor) -> Tensor:
        """Logits (n, width, L, vocabulary) for every token of ``tail`` after each surviving path."""
        fed = tail[:, :-1].repeat_interleave(t.width, 0)
        seen = F.pad(t.seen, (0, fed.shape[1]), value=1)
        rest = core.model(input_ids=fed, past_key_values=t.cache, attention_mask=seen, use_cache=True).last_hidden_state
        return core.lm_head(torch.cat([t.hidden, rest], 1)).float().unflatten(0, (len(tail), t.width))

    def build(arm: str) -> nn.Module:
        if arm == "pause":
            return Pause(weight).cuda()
        branch = {"branches": 8, "width": 2} if arm == "tree" else {"branches": 1, "width": 1}
        return BitWalkTreeReasoner(weight, ticks=TICKS, quantize=arm != "coconut", **branch)

    def train(arm: str) -> tuple[nn.Module, list[dict]]:
        torch.manual_seed(args.seed)
        rng = random.Random(f"train {args.seed}")  # every arm sees the same problems
        thinker, stages, errors = build(arm), {task: Stages(max(TRAIN_HOPS)) for task in TASKS}, []
        model.set_adapter(arm)
        model.train()
        thinker.train()

        def loss(step: int) -> Tensor:
            task, hops = rng.choice(TASKS), rng.choice(TRAIN_HOPS)
            prompt, tail = batch(rng, args.batch, task, hops)
            gone = {"direct": hops, "text": 0}.get(
                arm, min(hops, stages[task].now) if args.must_use else taken_away(step / args.steps, hops)
            )
            ticks = 0 if arm in ("direct", "text") else TICKS if gone == hops else gone
            errors.clear()
            if arm != "tree":
                value = part(prompt, tail[:, gone:], ticks, task)
            else:  # two paths need twice the memory, so the first half of the batch is done with before the second starts
                (one, two), (end, end2) = prompt.chunk(2), tail[:, gone:].chunk(2)
                first = part(one, end, ticks, task) / 2
                first.backward()
                value = part(two, end2, ticks, task) / 2 + first.detach()
            # Per step or answer; the fixed words "Answer:" are no achievement.
            stages[task].update(step, sum(errors) / len(errors) / (tail.shape[1] - gone - len(ask)))
            return value

        def part(prompt: Tensor, tail: Tensor, ticks: int, task: str) -> Tensor:
            t = thinker.think(core, prompt, ticks, hide=hide[task])
            logits = follow(t, tail)
            many = tail[:, None].expand(-1, t.width, -1)
            total = F.cross_entropy(logits.flatten(0, 2), many.flatten(), reduction="sum") / many[..., 0].numel()
            errors.append(total.item())
            if t.values.shape[-1]:
                right = (logits[:, :, -1].argmax(-1) == tail[:, -1:]).float()
                total = total + F.binary_cross_entropy_with_logits(t.values, right[..., None].expand_as(t.values))
            return total - 0.01 * t.entropy / max(ticks, 1)

        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4 * args.rate}]
        if arm not in ("direct", "text"):
            groups.append({"params": list(thinker.parameters()), "lr": 1e-3 * args.rate})
        log = fit(arm, loss, groups, args.steps)
        log[-1]["stages"] = {task: s.reached for task, s in stages.items()}
        return thinker, log

    def solve(arm: str, thinker: nn.Module, prompt: Tensor, task: str, at_random: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Answer token per problem, tokens written per problem, and the answers of all surviving paths."""
        n = len(prompt)
        if arm == "text":  # writes freely; an answer counts only behind its own "Answer:"
            out = core.model(input_ids=prompt, use_cache=True)
            made, limit = [], max(OOD_HOPS) + len(ask) + 3
            for _ in range(limit):
                made.append(core.lm_head(out.last_hidden_state[:, -1:]).argmax(-1))
                text = torch.cat(made, 1)
                done = (text[:, :-1] == ask[-1]).any(1)
                if done.all():
                    break
                out = core.model(input_ids=made[-1], past_key_values=out.past_key_values, use_cache=True)
            at = (text == ask[-1]).int().argmax(1) + 1
            answer = torch.where(done, text.gather(1, at.clamp(max=text.shape[1] - 1)[:, None])[:, 0], -1)
            return answer, torch.where(done, at + 1, text.shape[1]), answer[:, None]
        t = thinker.think(core, prompt, 0 if arm == "direct" else None, pick_at_random=at_random, hide=hide[task])
        fed = torch.tensor([ask], device="cuda").expand(n * t.width, -1)
        seen = F.pad(t.seen, (0, len(ask)), value=1)
        hidden = core.model(input_ids=fed, past_key_values=t.cache, attention_mask=seen, use_cache=True).last_hidden_state[:, -1]
        answers = core.lm_head(hidden).argmax(-1).view(n, t.width)
        score = t.values.sum(-1) if t.values.shape[-1] else torch.zeros(n, t.width, device="cuda")
        pick = (torch.rand_like(score) if at_random else score).argmax(-1, keepdim=True)
        return answers.gather(1, pick)[:, 0], torch.ones(n, device="cuda"), answers

    @torch.no_grad()
    def evaluate(arm: str, thinker: nn.Module) -> dict:
        model.eval()
        thinker.eval()
        torch.manual_seed(args.seed)
        hidden = arm in ("coconut", "single", "tree")
        cells, written = {}, []
        for task in TASKS:
            for hops in TRAIN_HOPS + OOD_HOPS:
                prompt, tail = batch(random.Random(f"test {args.seed} {task} {hops}"), args.n_eval, task, hops)
                truth = tail[:, -1]
                answer, count, every = solve(arm, thinker, prompt, task)
                cell = {"right": (answer == truth).float().mean().item()}
                written.append(count.float().mean().item())
                if arm == "tree":
                    cell["any path"] = (every == truth[:, None]).any(1).float().mean().item()
                    cell["paths agree"] = (every[:, 0] == every[:, 1]).float().mean().item()
                    cell["random"] = (solve(arm, thinker, prompt, task, True)[0] == truth).float().mean().item()
                if hidden:  # every thought is replaced by the one of another question
                    hook = thinker.bridge.register_forward_hook(lambda _m, _a, out: out.roll(len(out) // args.n_eval, 0))
                    cell["swapped"] = (solve(arm, thinker, prompt, task)[0] == truth).float().mean().item()
                    hook.remove()
                cells[f"{task} {hops}"] = cell
        times = []
        for task in TASKS:
            for i in range(args.n_latency + 2):
                prompt, _ = batch(random.Random(f"time {i}"), 1, task, 4)
                times += [timed(solve, arm, thinker, prompt, task)[1]][: i >= 2]  # the first two warm up
        return {"cells": cells, "tokens": sum(written) / len(written), "ms": sum(times) / len(times)}

    results, logs = finished_arms(dest, vars(args))  # each arm sets its own seeds, so stopping changes nothing
    for name, arm in arms.items():
        if name in results:
            continue
        thinker, logs[name] = train(arm)
        results[name] = evaluate(arm, thinker)
        print(f"  {name}: {results[name]}", flush=True)
        save(dest, {"args": vars(args), "results": results, "train_log": logs})

    def mean(name: str, tasks: tuple[str, ...], hops: tuple[int, ...], key: str = "right") -> str:
        got = [results[name]["cells"][f"{t} {h}"].get(key) for t in tasks for h in hops]
        return "" if None in got else f"{sum(got) / len(got):.1%}"

    groups = [(t, h) for h in (TRAIN_HOPS, OOD_HOPS) for t in TASKS]
    lines = [
        "| Arm | In distribution, 2-4 steps | Out of distribution, 5-6 steps | Deduction 2-4 | Tracking 2-4 | Deduction 5-6 "
        "| Tracking 5-6 | Tokens written | ms per problem |",
        "|---|" + "---:|" * 8,
    ]
    for name, r in results.items():
        cells = [mean(name, TASKS, TRAIN_HOPS), mean(name, TASKS, OOD_HOPS)] + [mean(name, (t,), h) for t, h in groups]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {r['tokens']:.1f} | {r['ms']:.0f} |")
    lines += [
        "",
        "What the hidden thoughts and the search do (same trained models):",
        "",
        "| Check | In distribution | Out of distribution |",
        "|---|---:|---:|",
    ]
    tree = next(n for n, a in arms.items() if a == "tree")
    checks = [(f"{n}, thoughts of another question", n, "swapped") for n, a in arms.items() if a in ("coconut", "single", "tree")]
    checks += [
        ("Tree, thoughts and final path picked at random", tree, "random"),
        ("Tree, at least one surviving path is right", tree, "any path"),
        ("Tree, both surviving paths give the same answer", tree, "paths agree"),
    ]
    for label, name, key in checks:
        lines.append(f"| {label} | {mean(name, TASKS, TRAIN_HOPS, key)} | {mean(name, TASKS, OOD_HOPS, key)} |")
    lines += [
        "",
        f"{args.n_eval} unseen problems per task and number of steps. Guessing gives 50% on deduction and 10% on tracking. The "
        f"thinking arms use {TICKS} ticks for every problem and write only the answer. ms: one problem at a time, 4 steps.",
        f"All arms are trained: {args.steps} steps x {args.batch} on the same problems; {args.model_id}; learning rate x {args.rate:g}; seed {args.seed}; "
        f"{sum(x[-1]['seconds'] for x in logs.values()) / 60:.0f} minutes of training. Problems are generated in the style of ProsQA, not taken from it."
        + (" With hidden thoughts, no token after the first thought can see the question." if args.must_use else ""),
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "results": results, "train_log": logs}
    save(dest, record, "# Tree search inside hidden thoughts\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
