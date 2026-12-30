"""Does a tree search help hidden thoughts once the thoughts themselves work? Two stages, trained one after the other.

Stage 1 trains the LLM to think along one path of int64 thoughts, with the question hidden once thinking starts.
Stage 2 freezes all of that and trains only the value head, which picks 2 of 8 thoughts per tick.
The problems are those of bench_latent_tree_search.py: training on 2 to 4 steps, testing on 2 to 6.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import bench_latent_tree_search as bench  # noqa: E402
from bench_latent_tree_search import LETTERS, OOD_HOPS, TASKS, TICKS, TRAIN_HOPS  # noqa: E402
from common import Stages, fit, load_lm, out_path, replace, save  # noqa: E402

from bitwalk import BitWalkTreeReasoner  # noqa: E402
from bitwalk.latent_tree import Thoughts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=12000, help="stage 1")
    parser.add_argument("--rate", type=float, default=0.25, help="factor on the stage 1 learning rates")
    parser.add_argument("--value_steps", type=int, default=1000, help="stage 2")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n_eval", type=int, default=256, help="unseen problems per task and number of steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/tree_decoupled_must_use", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, ["thinker"], args.allow_download)
    core = model.get_base_model()  # the LoRA layers sit inside it
    weight = core.get_input_embeddings().weight
    ids = lambda text: tok(text, add_special_tokens=False).input_ids  # noqa: E731
    symbol = {x: ids(f" {x}")[0] for x in LETTERS} | {str(d): ids(str(d))[0] for d in range(10)}
    ask = ids("\nAnswer:")

    def problem(rng: random.Random, task: str, hops: int) -> tuple[list[int], list[int], int]:
        """Prompt, what follows without hidden thinking (steps, "Answer:", answer), and the question's length."""
        text, steps, answer = getattr(bench, task)(rng, hops)
        prompt = ids(text + "\nThoughts:")
        return prompt, [symbol[s] for s in steps] + ask + [symbol[answer]], len(prompt) - len(ids(text[: text.index("\n")]))

    def batch(rng: random.Random, n: int, task: str, hops: int) -> tuple[Tensor, Tensor, int]:
        prompts, tails, hide = zip(*(problem(rng, task, hops) for _ in range(n)))
        assert len(set(hide)) == 1  # every question of a task has the same length
        return torch.tensor(prompts, device="cuda"), torch.tensor(tails, device="cuda"), hide[0]

    def follow(t: Thoughts, tail: Tensor) -> Tensor:
        """Logits (n, width, L, vocabulary) for every token of ``tail`` after each surviving path."""
        fed = tail[:, :-1].repeat_interleave(t.width, 0)
        seen = F.pad(t.seen, (0, fed.shape[1]), value=1)
        rest = core.model(input_ids=fed, past_key_values=t.cache, attention_mask=seen, use_cache=True).last_hidden_state
        return core.lm_head(torch.cat([t.hidden, rest], 1)).float().unflatten(0, (len(tail), t.width))

    def outcome(t: Thoughts, tail: Tensor) -> Tensor:
        """(n, width): does each surviving path give the right answer?"""
        return follow(t, tail[:, -len(ask) - 1 :])[:, :, -1].argmax(-1) == tail[:, -1:]

    # Stage 1
    path = BitWalkTreeReasoner(weight, ticks=TICKS, branches=1, width=1)
    kept = ROOT / "checkpoints" / dest.name / "stage1.pt"
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    first = {k: v for k, v in vars(args).items() if k in ("model_id", "steps", "rate", "batch", "seed")}
    old = torch.load(kept, weights_only=True) if kept.exists() else {}
    if old.get("args") == first:
        for k, p in trainable.items():
            p.data.copy_(old["lora"][k])
        path.load_state_dict(old["thinker"])
        log = old["log"]
    else:
        rng, stages = random.Random(f"train {args.seed}"), {task: Stages(max(TRAIN_HOPS)) for task in TASKS}

        def loss(step: int) -> Tensor:
            task, hops = rng.choice(TASKS), rng.choice(TRAIN_HOPS)
            prompt, tail, hide = batch(rng, args.batch, task, hops)
            gone = min(hops, stages[task].now)
            t = path.think(core, prompt, TICKS if gone == hops else gone, hide=hide)
            logits, tail = follow(t, tail[:, gone:])[:, 0], tail[:, gone:]
            value = F.cross_entropy(logits.flatten(0, 1), tail.flatten(), reduction="sum") / len(tail)
            stages[task].update(step, value.item() / (tail.shape[1] - len(ask)))
            return value

        model.train()
        lora, rest = list(trainable.values()), [p for k, p in path.named_parameters() if not k.startswith("value.")]
        log = fit("stage 1", loss, [{"params": lora, "lr": 2e-4 * args.rate}, {"params": rest, "lr": 1e-3 * args.rate}], args.steps)
        log[-1]["stages"] = {task: s.reached for task, s in stages.items()}
        kept.parent.mkdir(parents=True, exist_ok=True)
        replace(kept, lambda p: torch.save({"args": first, "lora": trainable, "thinker": path.state_dict(), "log": log}, p))
        torch.cuda.empty_cache()

    # Stage 2
    model.requires_grad_(False).eval()
    tree = BitWalkTreeReasoner(weight, ticks=TICKS, temperature=0.5, alpha=0.25, greedy_first=True)
    tree.load_state_dict(path.state_dict())
    tree.requires_grad_(False).value.requires_grad_(True)
    frozen = {k: v.clone() for k, v in tree.state_dict().items() if not k.startswith("value.")}
    rng, share = random.Random(f"value {args.seed}"), []

    def value_loss(_: int) -> Tensor:
        prompt, tail, hide = batch(rng, 2 * args.batch, rng.choice(TASKS), rng.choice(TRAIN_HOPS))
        with torch.no_grad():  # branches are kept at random, so the head also sees what bad thoughts lead to
            t = tree.think(core, prompt, pick_at_random=True, hide=hide)
            right = outcome(t, tail).float()
        share.append(right.mean().item())
        logits = tree.value(tree.codec.encode(t.paths))
        return F.binary_cross_entropy_with_logits(logits, right[..., None].expand_as(logits))

    value_log = fit("stage 2", value_loss, [{"params": list(tree.value.parameters()), "lr": 1e-3}], args.value_steps)
    assert all(v.equal(frozen[k]) for k, v in tree.state_dict().items() if k in frozen)

    arms = {  # reasoner, options, whether paths are picked at random, thoughts of another question
        "Stage 1 only: one path": (path, {}, False, False),
        "Stage 2: tree, value head picks 2 of 8": (tree, {"keep_greedy": True}, False, False),
        "Control: tree, 2 of 8 at random": (tree, {"pick_at_random": True}, True, False),
        "Control: one path kept, the other at random": (tree, {"pick_at_random": True, "keep_greedy": True}, True, False),
        "Control: one path, thoughts of another question": (path, {}, False, True),
        "Control: tree, thoughts of another question": (tree, {"keep_greedy": True}, False, True),
    }
    cells = [(task, hops) for task in TASKS for hops in TRAIN_HOPS + OOD_HOPS]

    @torch.no_grad()
    def evaluate(reasoner: BitWalkTreeReasoner, options: dict, at_random: bool, swap: bool) -> dict:
        torch.manual_seed(args.seed)
        right, any_path, differ = {}, {}, {}
        for task, hops in cells:
            prompt, tail, hide = batch(random.Random(f"test {args.seed} {task} {hops}"), args.n_eval, task, hops)
            hook = reasoner.bridge.register_forward_hook(lambda _m, _a, out: out.roll(len(out) // args.n_eval * swap, 0))
            t = reasoner.think(core, prompt, hide=hide, **options)
            hook.remove()
            good = outcome(t, tail)
            score = torch.rand(good.shape, device="cuda") if at_random or not t.values.shape[-1] else t.values.sum(-1)
            key = f"{task} {hops}"
            right[key] = good.gather(1, score.argmax(-1, keepdim=True))[:, 0].int().tolist()
            any_path[key] = good.any(1).float().mean().item()
            differ[key] = (t.paths != t.paths[:, :1]).flatten(1).any(1).float().mean().item()
        return {"right": right, "any path": any_path, "paths differ": differ}

    results = {name: evaluate(*arm) for name, arm in arms.items()}

    def flat(name: str, tasks: tuple[str, ...], hops: tuple[int, ...]) -> Tensor:
        return torch.tensor([results[name]["right"][f"{t} {h}"] for t in tasks for h in hops]).flatten().float()

    lines = [
        "| Arm | In distribution, 2-4 steps | Out of distribution, 5-6 steps | Deduction 2-4 | Tracking 2-4 | Deduction 5-6 | Tracking 5-6 |",
        "|---|" + "---:|" * 6,
    ]
    groups = [(TASKS, TRAIN_HOPS), (TASKS, OOD_HOPS)] + [((t,), h) for h in (TRAIN_HOPS, OOD_HOPS) for t in TASKS]
    for name in arms:
        lines.append(f"| {name} | " + " | ".join(f"{flat(name, *g).mean():.1%}" for g in groups) + " |")
    one, search, _, fair, *_ = arms
    lines += ["", "| Same problems, difference in points | 2-4 steps | 5-6 steps |", "|---|---:|---:|"]
    for label, a, b in (("Tree minus one path", search, one), ("Value head minus random second path", search, fair)):
        row = []
        for hops in (TRAIN_HOPS, OOD_HOPS):
            d = 100 * (flat(a, TASKS, hops) - flat(b, TASKS, hops))
            half = 1.96 * d.std() / len(d) ** 0.5
            row.append(f"{d.mean():+.1f} ({d.mean() - half:+.1f} to {d.mean() + half:+.1f})")
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    lines += ["", "| Tree | 2-4 steps | 5-6 steps |", "|---|---:|---:|"]
    for label, key in (("At least one of the two paths is right", "any path"), ("The two paths hold different thoughts", "paths differ")):
        means = [sum(results[search][key][f"{t} {h}"] for t in TASKS for h in hs) / len(TASKS) / len(hs) for hs in (TRAIN_HOPS, OOD_HOPS)]
        lines.append(f"| {label} | " + " | ".join(f"{x:.1%}" for x in means) + " |")
    passed = ", ".join(f"{task} {len(at)} of {max(TRAIN_HOPS)}" for task, at in log[-1]["stages"].items())
    lines += [
        "",
        f"{args.n_eval} unseen problems per task and number of steps; intervals are 95%. Guessing gives 50% on deduction and 10% on tracking. "
        "The question is hidden from every token after the first thought.",
        f"Stage 1: {args.steps} steps x {args.batch}, learning rate x {args.rate:g}, {log[-1]['seconds'] / 60:.0f} minutes; written steps taken away: {passed}. "
        f"Stage 2: {args.value_steps} steps x {2 * args.batch} on the value head alone, {value_log[-1]['seconds'] / 60:.0f} minutes; "
        f"{sum(share) / len(share):.1%} of its training paths were right. {args.model_id}; seed {args.seed}.",
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "results": results, "train_log": {"stage 1": log, "stage 2": value_log}}
    save(dest, record, "# Tree search on top of a trained single path\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
