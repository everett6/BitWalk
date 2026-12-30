"""Can small layers of their own do the thinking, in int64 registers, between one LLM pass in and one LLM pass out?

The LLM is frozen for the core arms: it reads the prompt once, the core takes its steps alone, and the LLM writes the answer
after the core's soft tokens. The direct and written arms are the same LLM with LoRA, trained on the same problems.

- chain, sums: trained on 2 to 8 steps, tested up to 64. The LLM's answer sees only the soft tokens.
- traps: a branching map with dead ends, trained on 2 to 4 roads, tested up to 6.
- repair: one wrong line in a list function. The LLM sees the code again when it writes the line; hidden tests are the judge.

All core arms learn from the same written steps as the written arm (Rosetta loss). The tree and "one path" of the tree arm
are the same trained core, so their difference is the search alone.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import thoughts as tasks  # noqa: E402
from common import Stages, finished_arms, fit, load_lm, out_path, param_count, save  # noqa: E402
from thoughts import Batch, Lab, Row, Words, patch, pieces, said, same  # noqa: E402

from bitwalk.fsq_language import annealed, bit_usage_loss  # noqa: E402
from bitwalk.programs import run_tests  # noqa: E402
from bitwalk.thinking_core import BitWalkThinkingCore  # noqa: E402

TRAIN = {"chain": range(2, 9), "sums": range(2, 9), "traps": range(2, 5), "repair": (3,)}
BRIDGE_RATE, CORE_RATE = 1e-4, 4e-4  # with 1e-3 the core was several times slower to learn how to look a road up
TEST = {"chain": (4, 8, 16, 32, 64), "sums": (4, 8, 16, 32, 64), "traps": (2, 3, 4, 5, 6), "repair": (3,)}
ARMS = ("direct_answer", "text_cot", "coconut_continuous_loop", "bitwalk_core_1path", "bitwalk_core_hash_tree")
BF16 = {"device_type": "cuda", "dtype": torch.bfloat16}  # the weights stay float32: BF16 would round small updates away


def longest(progress: float, most: int) -> int:
    """Steps per problem at the latest: more than 1 after half of training, all from 80% on. Normally a new step is added as
    soon as 90% of the last steps are right. By the clock alone, longer paths came before "sums" had learned to look one line
    up, which takes over 1,000 steps and then happens suddenly; after that it never did."""
    return min(most, 1 + int(max(0.0, progress - 0.5) / 0.3 * (most - 1)))


def places(progress: float) -> int:
    """Lines in a chain or sums problem while the core trains: 4 at first, all from 30% on; tests always have all. Finding one
    line among 20 is learned suddenly and late. With stand-ins for the LLM's states it took 1,100 steps or more, with short lists first 600."""
    return min(tasks.PLACES, 4 + int(progress / 0.3 * (tasks.PLACES - 4)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--value_steps", type=int, default=1000, help="for the head that scores paths, after the core is trained")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n_eval", type=int, default=256, help="unseen problems per task and number of steps")
    parser.add_argument("--n_latency", type=int, default=10, help="problems timed one at a time, at the longest length")
    parser.add_argument("--tasks", nargs="+", default=list(TEST), choices=list(TEST))
    parser.add_argument("--d_core", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--registers", type=int, default=2)
    parser.add_argument("--branches", type=int, default=8)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--tau", action="store_true", help="soft bits that harden during training; on its own this hurt long paths")
    parser.add_argument("--no_memory", action="store_true", help="the core sees only its first registers, not the prompt's states")
    parser.add_argument("--balance", type=float, default=0.1, help="weight of the bit usage loss")
    parser.add_argument("--rosetta", type=float, default=1.0, help="weight of the Rosetta loss")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/thinking_core", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, [f"{t}_{a}" for t in args.tasks for a in ARMS[:2]], args.allow_download)
    lab = Lab(tok, model)

    def problems(task: str, rng: random.Random, n: int, hops: int, **size: int) -> list[Row]:
        return [getattr(tasks, task)(rng, hops, **size) for _ in range(n)]

    def begin(core: BitWalkThinkingCore, b: Batch) -> tuple:
        with torch.no_grad():
            hidden = lab.core.model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).last_hidden_state
        with torch.autocast(**BF16):
            return *core.begin(hidden, lab.embed(b.ids), b.mask), b.hidden

    def context(task: str, b: Batch) -> tuple:
        """What the LLM sees besides the soft tokens when it answers."""
        return (b, b.mask) if task == "repair" else (None, None)

    def train_lora(task: str, arm: str) -> list[dict]:
        rng, (parts, size) = random.Random(f"train {args.seed}"), pieces(task, args.batch)
        model.set_adapter(f"{task}_{arm}")
        model.train()

        def loss(_: int) -> Tensor:
            k = rng.choice(TRAIN[task])
            b = lab.pack(problems(task, rng, size, k))
            return lab.read(b, b.mask, None, *lab.tail(b, 0 if arm == "text_cot" else k)) / (k + 1 if arm == "text_cot" else 1)

        return fit(f"{task} {arm}", loss, [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4}], args.steps, parts)

    def train_core(task: str, arm: str, words: Words) -> tuple[BitWalkThinkingCore, list[dict]]:
        torch.manual_seed(args.seed)
        rng, tree, (parts, size) = random.Random(f"train {args.seed}"), arm == ARMS[4], pieces(task, args.batch)
        core = BitWalkThinkingCore(
            lab.embed.weight, args.d_core, args.layers, args.registers, args.branches if tree else 1,
            snap=arm != ARMS[2], memory=not args.no_memory, words=words.vectors, tokens=words.tokens,
        )  # fmt: skip

        stages = Stages(max(TRAIN[task]) - 1)

        def loss(piece: int) -> Tensor:
            most, progress = max(TRAIN[task]), piece / parts / args.steps
            core.fsq.tau = annealed(progress) if args.tau else None
            k = most if len(TRAIN[task]) == 1 else rng.randint(1, max(stages.now + 1, longest(progress, most)))
            short = {"places": places(progress)} if task in ("chain", "sums") else {}
            b = lab.pack(problems(task, rng, size, k, **short))
            with torch.autocast(**BF16):
                last, steps, bits = core.guided(*begin(core, b), words.rows(b), 0.8 * max(0.0, 1 - progress / 0.8))
                right = said(core.fsq.read_back(last.bits.flatten(-2)), words.rows(b)[:, -1:])
            stages.update(piece // parts, 1 - right.float().mean().item())
            # The steps teach the core and the answer only the bridge that translates a finished thought. When the answer's
            # loss also reached the core through the LLM, it drowned the steps: 0% instead of 67% of single steps were right.
            answer = lab.read(*context(task, b), core.decode(last.v[:, 0].detach()), *lab.tail(b, len(b.steps[0])))
            return answer + args.rosetta * steps + (args.balance * bit_usage_loss(bits) if core.snap else 0)

        def value_loss(_: int) -> Tensor:
            b = lab.pack(problems(task, rng, size, rng.choice(TRAIN[task])))
            with torch.no_grad(), torch.autocast(**BF16):  # paths are kept at random, so the head also sees where bad thoughts lead
                t = core.think_tree(*begin(core, b), len(b.steps[0]), args.width, pick_at_random=True)
            right = torch.stack([exact(task, b, core.decode(v)) for v in t.v.unbind(1)], 1).float()
            seen = core.fsq.codec.encode(t.codes).flatten(-2)
            keep = t.alive[..., None].expand(seen.shape[:-1])
            return F.binary_cross_entropy_with_logits(core.value(seen)[keep], right[..., None].expand_as(keep)[keep])

        named = [(n.split(".")[0], p) for n, p in core.named_parameters()]
        groups = [
            {"params": [p for n, p in named if n == "decode"], "lr": BRIDGE_RATE, "warmup": 200},
            # The way in never touches the LLM's output, and at the bridge's rate it had not learned to read numbers in time.
            {"params": [p for n, p in named if n == "encode"], "lr": CORE_RATE, "warmup": 200},
            {"params": [p for n, p in named if n not in ("encode", "decode", "value")], "lr": CORE_RATE},
        ]
        log = fit(f"{task} {arm}", loss, groups, args.steps, parts)
        if tree:
            log += fit(f"{task} value head", value_loss, [{"params": list(core.value.parameters()), "lr": 1e-3}], args.value_steps, parts)
        return core, log

    @torch.no_grad()
    def exact(task: str, b: Batch, soft: Tensor) -> Tensor:
        """(n,) bool: would the LLM write exactly the right answer after these soft tokens?"""
        tail, labels = lab.tail(b, len(b.steps[0]))
        seen, mask = context(task, b)
        parts = ([lab.embed(b.ids)] if seen else []) + [soft.to(lab.embed.weight.dtype), lab.embed(tail[:, :-1])]
        x = torch.cat(parts, 1)
        mask = F.pad(mask, (0, x.shape[1] - mask.shape[1]), value=1) if seen else None
        logits = lab.core.lm_head(lab.core.model(inputs_embeds=x, attention_mask=mask, use_cache=False).last_hidden_state[:, -tail.shape[1] :])
        return ((logits.argmax(-1) == labels) | (labels == -100)).all(-1)

    def solve(task: str, arm: str, core: BitWalkThinkingCore | None, b: Batch, hops: int, words: Words, roll: int = 0) -> tuple:
        """Texts, tokens written, and the core's states if it follows one path. ``roll`` hands every problem another one's result."""
        if core is None:
            most = 48 + (arm == "text_cot") * hops * (words.tokens + 1)
            return *lab.write(b, b.mask, None, most, ask=arm != "text_cot"), None
        states = None
        with torch.autocast(**BF16):
            if arm.startswith("bitwalk_core_hash_tree"):
                v = core.think_tree(*begin(core, b), hops, args.width, pick_at_random="random" in arm).v[:, 0]
            else:
                states = core.think(*begin(core, b), hops)
                v = states[-1].v[:, 0]
        return *lab.write(*context(task, b), core.decode(v.roll(roll, 0)), 48), states

    def judge(task: str, texts: list[str], rows: list[Row]) -> list[bool]:
        if task != "repair":
            return [same(t, r) for t, r in zip(texts, rows)]
        fixed = [patch(r.program[1], t.split("Answer:")[-1].strip().split("\n")[0]) for t, r in zip(texts, rows)]
        return run_tests(fixed, [r.program[0] for r in rows])

    @torch.no_grad()
    def evaluate(task: str, arm: str, core: BitWalkThinkingCore | None, words: Words) -> dict:
        model.eval()
        out = {"right": {}, "swapped": {}, "tokens": {}, "steps_right": {}}
        if core is not None:
            core.eval()
        for hops in TEST[task]:
            rows = problems(task, random.Random(f"test {args.seed} {task} {hops}"), args.n_eval, hops)
            right, swapped, tokens, told = [], [], 0, 0
            for i in range(0, len(rows), 64):
                part = rows[i : i + 64]
                b = lab.pack(part)
                texts, count, states = solve(task, arm, core, b, hops, words)
                right += judge(task, texts, part)
                tokens += count * len(part)
                if core is not None:
                    swapped += judge(task, solve(task, arm, core, b, hops, words, roll=1)[0], part)
                if states:  # a look inside: is the thought still the right one after this many steps?
                    inside = torch.cat([s.bits.flatten(-2) for s in states], 1)
                    told = told + said(core.fsq.read_back(inside), words.rows(b)).float().sum(0)
            out["right"][hops], out["tokens"][hops] = sum(right) / len(rows), tokens / len(rows)
            if swapped:
                out["swapped"][hops] = sum(swapped) / len(rows)
            if torch.is_tensor(told):
                out["steps_right"][hops] = (told / len(rows)).tolist()
        singles = [lab.pack([r]) for r in problems(task, random.Random("time"), args.n_latency + 1, hops)]
        solve(task, arm, core, singles[0], hops, words)  # warm-up
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        clock = time.perf_counter()
        for b in singles[1:]:
            solve(task, arm, core, b, hops, words)
        torch.cuda.synchronize()
        out["ms"], out["mb"] = (time.perf_counter() - clock) * 1000 / args.n_latency, torch.cuda.max_memory_allocated() / 2**20
        if core is not None:
            b = singles[1]
            with torch.autocast(**BF16):
                start = begin(core, b)
                torch.cuda.synchronize()
                clock = time.perf_counter()
                core.think_tree(*start, hops, args.width) if "tree" in arm and "one path" not in arm else core.think(*start, hops)
                torch.cuda.synchronize()
            out["ms_per_step"] = (time.perf_counter() - clock) * 1000 / hops
        return out

    results, logs = finished_arms(dest, vars(args))  # each arm sets its own seeds, so stopping changes nothing
    for task in args.tasks:
        words = Words(lab, problems(task, random.Random("words"), 2000 if task == "repair" else 300, max(TRAIN[task])))
        for arm in ARMS:
            name = f"{task} | {arm}"
            if name in results:
                continue
            core, shown = None, [arm]
            if arm in ARMS[:2]:
                logs[name] = train_lora(task, arm)
                results[name] = evaluate(task, arm, None, words)
            else:
                with model.disable_adapter():
                    # No LoRA weight may ask for gradients, or they would pile up behind the frozen LLM.
                    asked = [p for p in model.parameters() if p.requires_grad]
                    model.requires_grad_(False).eval()
                    core, logs[name] = train_core(task, arm, words)
                    if arm == ARMS[4]:
                        shown += [f"{arm}, one path", f"{arm}, paths kept at random"]
                    for x in reversed(shown):  # the arm itself last, because its result marks it as finished
                        results[f"{task} | {x}"] = evaluate(task, x if "one path" not in x else "one path", core, words)
                    results[name]["parameters"] = param_count(p for n, p in core.named_parameters() if not n.startswith(("fsq.rosetta", "speaker")))
                    for p in asked:
                        p.requires_grad_(True)
            print(f"  {name}: { {k: v for k, v in results[name].items() if k != 'steps_right'} }", flush=True)
            save(dest, {"args": vars(args), "results": results, "train_log": logs})
            del core
            torch.cuda.empty_cache()
    results = {k: {x: {int(h): y for h, y in v.items()} if isinstance(v, dict) else v for x, v in r.items()} for k, r in results.items()}

    lines = []
    for task in args.tasks:
        head = TEST[task]
        cells = lambda x: " | ".join(f"{x[h]:.1%}" for h in head)  # noqa: E731
        names = [f"{h} steps{'' if h in TRAIN[task] else ', never trained'}" for h in head]
        lines += [f"## {task}", "", f"| Pass@1 | {' | '.join(names)} | Tokens written | ms per problem | ms per hidden step | Peak VRAM (MB) |", "|---|" + "---:|" * (len(head) + 4)]
        mine = {k.split(" | ")[1]: r for k, r in results.items() if k.startswith(f"{task} | ")}
        order = [*ARMS, *(x for x in mine if x not in ARMS)]
        for arm in order:
            r = mine[arm]
            each = f"{r['ms_per_step']:.2f}" if "ms_per_step" in r else ""
            label, _, extra = arm.partition(", ")
            lines.append(f"| `{label}`{', ' + extra if extra else ''} | {cells(r['right'])} | {r['tokens'][head[-1]]:.0f} | {r['ms']:.0f} | {each} | {r['mb']:,.0f} |")
        for arm in ARMS[2:]:
            lines.append(f"| Control: `{arm}`, another problem's thoughts | {cells(mine[arm]['swapped'])} | | | | |")
        if len(head) > 1 and head[-1] >= 16:
            marks = [t for t in (4, 8, 16, 32, 64) if t <= head[-1]]
            lines += ["", f"| Thoughts that still say the right step, {head[-1]}-step problems | " + " | ".join(f"Step {t}" for t in marks) + " |", "|---|" + "---:|" * len(marks)]
            for arm in ARMS[2:4]:
                r = mine[arm]
                lines.append(f"| `{arm}` | " + " | ".join(f"{r['steps_right'][head[-1]][t - 1]:.1%}" for t in marks) + " |")
        lines.append("")
    size = results[f"{args.tasks[0]} | {ARMS[3]}"]["parameters"]
    lines += [
        f"{args.n_eval} unseen problems per column. A guess is right about 5% of the time on chain, 10% on sums and 33% on traps. Time and memory: one problem at a time at the longest length, "
        "with the LLM's passes; memory includes the LLM.",
        f"Core: {size / 1e6:.1f} million weights without the training-only heads, {args.registers} registers of 64 bits, {args.layers} layers, width {args.d_core}; "
        + ("it sees only its first registers, not the prompt." if args.no_memory else "it reads the prompt's states from the one LLM pass at every step.")
        + f" Tree: {args.branches} branches, keeps {args.width}. The number of steps is given to every arm.",
        f"{args.steps} steps x {args.batch} per arm on the same problems; {args.model_id}, frozen for the core arms, LoRA for the first two; seed {args.seed}; "
        f"{sum(x[-1]['seconds'] for x in logs.values()) / 60:.0f} minutes of training.",
    ]
    print("\n" + "\n".join(lines))
    save(dest, {"args": vars(args), "results": results, "train_log": logs}, "# Thinking in small layers of their own\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
