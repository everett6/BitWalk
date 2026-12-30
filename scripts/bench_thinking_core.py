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
import json
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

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
LONG = {"repair"}  # prompts of about 1,000 tokens: smaller batches for the LoRA arms and no recorded training
SEEN = {"repair"}  # the LLM sees the facts again when it answers; elsewhere only the soft tokens


class Data(NamedTuple):
    """A task with real problems instead of made-up ones. Its number of steps is not known in advance, so the core always takes
    max(TRAIN), and its steps see the question. The LLM that writes the answer does not."""

    train: list[Row]
    test: dict[int, list[Row]]  # one column of the report each, by a key of TEST
    columns: list[str]
    judge: Callable[[str, Row], bool]
    note: str


DATA: dict[str, Data] = {}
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


def main(**defaults) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--value_steps", type=int, default=1000, help="for the head that scores paths, after the core is trained")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--eval_samples", type=int, default=128, help="unseen problems per task and number of steps")
    parser.add_argument("--n_latency", type=int, default=10, help="problems timed one at a time, at the longest length")
    parser.add_argument("--tasks", nargs="+", default=list(TEST), choices=list(TEST))
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--skip_existing", action="store_true", help="also keep finished arms of a completed or wider run with the same settings")
    parser.add_argument("--d_core", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--registers", type=int, default=2)
    parser.add_argument("--branches", type=int, default=8)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--tau", action="store_true", help="soft bits that harden during training; on its own this hurt long paths")
    parser.add_argument("--no_memory", action="store_true", help="the core sees only its first registers, not the prompt's states")
    parser.add_argument("--balance", type=float, default=0.02, help="weight of the bit usage loss")
    parser.add_argument("--match", type=float, default=1.0, help="weight of matching the code of the right next step")
    parser.add_argument("--rosetta", type=float, default=0.25, help="weight of reading the step back in words")
    parser.add_argument("--teacher_end", type=float, default=0.2, help="scheduled sampling falls from 0.8 to this")
    parser.add_argument("--corrupt", type=float, default=0.15, help="chance that a training step starts from 1 or 2 wrong bits")
    parser.add_argument("--pad_to", type=int, default=64, help="prompts are padded to a multiple of this, so that recordings can be reused")
    parser.add_argument("--no_cuda_graph", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/thinking_core", help="output path without extension")
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    if args.eval_samples % 64 == 1:
        parser.error("--eval_samples would leave one problem alone, with nobody to swap thoughts with")
    for task in {*args.tasks} & {*DATA}:
        fewest, longest = min(map(len, DATA[task].test.values())), len(DATA[task].test[max(DATA[task].test)])
        if args.eval_samples > fewest or args.n_latency >= longest:
            parser.error(f"{task} has test problems for at most --eval_samples {fewest} and --n_latency {longest - 1}")
    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, [f"{t}_{a}" for t in args.tasks for a in ARMS[:2] if a in args.arms] or ["unused"], args.allow_download)
    lab = Lab(tok, model)

    def problems(task: str, rng: random.Random, n: int, hops: int, held_out: bool = False, **size: int) -> list[Row]:
        if task in DATA:
            return rng.sample(DATA[task].test[hops], n) if held_out else rng.choices(DATA[task].train, k=n)
        return [getattr(tasks, task)(rng, hops, **size) for _ in range(n)]

    def ticks(task: str, hops: int) -> int:
        return max(TRAIN[task]) if task in DATA else hops

    def read(b: Batch, cache: bool = False):
        with torch.no_grad():
            at = (b.mask.cumsum(-1) - 1).clamp(min=0) if cache else None
            return lab.core.model(input_ids=b.ids, attention_mask=b.mask, position_ids=at, use_cache=cache)

    def begin(task: str, core: BitWalkThinkingCore, b: Batch, hidden: Tensor | None = None) -> tuple:
        hidden = read(b).last_hidden_state if hidden is None else hidden
        # Padded after the LLM, which would only waste time on it.
        gap = -b.ids.shape[1] % args.pad_to
        wide = lambda x: F.pad(x, (0, 0, gap, 0))  # noqa: E731
        with torch.autocast(**BF16):
            return *core.begin(wide(hidden), wide(lab.embed(b.ids)), F.pad(b.mask, (gap, 0))), F.pad(b.mask if task in DATA else b.hidden, (gap, 0))

    def context(task: str, b: Batch) -> tuple:
        """What the LLM sees besides the soft tokens when it answers."""
        return (b, b.hidden) if task in SEEN else (None, None)  # in repair nothing is hidden

    def train_lora(task: str, arm: str) -> list[dict]:
        rng, (parts, size) = random.Random(f"train {args.seed}"), pieces(task, args.batch)
        model.set_adapter(f"{task}_{arm}")
        model.train()

        def loss(_: int) -> Tensor:
            k = rng.choice(TRAIN[task])
            b = lab.pack(problems(task, rng, size, k))
            return lab.read(b, b.mask, None, *lab.tail(b, 0 if arm == ARMS[1] else k)) / (k + 1 if arm == ARMS[1] else 1)

        return fit(f"{task} {arm}", loss, [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4}], args.steps, parts)

    def train_cores(task: str, arms: list[str], words: Words) -> dict[str, tuple[BitWalkThinkingCore, list[dict]]]:
        """Trains the cores side by side on the same problems, so that the frozen LLM, over half of the time, reads each prompt once.

        Every core has its own optimizer state, clipping and path length, so none can influence another.
        """
        most, cores, stages, groups, sums, logs = max(TRAIN[task]), {}, {}, [], {a: 0.0 for a in arms}, {a: [] for a in arms}
        for arm in arms:
            torch.manual_seed(args.seed)
            core = cores[arm] = BitWalkThinkingCore(
                lab.embed.weight, args.d_core, args.layers, args.registers, args.branches if arm == ARMS[4] else 1,
                snap=arm != ARMS[2], memory=not args.no_memory, words=words.vectors, tokens=words.tokens,
            )  # fmt: skip
            stages[arm] = Stages(most - 1)
            named = [(n.split(".")[0], p) for n, p in core.named_parameters()]
            groups += [
                {"params": [p for n, p in named if n == "decode"], "lr": BRIDGE_RATE, "warmup": 200, "clip": f"{arm} answer"},
                # The way in never touches the LLM's output, and at the bridge's rate it had not learned to read numbers in time.
                {"params": [p for n, p in named if n == "encode"], "lr": CORE_RATE, "warmup": 200, "clip": arm},
                {"params": [p for n, p in named if n not in ("encode", "decode", "value")], "lr": CORE_RATE, "clip": arm},
            ]

        def loss(piece: int) -> Tensor:
            progress, draw = piece / args.steps, random.Random(f"length {args.seed} {piece}").random()
            short = {"places": places(progress)} if task in ("chain", "sums") else {}
            teacher, batches, total = 0.8 + (args.teacher_end - 0.8) * progress, {}, 0
            for arm, core in cores.items():
                core.fsq.tau = annealed(progress) if args.tau else None
                k = most if len(TRAIN[task]) == 1 else 1 + int(draw * max(stages[arm].now + 1, longest(progress, most)))
                if k not in batches:  # usually the same for all arms
                    b = lab.pack(problems(task, random.Random(f"train {args.seed} {piece}"), args.batch, k, **short))
                    out = read(b, cache=task in SEEN)
                    batches[k] = b, out.last_hidden_state, words.rows(b, k), out.past_key_values
                b, hidden, goal, past = batches[k]
                # While the lists still grow, the lengths change too often for a recording to pay off.
                graph = not (args.no_cuda_graph or args.tau or task in LONG) and short.get("places", tasks.PLACES) == tasks.PLACES
                with torch.autocast(**BF16):
                    last, steps, bits = core.guided(*begin(task, core, b, hidden), goal, teacher, args.corrupt, args.match, args.rosetta, graph)
                    right = said(core.fsq.read_back(last.bits.flatten(-2)), goal[:, -1:])
                stages[arm].update(piece, 1 - right.float().mean().item())
                # The steps teach the core and the answer only the bridge that translates a finished thought. When the answer's
                # loss also reached the core through the LLM, it drowned the steps: 0% instead of 67% of single steps were right.
                answer = lab.read(*context(task, b), core.decode(last.v[:, 0].detach()), *lab.tail(b, k), past)
                mine = answer + steps + (args.balance * bit_usage_loss(bits) if core.snap else 0)
                sums[arm] = sums[arm] + torch.stack([mine.detach(), steps.detach()])
                if arm != arms[-1]:  # the cores share no weights, so each can free its memory before the next one runs
                    mine.backward()
                    mine = mine.detach()
                total = total + mine
            return total

        begun, every = time.time(), max(1, args.steps // 10)

        def note(step: int) -> None:
            if step % every == 0:
                for arm in arms:
                    whole, steps = (sums[arm] / every).tolist()
                    logs[arm].append({"step": step, "loss": round(whole, 4), "steps": round(steps, 4), "seconds": round(time.time() - begun)})
                    print(f"  {task} {arm}: {logs[arm][-1]}", flush=True)
                    sums[arm] = 0.0

        fit(f"{task}, all cores", loss, groups, args.steps, after=note)
        if ARMS[4] in cores:
            core, rng = cores[ARMS[4]], random.Random(f"value {args.seed}")

            def value_loss(_: int) -> Tensor:
                k = rng.choice(TRAIN[task])
                b = lab.pack(problems(task, rng, args.batch, k))
                with torch.no_grad(), torch.autocast(**BF16):  # paths are kept at random, so the head also sees where bad thoughts lead
                    t = core.think_tree(*begin(task, core, b), k, args.width, pick_at_random=True)
                right = torch.stack([exact(task, b, core.decode(v)) for v in t.v.unbind(1)], 1).float()
                seen = core.fsq.codec.encode(t.codes).flatten(-2)
                keep = t.alive[..., None].expand(seen.shape[:-1])
                return F.binary_cross_entropy_with_logits(core.value(seen)[keep], right[..., None].expand_as(keep)[keep])

            logs[ARMS[4]] += fit(f"{task} value head", value_loss, [{"params": list(core.value.parameters()), "lr": 1e-3}], args.value_steps)
        for core in cores.values():
            core.forget()
        torch.cuda.empty_cache()
        return {arm: (cores[arm], logs[arm]) for arm in arms}

    @torch.no_grad()
    def exact(task: str, b: Batch, soft: Tensor) -> Tensor:
        """(n,) bool: would the LLM write exactly the right answer after these soft tokens?"""
        tail, labels = lab.tail(b, max(map(len, b.steps)))
        seen, mask = context(task, b)
        parts = ([lab.embed(b.ids)] if seen else []) + [soft.to(lab.embed.weight.dtype), lab.embed(tail[:, :-1])]
        x = torch.cat(parts, 1)
        mask = F.pad(mask, (0, x.shape[1] - mask.shape[1]), value=1) if seen else None
        logits = lab.core.lm_head(lab.core.model(inputs_embeds=x, attention_mask=mask, use_cache=False).last_hidden_state[:, -tail.shape[1] :])
        return ((logits.argmax(-1) == labels) | (labels == -100)).all(-1)

    def solve(task: str, arm: str, core: BitWalkThinkingCore | None, b: Batch, hops: int, words: Words, hidden: Tensor | None = None) -> tuple:
        """Texts, tokens written, the core's last thoughts, and all its states if it follows one path."""
        if core is None:
            most = 48 + (arm == ARMS[1]) * hops * (words.tokens + 1)
            return *lab.write(b, b.mask, None, most, ask=arm != ARMS[1]), None, None
        states = None
        with torch.autocast(**BF16):
            if arm.startswith(ARMS[4]):
                v = core.think_tree(*begin(task, core, b, hidden), hops, args.width, pick_at_random="random" in arm).v[:, 0]
            else:
                states = core.think(*begin(task, core, b, hidden), hops, use_cuda_graph=not args.no_cuda_graph)
                v = states[-1].v[:, 0]
        return *lab.write(*context(task, b), core.decode(v), 48), v, states

    def judge(task: str, texts: list[str], rows: list[Row]) -> list[bool]:
        if task in DATA:
            return [DATA[task].judge(t.split("Answer:")[-1], r) for t, r in zip(texts, rows)]
        if task != "repair":
            return [same(t, r) for t, r in zip(texts, rows)]
        fixed = [patch(r.program[1], t.split("Answer:")[-1].strip().split("\n")[0]) for t, r in zip(texts, rows)]
        return run_tests(fixed, [r.program[0] for r in rows])

    @torch.no_grad()
    def evaluate(task: str, arm: str, core: BitWalkThinkingCore | None, words: Words) -> dict:
        model.eval()
        out = {"right": {}, "swapped": {}, "tokens": {}, "steps_right": {}, "words_right": {}}
        if core is not None:
            core.eval()
        for hops in TEST[task]:
            rows = problems(task, random.Random(f"test {args.seed} {task} {hops}"), args.eval_samples, hops, held_out=True)
            right, swapped, tokens, told, heard, spoken, k = [], [], 0, 0, 0, 0, ticks(task, hops)
            for i in range(0, len(rows), 64):
                part = rows[i : i + 64]
                b, key = lab.pack(part), (task, hops, i)
                if core is not None and key not in prompts:  # the same frozen LLM reads the same tests for every core arm
                    prompts[key] = read(b).last_hidden_state.cpu()
                texts, count, v, states = solve(task, arm, core, b, k, words, prompts[key].cuda() if core is not None else None)
                right += judge(task, texts, part)
                tokens += count * len(part)
                if core is not None:
                    swapped += judge(task, lab.write(*context(task, b), core.decode(v.roll(1, 0)), 48)[0], part)
                if states:  # a look inside: is the thought still the right one after this many steps?
                    inside = torch.cat([s.bits.flatten(-2) for s in states], 1)
                    made, goal = core.fsq.read_back(inside), words.rows(b, k, unknown=-1)  # a word it cannot say counts as wrong
                    told = told + said(made, goal).float().sum(0)
                    heard, spoken = heard + (made.argmax(-1) == goal).sum().item(), spoken + (goal != -100).sum().item()
            out["right"][hops], out["tokens"][hops] = sum(right) / len(rows), tokens / len(rows)
            if swapped:
                out["swapped"][hops] = sum(swapped) / len(rows)
            if torch.is_tensor(told):
                out["steps_right"][hops], out["words_right"][hops] = (told / len(rows)).tolist(), heard / spoken
        singles = [lab.pack([r]) for r in problems(task, random.Random("time"), args.n_latency + 1, hops, held_out=True)]
        solve(task, arm, core, singles[0], k, words)  # warm-up
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        clock = time.perf_counter()
        for b in singles[1:]:
            solve(task, arm, core, b, k, words)
        torch.cuda.synchronize()
        out["ms"], out["mb"] = (time.perf_counter() - clock) * 1000 / args.n_latency, torch.cuda.max_memory_allocated() / 2**20
        if core is not None:
            b = singles[1]
            with torch.autocast(**BF16):
                start = begin(task, core, b)
                torch.cuda.synchronize()
                clock = time.perf_counter()
                core.think_tree(*start, k, args.width) if "tree" in arm and "one path" not in arm else core.think(*start, k, use_cuda_graph=not args.no_cuda_graph)
                torch.cuda.synchronize()
            out["ms_per_step"] = (time.perf_counter() - clock) * 1000 / k
        return out

    prompts: dict = {}
    results, logs = finished_arms(dest, vars(args))  # each arm sets its own seeds, so stopping changes nothing
    if args.skip_existing:
        same_run = lambda a: {k: v for k, v in a.items() if k not in ("tasks", "arms", "skip_existing", "allow_download")}  # noqa: E731
        for file in (Path(f"{dest}.json"), Path(f"{dest}.partial.json")):
            old = json.loads(file.read_text()) if file.exists() else {"args": {}}
            if same_run(old["args"]) == same_run(vars(args)):
                results, logs = old["results"] | results, old["train_log"] | logs
            elif old["args"]:
                print(f"{file.name} was made with other settings, so its arms are not reused", flush=True)
    for task in args.tasks:
        words = Words(lab, DATA[task].train if task in DATA else problems(task, random.Random("words"), 2000 if task == "repair" else 300, max(TRAIN[task])))
        def done(arm: str) -> None:
            name = f"{task} | {arm}"
            print(f"  {name}: { {k: v for k, v in results[name].items() if k != 'steps_right'} }", flush=True)
            save(dest, {"args": vars(args), "results": results, "train_log": logs})
            torch.cuda.empty_cache()

        todo = [arm for arm in args.arms if f"{task} | {arm}" not in results]
        for arm in (a for a in todo if a in ARMS[:2]):
            logs[f"{task} | {arm}"] = train_lora(task, arm)
            results[f"{task} | {arm}"] = evaluate(task, arm, None, words)
            done(arm)
        todo = [arm for arm in todo if arm in ARMS[2:]]
        if todo:
            with model.disable_adapter():
                # No LoRA weight may ask for gradients, or they would pile up behind the frozen LLM.
                asked = [p for p in model.parameters() if p.requires_grad]
                model.requires_grad_(False).eval()
                cores = train_cores(task, todo, words)
                for arm in todo:
                    core, logs[f"{task} | {arm}"] = cores.pop(arm)
                    shown = [arm, f"{arm}, one path", f"{arm}, paths kept at random"] if arm == ARMS[4] else [arm]
                    for x in reversed(shown):  # the arm itself last, because its result marks it as finished
                        results[f"{task} | {x}"] = evaluate(task, x if "one path" not in x else "one path", core, words)
                    results[f"{task} | {arm}"]["parameters"] = param_count(p for n, p in core.named_parameters() if not n.startswith(("fsq.rosetta", "speaker")))
                    core.forget()
                    del core
                    done(arm)
                for p in asked:
                    p.requires_grad_(True)
    results = {k: {x: {int(h): y for h, y in v.items()} if isinstance(v, dict) else v for x, v in r.items()} for k, r in results.items()}

    lines = []
    for task in args.tasks:
        head = TEST[task]
        cells = lambda x: " | ".join(f"{x[h]:.1%}" for h in head)  # noqa: E731
        names = [f"{h} steps{'' if h in TRAIN[task] else ', never trained'}" for h in head]
        if task in DATA:
            names = DATA[task].columns
        lines += [f"## {task}", "", f"| Pass@1 | {' | '.join(names)} | Tokens written | ms per problem | ms per hidden step | Peak VRAM (MB) |", "|---|" + "---:|" * (len(head) + 4)]
        mine = {k.split(" | ")[1]: r for k, r in results.items() if k.startswith(f"{task} | ")}
        order = [x for x in (*ARMS, *(x for x in mine if x not in ARMS)) if x in mine]
        for arm in order:
            r = mine[arm]
            each = f"{r['ms_per_step']:.2f}" if "ms_per_step" in r else ""
            label, _, extra = arm.partition(", ")
            lines.append(f"| `{label}`{', ' + extra if extra else ''} | {cells(r['right'])} | {r['tokens'][head[-1]]:.0f} | {r['ms']:.0f} | {each} | {r['mb']:,.0f} |")
        for arm in (a for a in ARMS[2:] if a in mine):
            lines.append(f"| Control: `{arm}`, another problem's thoughts | {cells(mine[arm]['swapped'])} | | | | |")
        if len(head) > 1 and head[-1] >= 16:
            marks = [t for t in (4, 8, 16, 32, 64) if t <= head[-1]]
            lines += ["", f"| Thoughts that still say the right step, {head[-1]}-step problems | " + " | ".join(f"Step {t}" for t in marks) + " |", "|---|" + "---:|" * len(marks)]
            for arm in (a for a in ARMS[2:4] if a in mine):
                r = mine[arm]
                lines.append(f"| `{arm}` | " + " | ".join(f"{r['steps_right'][head[-1]][t - 1]:.1%}" for t in marks) + " |")
        if task in DATA:
            for arm in (a for a in ARMS[2:4] if a in mine):
                lines += ["", f"Thoughts of `{arm}`: right words " + ", ".join(f"{mine[arm]['words_right'][h]:.1%} ({n})" for h, n in zip(head, names)) + "."]
        lines.append("")
    spent: dict[str, int] = {}
    for name, x in logs.items():  # the cores of a task train side by side, so their time counts once
        key = name if name.split(" | ")[1] in ARMS[:2] else name.split(" | ")[0]
        spent[key] = max(spent.get(key, 0), *(y["seconds"] for y in x))
    size = max((r.get("parameters", 0) for r in results.values()), default=0)
    lines += [
        f"{args.eval_samples} unseen problems per column. {' '.join(DATA[t].note for t in args.tasks if t in DATA) or 'A guess is right about 5% of the time on chain, 10% on sums and 33% on traps.'} Time and memory: one problem at a time at the longest length, "
        "with the LLM's passes; memory includes the LLM.",
        f"Core: {size / 1e6:.1f} million weights without the training-only heads, {args.registers} registers of 64 bits, {args.layers} layers, width {args.d_core}; "
        + ("it sees only its first registers, not the prompt." if args.no_memory else "it reads the prompt's states from the one LLM pass at every step.")
        + f" Tree: {args.branches} branches, keeps {args.width}. "
        + ("The number of steps is not given: the core always takes the same number." if DATA else "The number of steps is given to every arm."),
        f"{args.steps} steps x {args.batch} per arm on the same problems; {args.model_id}, frozen for the core arms, LoRA for the first two; seed {args.seed}; "
        f"{sum(spent.values()) / 60:.0f} minutes of training, without the head that scores paths.",
    ]
    print("\n" + "\n".join(lines))
    save(dest, {"args": vars(args), "results": results, "train_log": logs}, "# Thinking in small layers of their own\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
