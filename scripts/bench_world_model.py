"""Does it help to imagine a step in int64 codes before running it?

Per step the model proposes operations, predicts the code of each result, or of whole sequences, runs only the most promising
operation, and compares the prediction with the codec's code of the real result. It always goes on from the real result. The worlds and their exact
executors are in worlds.py. The codec is frozen; this script starts only if check_semantic_codec.py let it pass.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from bench_semantic_codec import BF16, MATHS, Arm, Bench, share  # noqa: E402
from common import encode as tokens  # noqa: E402
from common import finished_arms, fit, keep_weights, out_path, param_count, save  # noqa: E402
from textplans import versus  # noqa: E402
from worlds import COLUMNS, WORLDS, Task, draw_task, reserve, tasks  # noqa: E402

from bitwalk.fsq_language import bit_usage_loss  # noqa: E402
from bitwalk.semantic_codec import SemanticCodec  # noqa: E402
from bitwalk.thinking_core import State  # noqa: E402
from bitwalk.world_model import BitWalkWorldModel, Outcome  # noqa: E402

LISTS, PLAN = "\nList: ", "\nOperations: "
Encode = Callable[[list[str]], State]


class Core(NamedTuple):
    snap: bool = True
    blind: bool = False  # the predictor is not told the operation
    talk: bool = True  # the goal is told to the agent that acts


CORES = {"int64": Core(), "predictor without the operation": Core(blind=True), "no message": Core(talk=False), "free vectors": Core(snap=False)}
MODES = {"alone": "most likely operation, nothing imagined", "imagine": "most promising of 4 imagined results", "plan": "best of imagined sequences of up to 3 steps", "run all": "most promising of 4 real results"}


def cores(world: str) -> list[str]:
    return [c for c in CORES if c != ("no message" if world == "equations" else "free vectors")]


def allowed(world) -> Tensor:
    table = torch.zeros(len(world.kinds), 1 + max(max(r) for r in world.numbers.values()), dtype=torch.bool)
    for i, kind in enumerate(world.kinds):
        table[i, list(world.numbers[kind])] = True
    return table


def goals(world, rows: list[Task], encode: Encode, talk: bool) -> Tensor | None:
    return encode([world.text(t.states[-1]) for t in rows]).v if world.goal_known and talk else None


def train(name: str, world, encode: Encode, model: BitWalkWorldModel, core: Core, steps: int, batch: int, seed: int,
          reserved: frozenset, fixed: list[Task] | None = None) -> list[dict]:  # fmt: skip
    """No training task touches a ``reserved`` state. ``fixed`` tasks are learned by heart, to see whether the model can learn at all."""
    rng, device = random.Random(f"world {seed}"), model.allowed.device  # every core of a seed sees the same tasks

    def loss(_: int) -> Tensor:
        rows = fixed or [draw_task(world, rng, "train", reserved) for _ in range(batch)]
        longest = max(len(t.operations) for t in rows)
        # Short tasks are filled up with copies of their end, which the loss leaves out.
        states = [encode([world.text(t.states[min(k, len(t.operations))]) for t in rows]) for k in range(longest + 1)]
        padded = [[t.operations[min(k, len(t.operations) - 1)] for k in range(longest)] for t in rows]
        kinds = torch.tensor([[world.kinds.index(k) for k, _ in ops] for ops in padded], device=device)
        numbers = torch.tensor([[n for _, n in ops] for ops in padded], device=device)
        length, budget = (torch.tensor(x, device=device) for x in ([len(t.operations) for t in rows], [t.budget for t in rows]))

        def run(k: int, a: Tensor, b: Tensor) -> Outcome:
            made = [world.after(t.states[k], (world.kinds[i], n)) if k < len(t.operations) else None for t, i, n in zip(rows, a.tolist(), b.tolist())]
            valid = [m is not None for m in made]
            permitted = [m is not None and not world.hidden(m, reserved) for m in made]
            # A held-out result is neither encoded nor searched from.
            good = [ok and world.reachable(t, m, t.budget - k - 1, reserved) for t, m, ok in zip(rows, made, permitted)]
            state = encode([world.text(m if ok else t.states[0]) for t, m, ok in zip(rows, made, permitted)])
            return Outcome(state, *(torch.tensor(x, device=device) for x in (valid, permitted, good)))

        return sum(model.loss(states, kinds, numbers, length, budget, run, goals(world, rows, encode, core.talk), blind=core.blind).values())

    model.train()
    return fit(name, loss, [{"params": list(model.parameters()), "lr": 4e-4, "warmup": 200, "clip": "model"}], steps)


@torch.no_grad()
def play(world, encode: Encode, model, rows: list[Task], mode: str, core: Core = CORES["int64"], width: int = 4) -> dict:
    """Solves every task within its budget. An operation that is not allowed ends it."""
    now, solved, runs, wrong, steps = [t.states[0] for t in rows], [False] * len(rows), [0] * len(rows), 0, 0
    goal = goals(world, rows, encode, core.talk)
    active = list(range(len(rows)))
    for k in range(max(t.budget for t in rows)):
        active = [i for i in active if not solved[i] and k < rows[i].budget]
        if not active:
            break
        v = encode([world.text(now[i]) for i in active]).v
        message = model.message(v, None if goal is None else goal[active])
        left = torch.tensor([rows[i].budget - k for i in active], device=v.device)  # from the real state now; one less after a step
        if mode == "plan":
            # As deep as the task can need: with the spare step a sequence would run on after the solution.
            kinds, numbers, state = model.plan(v, message, left, (left - world.spare).clamp(1, 3), width)
            kinds, numbers, imagined = kinds[:, None], numbers[:, None], [state]
        else:
            kinds, numbers = model.candidates(v, message, left, width)
            imagined = [model.predict(v, None if core.blind else kinds[:, j], numbers[:, j]) for j in range(1 if mode == "alone" else width)]
        choices = [[(world.kinds[a], b) for a, b in zip(x, y)] for x, y in zip(kinds.tolist(), numbers.tolist())]
        if mode == "run all":
            made = [world.run([now[i] for i in active], [c[j] for c in choices]) for j in range(width)]
            # A choice that cannot be run is encoded as the old state and then ruled out.
            real = [encode([world.text(now[i] if m is None else m) for i, m in zip(active, row)]).v for row in made]
            score = torch.stack([model.promising(r, message, left - 1) for r in real], 1)
            score = score.masked_fill(torch.tensor([[m is None for m in row] for row in made], device=score.device).T, -torch.inf)
        else:
            score = torch.stack([model.promising(s.v, message, left - 1) for s in imagined], 1)
        best = score.argmax(1).tolist()
        after = [made[j][r] for r, j in enumerate(best)] if mode == "run all" else world.run([now[i] for i in active], [c[j] for c, j in zip(choices, best)])
        for i in active:
            runs[i] += width if mode == "run all" else 1
        kept = [r for r, state in enumerate(after) if state is not None]
        if kept:
            right = encode([world.text(after[r]) for r in kept]).codes
            guess = torch.stack([imagined[best[r]].codes[r] for r in kept])
            wrong, steps = wrong + (guess != right).flatten(1).any(1).sum().item(), steps + len(kept)
        for r in kept:
            now[active[r]] = after[r]
            solved[active[r]] = world.solved(rows[active[r]], after[r])
        active = [active[r] for r in kept]
    return {"solved": solved, "runs": runs, "wrong": wrong, "steps": steps}


@torch.no_grad()
def imagine(world, encode: Encode, model, rows: list[Task], read: Callable[[Tensor], list[str]], core: Core) -> dict[int, list[bool]]:
    """Follows the written operations in codes only; right if the decoder writes the real state after every number of steps."""
    out = {}
    v = encode([world.text(t.states[0]) for t in rows]).v
    for k in range(max(len(t.operations) for t in rows)):
        on = [r for r, t in enumerate(rows) if len(t.operations) > k]
        rows, v = [rows[r] for r in on], v[on]
        kinds = torch.tensor([world.kinds.index(t.operations[k][0]) for t in rows], device=v.device)
        numbers = torch.tensor([t.operations[k][1] for t in rows], device=v.device)
        v = model.predict(v, None if core.blind else kinds, numbers).v
        out[k + 1] = [got == world.text(t.states[k + 1]) for got, t in zip(read(v), rows)]
    return out


def written(world, text: str) -> list[tuple[str, int]] | None:
    """Operations from what the LLM wrote, such as "- 5; / 2"."""
    out = []
    for part in text.split(";"):
        m = re.fullmatch(r"\s*(\S+) (\d{1,2})\s*", part)
        if not m or m[1] not in world.kinds or int(m[2]) not in world.numbers[m[1]]:
            return None
        out.append((m[1], int(m[2])))
    return out


def follow(world, rows: list[Task], plans: list) -> dict:
    now, runs = [t.states[0] for t in rows], [0] * len(rows)
    for k in range(max(t.budget for t in rows)):
        on = [i for i, p in enumerate(plans) if p and k < len(p) and now[i] is not None and k < rows[i].budget and not world.solved(rows[i], now[i])]
        for i, state in zip(on, world.run([now[i] for i in on], [plans[i][k] for i in on])):
            now[i], runs[i] = state, runs[i] + 1
    return {"solved": [s is not None and world.solved(t, s) for t, s in zip(rows, now)], "runs": runs, "wrong": 0, "steps": 0}


class Setup(Bench):
    """The LLM with the trained codecs of part 1, a codec for lists, and a LoRA that writes operations as text."""

    def __init__(self, model_id: str, registers: int):
        arms = {"equations": Arm(registers), "equations free": Arm(4, snap=False), "lists": Arm(registers), "equations text": Arm(0), "lists text": Arm(0)}
        super().__init__(model_id, arms=arms)
        rng = random.Random("words")
        used = sorted({t for x in tokens(self.tok, [WORLDS["lists"].text(s) for _ in range(4000) for s in draw_task(WORLDS["lists"], rng, "train").states]) for t in x})
        self.sentence_words, self.list_words = self.words, self.lab.embed.weight[used].detach().float()

    def fresh(self, name: str) -> SemanticCodec:
        self.words = self.list_words if name == "lists" else self.sentence_words
        return self.codec(self.arms[name])

    def load(self, name: str, file: Path) -> SemanticCodec:
        saved, codec = torch.load(file, map_location="cuda", weights_only=True), self.fresh(name)
        codec.load_state_dict(saved["codec"])
        self.use(name)
        mine = self.lora()
        renamed = {re.sub(r"\.arm\d+\.", f".arm{list(self.arms).index(name)}.", k): w for k, w in saved["lora"].items()}
        if mine.keys() != renamed.keys():
            raise ValueError(f"{file} belongs to another model")
        with torch.no_grad():
            for k, w in renamed.items():
                mine[k].copy_(w)
        return codec.eval().requires_grad_(False)

    def encoder(self, codec: SemanticCodec) -> Encode:
        @torch.no_grad()
        def encode(texts: list[str]) -> State:
            once = list(dict.fromkeys(texts))
            parts = [self.look(codec, once[i : i + 256]) for i in range(0, len(once), 256)]
            at = torch.tensor([once.index(t) for t in texts] if len(once) < 64 else list(map({t: i for i, t in enumerate(once)}.get, texts)), device="cuda")
            return State(*(torch.cat(x)[at] for x in zip(*parts)))

        return encode

    def reader(self, name: str, codec: SemanticCodec) -> Callable[[Tensor], list[str]]:
        def read(v: Tensor) -> list[str]:
            self.use(name)
            with torch.autocast(**BF16):
                soft = codec.decode(v[:, 0])
            return [t for x in soft.split(128) for t in self.write(LISTS if name == "lists" else MATHS, x)]

        return read

    def train_lists(self, steps: int, batch: int, balance: float, reserved: frozenset) -> tuple[SemanticCodec, list[dict]]:
        """The codec of part 1 for texts such as [3, 5, 8]."""
        world, rng = WORLDS["lists"], random.Random("lists")
        self.use("lists")
        self.model.train()
        codec = self.fresh("lists")

        def loss(_: int) -> Tensor:
            texts = [world.text(rng.choice(draw_task(world, rng, "train", reserved).states)) for _ in range(batch)]
            state = self.look(codec, texts)
            with torch.autocast(**BF16):
                soft = codec.decode(state.v[:, 0])
            tail, labels = self.tail(LISTS, texts)
            return self.lab.read(None, None, soft, tail, labels) * len(labels) / (labels != -100).sum() + balance * bit_usage_loss(state.bits)

        groups = [{"params": list(self.lora().values()), "lr": 2e-4, "clip": "llm"}, {"params": list(codec.parameters()), "lr": 4e-4, "warmup": 200, "clip": "codec"}]
        log = fit("codec for lists", loss, groups, steps)
        self.model.eval()
        return codec.eval().requires_grad_(False), log

    def ask(self, world, rows: list[Task]) -> list[str]:
        return [world.text(t.states[0]) + (" to " + world.text(t.states[-1]) if world.goal_known else "") for t in rows]

    def train_text(self, name: str, steps: int, batch: int, reserved: frozenset) -> list[dict]:
        world, rng = WORLDS[name], random.Random("world 0")
        self.use(f"{name} text")
        self.model.train()

        def loss(_: int) -> Tensor:
            rows = [draw_task(world, rng, "train", reserved) for _ in range(batch)]
            tail, labels = self.tail(PLAN, ["; ".join(f"{k} {n}" for k, n in t.operations) for t in rows])
            b = self.prompt(self.ask(world, rows))
            return self.lab.read(b, b.mask, None, tail, labels) * len(labels) / (labels != -100).sum()

        log = fit(f"{name}, text", loss, [{"params": list(self.lora().values()), "lr": 2e-4}], steps)
        self.model.eval()
        return log


def report(record: dict) -> str:
    a, results, lines = record["args"], record["results"], []
    for world in WORLDS:
        mine = {k.split(" | ")[1:][0] + " | " + k.split(" | ")[2]: r for k, r in results.items() if k.startswith(world + " |")}
        if not mine:
            continue
        lines += [f"## {world.capitalize()}", "", "| Model | Seed | Way | " + " | ".join(COLUMNS.values()) + " | Real executions per task | Wrong predictions noticed |", "|---|---:|---|" + "---:|" * 5]
        for key, r in mine.items():
            core, seed = key.split(" | ")
            for mode, by in r["play"].items():
                runs = [x for c in COLUMNS for x in by[c]["runs"]]
                steps = sum(by[c]["steps"] for c in COLUMNS)
                wrong = f"{sum(by[c]['wrong'] for c in COLUMNS) / steps:.1%}" if steps and core != "free vectors" else ""
                lines.append(f"| {core} | {seed} | {MODES.get(mode, mode)} | " + " | ".join(f"{share(by[c]['solved']):.1%}" for c in COLUMNS) + f" | {share(runs):.2f} | {wrong} |")
        lines += ["", "Right state after n predicted steps, nothing executed (trained on up to 4):", "", "| Model | Seed | 1 | 2 | 3 | 4 | 5 | 6 |", "|---|---:|" + "---:|" * 6]
        for key, r in mine.items():
            if "imagine" in r:
                every = {n: [x for c in ("new", "deep") for x in r["imagine"][c].get(str(n), r["imagine"][c].get(n, []))] for n in range(1, 7)}
                lines.append("| " + key + " | " + " | ".join(f"{share(x):.1%}" if x else "" for x in every.values()) + " |")
        lines += ["", "Paired differences:", ""]
        verdicts = []
        for new, old, claim in (("imagine", "alone", "Imagining one step"), ("plan", "imagine", "Imagining several steps instead of one")):
            better = []
            for seed in range(a["seeds"]):
                if r := mine.get(f"int64 | {seed}"):
                    x, y = ([s for c in COLUMNS for s in r["play"][m][c]["solved"]] for m in (new, old))
                    lines.append(versus(f"Seed {seed}: {MODES[new]}", x, MODES[old], y))
                    better.append(float(re.search(r"interval ([+-][\d.]+)%", lines[-1])[1]) > 0)
                    won, lost = sum(p and not q for p, q in zip(x, y)), sum(q and not p for p, q in zip(x, y))
                    lines[-1] += f"; it solved {won} of the {y.count(False)} tasks that the other way failed and failed {lost} of the {y.count(True)} that it solved"
            verdicts.append(f"**{claim} {'helps' if len(better) >= 3 and all(better) else 'is not shown to help'}.**")
        lines += ["", *verdicts, "The rule, fixed before the run, was an interval above zero in all of at least three seeds.", ""]
    lines += [f"{a['n_eval']} new tasks per column. A task counts only if the exact executor reached the goal. The predictor learns the frozen codec's codes of the next state, "
              f"so this is inspired by JEPA but is not one. The test equations have only {record['solutions']} different solutions, none of them in the predictor's training, "
              f"so the intervals for equations are narrower than they should be; the codec did see other equations with these solutions. Predictor and heads: {record['parameters'] / 1e6:.1f} million weights. {a['steps']} steps x {a['batch']} per model."]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--checks", default="results/semantic_codec_checks.json", help="written by check_semantic_codec.py")
    parser.add_argument("--codecs", default="checkpoints/semantic_codec", help="folder with the weights of bench_semantic_codec.py")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--n_eval", type=int, default=1000, help="tasks per column")
    parser.add_argument("--out", default="results/world_model", help="output path without extension")
    args = parser.parse_args()
    gate = json.loads((ROOT / args.checks).read_text())["gate"] if (ROOT / args.checks).exists() else {"passed": False, "why": "it was not checked yet"}
    if not gate["passed"]:
        raise SystemExit(f"The codec did not pass, so nothing is trained on it: {gate['why']}")
    dest = out_path(args.out)
    folder = ROOT / "checkpoints" / dest.name
    results, logs = finished_arms(dest, vars(args))
    if not results:
        keep_weights(folder / "lists.pt")
    folder.mkdir(parents=True, exist_ok=True)
    setup = Setup(args.model_id, gate["registers"])
    record = {"args": vars(args), "results": results, "train_log": logs, "parameters": 0}
    tests = {w: {c: tasks(WORLDS[w], c, args.n_eval) for c in COLUMNS} for w in WORLDS}
    reserved = {w: reserve(WORLDS[w], [t for rows in by.values() for t in rows]) for w, by in tests.items()}
    record["solutions"] = len(reserved["equations"])

    def finish(key: str, result: dict, begin: float) -> None:
        results[key] = result
        print(f"  {key}: { {m: {c: round(share(x['solved']), 3) for c, x in by.items()} for m, by in result.get('play', {}).items()} }, {time.time() - begin:.0f} s", flush=True)
        save(dest, record)
        torch.cuda.empty_cache()

    for name, world in WORLDS.items():
        if name == "lists" and not (folder / "lists.pt").exists():
            codec, logs["lists codec"] = setup.train_lists(args.steps, 32, 0.02, reserved[name])
            setup.use("lists")
            torch.save({"lora": setup.lora(), "codec": codec.state_dict()}, folder / "lists.pt")
        files = {"int64": folder / "lists.pt" if name == "lists" else ROOT / args.codecs / gate["file"], "free": ROOT / args.codecs / "arm3.pt"}
        if name == "lists":
            codec = setup.load("lists", files["int64"])
            texts = [world.text(t.states[0]) for t in tests[name]["new"]]
            right = share([g == t for g, t in zip(setup.reader("lists", codec)(setup.encoder(codec)(texts).v), texts)])
            record["lists_codec"] = right
            if right < 0.9:
                raise SystemExit(f"The codec for lists keeps only {right:.1%} of new lists; 90% is needed.")
        for core_name in cores(name):
            core = CORES[core_name]
            arm = name if core.snap else f"{name} free"
            if all(f"{name} | {core_name} | {s}" in results for s in range(args.seeds)):
                continue
            codec = setup.load(arm, files["int64" if core.snap else "free"])
            encode, read = setup.encoder(codec), setup.reader(arm, codec)
            for seed in range(args.seeds):
                key, begin = f"{name} | {core_name} | {seed}", time.time()
                if key in results:
                    continue
                torch.manual_seed(seed)
                model = BitWalkWorldModel(setup.lab.embed.weight, allowed(world).to(setup.lab.embed.weight.device), setup.arms[arm].registers, snap=core.snap)
                record["parameters"] = param_count(p for n, p in model.named_parameters() if not n.startswith(("core.encode", "core.decode")))
                logs[key] = train(key, world, encode, model, core, args.steps, args.batch, seed, reserved[name])
                torch.save(model.state_dict(), folder / f"{key.replace(' | ', '_').replace(' ', '_')}.pt")
                model.eval()
                modes = MODES if core_name == "int64" else ("alone", "imagine")
                result = {"play": {m: {c: play(world, encode, model, rows, m, core) for c, rows in tests[name].items()} for m in modes}}
                result["imagine"] = {c: imagine(world, encode, model, rows, read, core) for c, rows in tests[name].items()}
                finish(key, result, begin)
        key, begin = f"{name} | LLM writes the operations | 0", time.time()
        if key not in results:
            logs[key] = setup.train_text(name, args.steps, 32, reserved[name])
            write = lambda rows: [written(world, x) for i in range(0, len(rows), 128) for x in setup.write(PLAN, None, setup.ask(world, rows[i : i + 128]))]  # noqa: B023, E731
            finish(key, {"play": {"as text": {c: follow(world, rows, write(rows)) for c, rows in tests[name].items()}}}, begin)
    text = report(record)
    save(dest, record, "# Imagining steps in int64 codes\n\n" + text)
    print("\n" + text)


if __name__ == "__main__":
    main()
