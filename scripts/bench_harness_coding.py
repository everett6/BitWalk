"""A coding agent with its full key-value cache against the same agent with a sparse key-value graph and an int64 token.

64 made-up repositories, each with 5 modules, 55 tests and two bugs in different modules. One bug contradicts a docstring; the
other is a wrong rate, and the right one stands only in the task text. Agents run bash and pytest in a sandbox. Both are
trained with LoRA on the same worked examples (other repositories from the same generator), one turn at a time.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import finished_arms, fit, keep_weights, load_lm, out_path, replace, save  # noqa: E402

from bitwalk.harness import SYSTEM, BitWalkAgentHarness, sandbox  # noqa: E402
from bitwalk.verifiers import run_sandboxed, same_value  # noqa: E402

MB = 2**20
NOUNS = "amber basil cedar delta ember fjord grove hazel ivory jasper kelp lemon maple nickel onyx pearl quartz raven sage topaz umber violet willow zinc".split()
VERBS = "load sort pack ship scan mark hold move sync wrap pick trim".split()
EACH = 11  # functions per module
TESTS = 5 * EACH
STATES = "ready waiting moved checked stored late".split()
# docstring, right code, wrong code; K and J become numbers, xs is a list and x a number
KINDS = [
    ("x times K, plus J.", "x * K + J", "x * K - J"),
    ("x, but never more than K.", "min(x, K)", "max(x, K)"),
    ("How many items are above K.", "sum(v > K for v in xs)", "sum(v < K for v in xs)"),
    ("Sum of the items that K divides.", "sum(v for v in xs if v % K == 0)", "sum(v for v in xs if v % K != 0)"),
    ("The last K items.", "xs[-K:]", "xs[:K]"),
    ("Every item plus K.", "[v + K for v in xs]", "[v - K for v in xs]"),
    ("The items from the largest to the smallest, without the first K.", "sorted(xs, reverse=True)[K:]", "sorted(xs)[K:]"),
]
CONFTEST = '''import random

import pytest


@pytest.fixture(autouse=True)
def log(request):
    rng = random.Random(request.node.name)
    for i in range(LINES):
        print(f"[{i:03d}] {rng.choice(VERBS)} {rng.choice(NOUNS)}-{rng.randrange(1000)}: {rng.choice(STATES)} after {rng.randrange(900)} ms")
'''


def make_task(rng: random.Random, lines: int = 60) -> dict:
    """files, the task text, and the two repairs as (file, line number, right line) in the order pytest reports them."""
    nouns = rng.sample(NOUNS, 10)
    modules, rated = sorted(nouns[:5]), nouns[5:]
    rates = {n: rng.randrange(3, 60) for n in rated}
    files, fixes = {"tests/conftest.py": CONFTEST.replace("LINES", str(lines), 1).replace("VERBS", repr(VERBS)).replace("NOUNS", repr(NOUNS)).replace("STATES", repr(STATES))}, []
    wrong_doc, wrong_rate = rng.sample(range(5), 2)
    for m, module in enumerate(modules):
        code, tests = [], [f"from shop.{module} import *", ""]
        slot = rng.randrange(EACH)
        broken = {wrong_doc: rng.choice([s for s in range(EACH) if s != slot]), wrong_rate: slot}.get(m)
        for i, verb in enumerate(rng.sample(VERBS, EACH)):
            while True:
                x, xs = rng.randrange(20, 90), [rng.randrange(1, 60) for _ in range(6)]
                if i == slot:
                    name, doc = f"{rated[m]}_fee", f"The price x times the {rated[m]} rate."
                    right, wrong = f"x * {rates[rated[m]]}", f"x * {rates[rated[m]] + rng.choice([-2, -1, 1, 2])}"
                else:
                    k, j = rng.randrange(2, 6), rng.randrange(2, 30)
                    name = f"{verb}_{rng.choice(NOUNS)}"
                    doc, right, wrong = (t.replace("K", str(k)).replace("J", str(j)) for t in rng.choice(KINDS))
                want = eval(right, {"x": x, "xs": xs})
                if want != eval(wrong, {"x": x, "xs": xs}):
                    break
            arg = "xs" if "xs" in right else "x"
            if i == broken:
                fixes.append((f"shop/{module}.py", len(code) + 3, f"    return {right}"))
            code += [f"def {name}({arg}):", f'    """{doc}"""', f"    return {wrong if i == broken else right}", "", ""]
            tests += ["", f"def test_{name}():", f"    assert {name}({xs if arg == 'xs' else x}) == {want}", ""]
        files[f"shop/{module}.py"] = "\n".join(code[:-1])
        files[f"tests/test_{module}.py"] = "\n".join(tests)
    files["pytest.ini"] = "[pytest]\npythonpath = .\naddopts = -v --tb=short\n"
    task = "Two functions in the package `shop` are wrong. Repair them; the tests are right. The rates are: " + ", ".join(f"{n} {r}" for n, r in rates.items()) + "."
    return {"files": files, "task": task, "fixes": fixes}


def write_files(repo: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)


JUDGE = """
import importlib, json, os, sys
job, report = json.load(sys.stdin), os.fdopen(os.dup(1), "w")
os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
os.mkdir("shop")
for name, text in job["files"].items():
    open(name, "w").write(text)
sys.path.insert(0, os.getcwd())
out = []
for module, function, given in job["calls"]:
    try:
        out.append(getattr(importlib.import_module(module), function)(given))
    except Exception:
        out.append(None)
report.write(json.dumps(out))
report.flush()
"""


def resolved(repo: Path, files: dict[str, str]) -> bool:
    """Judges the agent's ``shop`` by the calls of the original tests.

    The right answers stay out here: code that ran beside pytest could write "55 passed" itself.
    """
    calls = [
        (f"shop.{Path(n).stem.removeprefix('test_')}", name, *map(ast.literal_eval, (given, want)))
        for n, t in files.items()
        for name, given, want in re.findall(r"^    assert (\w+)\((.*)\) == (.*)$", t, re.M)
    ]
    assert len(calls) == TESTS
    # Only plain files with known names: the agent could have left links that point out of its folder.
    kept = [n for n in files if n.startswith("shop/") and not (repo / "shop").is_symlink() and (repo / n).is_file() and not (repo / n).is_symlink()]
    job = {"files": {n: (repo / n).read_text(errors="replace") for n in kept}, "calls": [c[:3] for c in calls]}
    status, out = run_sandboxed(JUDGE, json.dumps(job))
    try:
        return status == 0 and same_value(json.loads(out), [c[3] for c in calls])
    except (ValueError, RecursionError):
        return False


def worked(seed: str) -> tuple[list[dict], list[str]]:
    """Messages and commands of an expert who repairs both bugs, with the real tool output."""
    task = make_task(random.Random(seed))
    commands = ["pytest"]
    for file, line, right in task["fixes"]:
        text = right.replace("\\", "\\\\").replace("/", "\\/").replace("&", "\\&")
        commands += [f"cat -n {file}", f"sed -i '{line}s/.*/{text}/' {file}"]
    commands += ["pytest"]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["task"]}]
    with tempfile.TemporaryDirectory() as repo:
        write_files(Path(repo), task["files"])
        for command in commands:
            messages += [{"role": "assistant", "content": f"```bash\n{command}\n```"}, {"role": "user", "content": sandbox(command, Path(repo))}]
    assert f" {TESTS} passed" in messages[-1]["content"], messages[-1]["content"][-300:]
    return [*messages, {"role": "assistant", "content": "```bash\nsubmit\n```"}], [*commands, "submit"]


def report(record: dict) -> str:
    a, lines = record["args"], [
        "| Agent | Resolved | Mean tests passed in the last run | Peak VRAM (MB) | Peak VRAM above the model (MB) | Memory of old turns (MB) | Longest prompt (tokens) | Time per task (s) | Turns |",
        "|---|" + "---:|" * 8,
    ]  # fmt: skip
    for name, r in record["results"].items():
        n = len(r["resolved"])
        lines.append(f"| {name} | {sum(r['resolved']) / n:.1%} | {r['tests']:.1f} of {TESTS} | {r['vram']:,.0f} | {r['vram'] - record['model_mb']:,.0f} | {r['memory']:.2f} | {r['tokens']:,.0f} | {r['seconds']:.1f} | {r['turns']:.1f} |")  # fmt: skip
    minutes = sum(x[-1]["seconds"] for x in record["train_log"].values()) / 60
    lines += [
        "",
        f"{a['n_eval']} unseen repositories from the generator in this script: 5 modules, {TESTS} tests, 2 bugs, at most {a['turns']} turns. "
        f"Resolved means that all {TESTS} calls of the original tests give the right value in a clean copy after the agent stopped. The trained agents saw "
        f"{a['examples']} worked examples ({a['steps']} steps x {a['accumulate']} turns each); {a['model_id']}; seed {a['seed']}; {minutes:.0f} minutes. "
        "The memory column is the mean size of what is kept of turns older than the newest 512 to 1,023 tokens, at the longest prompt "
        "of a task; the full cache keeps those tokens too. The repositories are much simpler than real ones.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--n_eval", type=int, default=64)
    parser.add_argument("--examples", type=int, default=600)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/harness_coding", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)

    cache = ROOT / "data" / f"harness_{args.seed}_{args.examples}.json"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        with ThreadPoolExecutor(2) as pool:
            text = json.dumps(list(pool.map(worked, [f"train {args.seed} {i}" for i in range(args.examples)])))
        replace(cache, lambda p: p.write_text(text))
    examples = json.loads(cache.read_text())

    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, ["full", "harness"], args.allow_download)
    agents = {"full": BitWalkAgentHarness(model, tok, compress=False), "harness": BitWalkAgentHarness(model, tok)}
    model_mb = torch.cuda.memory_allocated() / MB
    # name: LoRA and agent, uses the LoRA, random nodes
    arms = {
        "Full KV cache, not trained": ("full", False, False),
        "Full KV cache": ("full", True, False),
        "BitWalkAgentHarness (KV graph + int64 token)": ("harness", True, False),
        "Control: same harness, random nodes": ("harness", True, True),
    }
    results, logs = finished_arms(dest, vars(args))
    if not results:  # not an interrupted run that goes on
        keep_weights(ROOT / "checkpoints" / dest.name / "harness.pt")
    record = {"args": vars(args), "results": results, "train_log": logs, "model_mb": model_mb}

    def train(name: str) -> list[dict]:
        torch.manual_seed(args.seed)
        rng, agent = random.Random(args.seed), agents[name]
        model.set_adapter(name)

        def loss(i: int) -> Tensor:
            messages, commands = rng.choice(examples)
            turn = rng.randrange(len(commands))
            ids = agent.prompt(messages[: 2 + 2 * turn])
            reply = tok(messages[2 + 2 * turn]["content"], add_special_tokens=False).input_ids + [tok.eos_token_id]
            reply = torch.tensor([reply], device="cuda")
            # As in bench_kv_graph.py: the gate learns while every token stays, weighted; the LLM also learns with 8 real nodes.
            logits = agent(ids, agent.pack(commands[:turn]), reply, soft=(i // args.accumulate) % 2 == 0, head=agent.head(messages))[0]
            return F.cross_entropy(logits[0, :-1].float(), reply[0])

        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4}]
        if agent.compress:
            groups.append({"params": list(agent.parameters()), "lr": 1e-3})
        return fit(name, loss, groups, args.steps, args.accumulate)

    def kept_mb(agent: BitWalkAgentHarness, longest: int, head: int) -> float:
        old = max(0, longest - agent.chunk) // agent.chunk
        tokens = old * agent.graph.k + 1 + head if agent.compress else old * agent.chunk
        return tokens * torch.Size(agent.graph.shape).numel() * 2 / MB  # 2 bytes per number

    def evaluate(agent: BitWalkAgentHarness) -> dict:
        r = {"resolved": [], "tests": 0.0, "vram": 0.0, "memory": 0.0, "tokens": 0.0, "seconds": 0.0, "turns": 0.0, "first": []}
        for i in range(args.n_eval):
            task = make_task(random.Random(f"test2 {args.seed} {i}"))
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with tempfile.TemporaryDirectory() as folder:
                repo = Path(folder)
                write_files(repo, task["files"])
                begin = time.time()
                run = agent.run(task["task"], repo, args.turns)
                r["seconds"] += (time.time() - begin) / args.n_eval
                r["vram"] = max(r["vram"], torch.cuda.max_memory_allocated() / MB)
                r["resolved"].append(resolved(repo, task["files"]))
                last = [m["content"] for m in run["messages"] if " passed" in m["content"] and m["role"] == "user"]
                count = last[-1].rsplit(" passed", 1)[0].split()[-1] if last else "0"
                r["tests"] += int(count) / args.n_eval if count.isdigit() else 0
            r["tokens"] += run["tokens"] / args.n_eval
            r["memory"] += kept_mb(agent, run["tokens"], agent.head(run["messages"])) / args.n_eval
            r["turns"] += len(run["commands"]) / args.n_eval
            if i < 3:
                r["first"].append(run["commands"])
        return r

    folder = ROOT / "checkpoints" / dest.name
    for name, (adapter, trained, at_random) in arms.items():
        if name in results:
            continue
        agent = agents[adapter]
        agent.at_random = False
        if trained and not at_random:
            logs[name] = train(adapter)
            folder.mkdir(parents=True, exist_ok=True)
            state = {n: p.detach().cpu() for n, p in model.named_parameters() if f".{adapter}." in n}
            torch.save({"model_id": args.model_id, "lora": state, "memory": agent.state_dict()}, folder / f"{adapter}.pt")
        elif trained:  # the control may run after a restart
            state = torch.load(folder / f"{adapter}.pt")
            model.load_state_dict(state["lora"], strict=False)
            agent.load_state_dict(state["memory"])
            model.set_adapter(adapter)
        agent.at_random = at_random
        torch.cuda.empty_cache()
        if trained:
            results[name] = evaluate(agent)
        else:
            with model.disable_adapter():
                results[name] = evaluate(agent)
        print(f"  {name}: {results[name]}", flush=True)
        save(dest, record)
    save(dest, record, "# Coding agent: full cache against the BitWalk harness\n\n" + report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    begin = time.time()
    main()
    print(f"Total {time.time() - begin:.0f}s")
