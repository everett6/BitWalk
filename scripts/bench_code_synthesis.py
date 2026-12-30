"""Code synthesis: does a control-flow plan, sent as one soft token, help a small LLM write correct code?

Every arm sees the same spec, signature and three examples. The plan is predicted from the spec by a small
proposer; no arm except the oracle gets the true plan. The search cannot use a checker, because a plan has
no expressions and so cannot be executed. That also makes the no-LLM control 0% by construction.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import answer_loss, collate, decode, encode, fit, keep_weights, load_lm, out_path, param_count, save, timed  # noqa: E402

from bitwalk import (  # noqa: E402
    CODEBOOKS,
    BitWalkSoftTokenBridge,
    LatentBitWalkGRUProposer,
    RoPEBitWalkCodec,
    forced_latent_alignment_step,
)
from bitwalk.programs import STEPS, Problem, make_problem, pad_moves, run_tests, trim_moves, valid_plan  # noqa: E402

NAMES = CODEBOOKS["PROGRAM"]
TAIL = "\nCode:\n"


def prompt_text(p: Problem) -> str:
    examples = "\n".join(f"f({a}) == {b}" for a, b in p.examples)
    return f"{p.spec}\nSignature: def f(a):\nExamples:\n{examples}"


def plan_text(moves: list[int]) -> str:
    return " ".join(NAMES[m] for m in moves)


def outline(p: Problem) -> str:
    """Chain-of-thought target: the steps in execution order, then the code."""
    return "\nOutline:\n" + "\n".join(p.outline) + TAIL + p.code


class Architect(nn.Module):
    """Reads the spec with a small bidirectional GRU and proposes 16-move plans."""

    def __init__(self, embedding: Tensor, hidden: int = 384):
        super().__init__()
        # Raw embeddings are so small that the GRU ignores the spec, so rescale to about unit entries.
        scaled = nn.functional.normalize(embedding.detach().float(), dim=-1) * embedding.shape[1] ** 0.5
        self.register_buffer("embedding", scaled, persistent=False)
        self.reader = nn.GRU(embedding.shape[1], hidden, num_layers=2, bidirectional=True, batch_first=True)
        self.policy = LatentBitWalkGRUProposer(STEPS, 512, 4 * hidden)

    def context(self, specs: list[list[int]]) -> Tensor:
        lengths = torch.tensor([len(s) for s in specs])
        ids = nn.utils.rnn.pad_sequence([torch.tensor(s) for s in specs], batch_first=True)
        x = nn.functional.embedding(ids.to(self.embedding.device), self.embedding)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        return self.reader(packed)[1].transpose(0, 1).flatten(1)

    @torch.no_grad()
    def search(self, specs: list[list[int]], budget: int) -> Tensor:
        """Samples ``budget`` plans per spec and returns the most likely grammatical one (B, 16)."""
        context = self.context(specs).repeat_interleave(budget, 0)
        symbols, logp, _ = self.policy(len(context), context)
        logp = logp.masked_fill(~valid_plan(symbols), -1e9).view(-1, budget)
        return symbols.view(-1, budget, STEPS)[torch.arange(len(specs)), logp.argmax(1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--n_train", type=int, default=32_000)
    parser.add_argument("--n_eval", type=int, default=512)
    parser.add_argument("--steps", type=int, default=2000, help="training steps for every adapter")
    parser.add_argument("--architect_steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--accumulate", type=int, default=2, help="micro-batches per step, to save memory")
    parser.add_argument("--budget", type=int, default=2048, help="sampled plans per problem")
    parser.add_argument("--n_single", type=int, default=32, help="problems timed one at a time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", nargs="*", default=["direct", "cot", "text", "latent"], help="adapters to train")
    parser.add_argument("--allow_download", action="store_true")
    parser.add_argument("--out", default="results/code_synthesis_ablation")
    args = parser.parse_args()

    out = out_path(args.out)
    saved = ROOT / "checkpoints" / out.name
    keep_weights(saved / "bitwalk.pt")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    test: dict[str, Problem] = {}
    while len(test) < args.n_eval:
        problem = make_problem(rng)
        test.setdefault(problem.code, problem)
    train = [p for p in (make_problem(rng) for _ in range(args.n_train)) if p.code not in test]
    problems = list(test.values())

    tok, model = load_lm(args.model_id, ["direct", "cot", "text", "latent"], args.allow_download)
    eos = tok.eos_token_id
    codec = RoPEBitWalkCodec(256, STEPS).to("cuda")
    bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")
    architect = Architect(model.get_input_embeddings().weight).to("cuda")
    tail_len = len(encode(tok, [TAIL])[0])

    def prompt_ids(arm: str, batch: list[Problem], plans: list[list[int]] | None) -> list[list[int]]:
        heads = encode(tok, [prompt_text(p) for p in batch])
        if arm == "cot":
            return heads
        if arm == "text":
            tails = encode(tok, ["\nPlan: " + plan_text(m) + TAIL for m in plans])
        else:
            tails = [encode(tok, [TAIL])[0]] * len(batch)
        return [h + t for h, t in zip(heads, tails)]

    print("Training the plan proposer", flush=True)
    specs = encode(tok, [p.spec for p in train])
    symbols = torch.tensor([pad_moves(p.moves) for p in train], device="cuda")

    def architect_loss(_: int) -> Tensor:
        rows = torch.randint(len(train), (256,))
        context = architect.context([specs[i] for i in rows])
        return -architect.policy(256, context, symbols[rows.cuda()])[1].mean()

    groups = [{"params": [*architect.reader.parameters(), *architect.policy.parameters()], "lr": 1e-3}]
    logs = {"architect": fit("architect", architect_loss, groups, args.architect_steps)}

    micro = args.batch_size // args.accumulate
    count = args.steps * args.batch_size // len(train) + 1
    for arm in args.only:
        model.set_adapter(arm)
        order = torch.cat([torch.randperm(len(train)) for _ in range(count)]).tolist()

        def lm_loss(i: int, arm: str = arm, order: list[int] = order) -> Tensor:
            rows = order[i * micro : (i + 1) * micro]
            batch = [train[r] for r in rows]
            prompts = prompt_ids(arm, batch, [p.moves for p in batch])
            targets = encode(tok, [outline(p) if arm == "cot" else p.code for p in batch])
            ids, labels, mask = collate(prompts, [t + [eos] for t in targets], eos)
            if arm != "latent":
                return answer_loss(model, ids, labels, mask)
            pos = max(map(len, prompts)) - tail_len
            paths = codec.pack_int64(symbols[rows])
            return forced_latent_alignment_step(model, bridge, codec, paths, ids, labels, mask, pos)["loss"]

        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4}]
        if arm == "latent":
            groups.append({"params": list(bridge.parameters()), "lr": 1e-3})
        torch.cuda.reset_peak_memory_stats()
        logs[arm] = fit(arm, lm_loss, groups, args.steps, args.accumulate)
        logs[arm + "_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.empty_cache()
    model.eval()
    model.save_pretrained(saved)
    torch.save({"bridge": bridge.state_dict(), "architect": architect.state_dict()}, saved / "bitwalk.pt")

    def find(batch: list[Problem]) -> Tensor:
        return architect.search(encode(tok, [p.spec for p in batch]), args.budget)

    def answer(arm: str, batch: list[Problem], plans: Tensor | None = None):
        moves = None if plans is None else [trim_moves(m) for m in plans.tolist()]
        prompts = prompt_ids(arm, batch, moves)
        soft = None
        if arm == "latent":
            with torch.no_grad():
                soft = bridge(codec.encode(codec.pack_int64(plans)))
        texts, counts = decode(tok, model, prompts, 256, soft, tail_len)
        codes = [re.split(r"\nCode:\n", t)[-1] for t in texts] if arm == "cot" else texts
        return [(c, n, len(q) + (soft is not None)) for c, n, q in zip(codes, counts, prompts)]

    def truth(batch: list[Problem]) -> Tensor:
        return torch.tensor([pad_moves(p.moves) for p in batch], device="cuda")

    arms = {
        "1. Base, direct answer": ("direct", lambda b: answer("direct", b)),
        "2. Base + text chain-of-thought": ("cot", lambda b: answer("cot", b)),
        "3. Control: plan search, no LLM": ("direct", lambda b: [(plan_text(m), 0, 0) for m in find(b).tolist()]),
        "4. Control: plan search + plan as text": ("text", lambda b: answer("text", b, find(b))),
        "5. BitWalk: plan search + 1 soft token": ("latent", lambda b: answer("latent", b, find(b))),
        "6. BitWalk with the true plan (oracle)": ("latent", lambda b: answer("latent", b, truth(b))),
    }
    results = {}
    for name, (adapter, run) in arms.items():
        if adapter not in args.only:
            continue
        model.set_adapter(adapter)
        timed(run, problems[:1])
        single = [timed(run, [p])[1] for p in problems[: args.n_single]]
        torch.cuda.reset_peak_memory_stats()
        rows, total = [], 0.0
        for i in range(0, len(problems), 32):
            part, ms = timed(run, problems[i : i + 32])
            rows += part
            total += ms
        passed = run_tests([r[0] for r in rows], problems)
        results[name] = {
            "pass": sum(passed) / len(passed),
            "prompt_tokens": sum(r[2] for r in rows) / len(rows),
            "output_tokens": sum(r[1] for r in rows) / len(rows),
            "ms_batch1": sum(single) / len(single),
            "ms_batch32": total / len(rows),
            "vram_mb": torch.cuda.max_memory_allocated() / 2**20,
            "passed": [int(x) for x in passed],
            "sample": rows[0][0],
        }
        print(f"  {name}: {results[name]['pass']:.1%}", flush=True)
        save(out, {"args": vars(args), "results": results, "train_log": logs})
    found = torch.cat([find(problems[i : i + 32]) for i in range(0, len(problems), 32)])
    plan_accuracy = (found == truth(problems)).all(-1).float().mean().item()

    lines = [
        "| Arm | Unit-test Pass@1 | Prompt tokens | Output tokens | ms/problem, batch 1 | ms/problem, batch 32 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {n} | {r['pass']:.1%} | {r['prompt_tokens']:.0f} | {r['output_tokens']:.0f} | {r['ms_batch1']:.0f} "
        f"| {r['ms_batch32']:.1f} |"
        for n, r in results.items()
    ]
    size = param_count(architect.reader.parameters()) + param_count(architect.policy.parameters())
    lines += [
        "",
        f"The search finds the exact reference plan for {plan_accuracy:.1%} of problems. "
        f"The plan proposer has {size / 1e6:.1f}M extra parameters, which arms 1 and 2 do not get.",
        f"{len(problems)} unseen problems, {len(train)} training problems, {args.steps} steps x batch "
        f"{args.batch_size} per adapter, seed {args.seed}.",
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "results": results, "plan_accuracy": plan_accuracy, "train_log": logs}
    save(out, record, "# Code synthesis from a spec\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    begin = time.time()
    main()
    print(f"Total {time.time() - begin:.0f}s")
