"""Obstacle-grid planning: BitWalk search + one soft token against direct answers and text chain-of-thought.

No arm except the oracle is given a route. Arms 1-4 are the requested comparison. Arm 3 also gets a rule
checker and many attempts, which arms 1-2 do not, so controls A-D separate the effect of search from the
effect of the soft token.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import out_path, save  # noqa: E402

from bitwalk import BitWalkSoftTokenBridge, RoPEBitWalkCodec, forced_latent_alignment_step  # noqa: E402
from bitwalk.bridge import splice_soft_token  # noqa: E402
from bitwalk.grid import (  # noqa: E402
    HORIZON,
    MOVES,
    SIZE,
    Puzzles,
    bfs_plan,
    check_path,
    generate,
    search,
    shortest_plans,
    train_policy,
    verify,
)

LETTERS, WORDS = "UDLR", ("UP", "DOWN", "LEFT", "RIGHT")
RULES = (
    "Find a route on an 8x8 grid. (0,0) is the top left, x grows right, y grows down. U D L R move one cell. "
    "Avoid obstacles, visit the checkpoint, then end on the goal, in 16 moves.\n"
)


def xy(cell: int) -> str:
    return f"({cell % SIZE},{cell // SIZE})"


class Prompts:
    """Text for each arm: the shared puzzle description plus an arm-specific tail and target."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.eos = tokenizer.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def describe(self, p: Puzzles) -> list[str]:
        rows = zip(p.start.tolist(), p.checkpoint.tolist(), p.goal.tolist(), p.blocked.tolist())
        return [
            f"{RULES}Start {xy(s)} Checkpoint {xy(c)} Goal {xy(g)}\n"
            f"Obstacles {' '.join(xy(i) for i, b in enumerate(blocked[:-1]) if b)}\n"
            for s, c, g, blocked in rows
        ]

    def tail(self, arm: str, plan: list[int] | None) -> str:
        if arm == "cot":
            return "Reasoning:"
        if arm == "text":
            return "Plan: " + " ".join(WORDS[m] for m in plan) + "\nMoves:"
        return "Moves:"

    def target(self, arm: str, start: int, check: int, plan: list[int]) -> str:
        answer = "".join(" " + LETTERS[m] for m in plan)
        if arm != "cot":
            return answer
        x, y, steps = start % SIZE, start // SIZE, []
        for m in plan:
            x, y = x + MOVES[m][0], y + MOVES[m][1]
            steps.append(f" {LETTERS[m]} ({x},{y})" + (" checkpoint" if (x, y) == (check % SIZE, check // SIZE) else ""))
        return "".join(steps) + "\nMoves:" + answer

    def prompt_ids(self, arm: str, p: Puzzles, plans: Tensor | None) -> list[list[int]]:
        plans = [None] * len(p) if plans is None else plans.tolist()
        return [self.encode(d) + self.encode(self.tail(arm, plan)) for d, plan in zip(self.describe(p), plans)]

    def train_batch(self, arm: str, p: Puzzles, plans: Tensor, device: str) -> tuple[Tensor, Tensor, Tensor, int]:
        """Right-padded ids, labels, mask, and the position of the soft token (just before the tail)."""
        prompts = self.prompt_ids(arm, p, plans)
        rows = zip(p.start.tolist(), p.checkpoint.tolist(), plans.tolist())
        targets = [self.encode(self.target(arm, *row)) + [self.eos] for row in rows]
        width = max(len(a) + len(b) for a, b in zip(prompts, targets))
        pad = [width - len(a) - len(b) for a, b in zip(prompts, targets)]
        ids = [a + b + [self.eos] * n for a, b, n in zip(prompts, targets, pad)]
        labels = [[-100] * len(a) + b + [-100] * n for a, b, n in zip(prompts, targets, pad)]
        mask = [[1] * (width - n) + [0] * n for n in pad]
        return *(torch.tensor(t, device=device) for t in (ids, labels, mask)), len(self.encode(self.describe(p[:1])[0]))

    @staticmethod
    def parse(text: str) -> list[int]:
        """Moves after the last 'Moves:' marker (or in the whole text if there is none)."""
        return [LETTERS.index(c) for c in re.findall(r"\b[UDLR]\b", text.rsplit("Moves:", 1)[-1])]


def train_adapter(arm: str, model, prompts: Prompts, p: Puzzles, plans: Tensor, args, bridge, codec) -> list[dict]:
    """Trains the active LoRA; the 'latent' arm also trains the bridge. Same steps and batch for every arm."""
    lora = [q for q in model.parameters() if q.requires_grad]
    groups = [{"params": lora, "lr": args.lr}]
    if arm == "latent":
        groups.append({"params": list(bridge.parameters()), "lr": args.bridge_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [g["lr"] for g in groups], total_steps=args.steps, pct_start=0.050001  # exactly one warm-up step would divide by zero
    )
    log, begin = [], time.time()
    order = torch.cat([torch.randperm(len(p)) for _ in range(args.steps * args.batch_size // len(p) + 1)])
    for step in range(1, args.steps + 1):
        rows = order[(step - 1) * args.batch_size : step * args.batch_size].to(plans.device)
        ids, labels, mask, soft_pos = prompts.train_batch(arm, p[rows], plans[rows], "cuda")
        if arm == "latent":
            paths = codec.pack_int64(plans[rows])
            stats = forced_latent_alignment_step(
                model, bridge, codec, paths, ids, labels, mask, soft_pos, args.lambda_kl, optimizer=optimizer
            )
        else:
            span = labels.shape[1] - int((labels != -100).any(0).int().argmax()) + 1
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=span).logits[:, :-1]
            labels = labels[:, -span:]
            keep = labels[:, 1:] != -100
            loss = F.cross_entropy(logits[keep].float(), labels[:, 1:][keep])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora, 1.0)
            optimizer.step()
            stats = {"ce": loss.detach()}
        schedule.step()
        if step % max(1, args.steps // 10) == 0:
            log.append({"step": step, "ce": round(float(stats["ce"]), 4), "seconds": round(time.time() - begin)})
            print(f"  {arm}: {log[-1]}", flush=True)
    return log


@torch.no_grad()
def generate_text(model, prompts: Prompts, arm: str, p: Puzzles, plans=None, soft=None, max_new=18, samples=1):
    """Decodes answers; returns texts and generated token counts (the end token counts)."""
    ids = prompts.prompt_ids(arm, p, plans)
    width = max(map(len, ids))
    mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in ids], device="cuda")
    ids = torch.tensor([[prompts.eos] * (width - len(r)) + r for r in ids], device="cuda")
    embeds = model.get_input_embeddings()(ids)
    if soft is not None:
        embeds = splice_soft_token(embeds, soft, width - len(prompts.encode(prompts.tail(arm, None))))
        mask = F.pad(mask, (1, 0), value=1)
    sampling = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0} if samples > 1 else {"do_sample": False}
    out = model.generate(
        inputs_embeds=embeds,
        attention_mask=mask,
        max_new_tokens=max_new,
        num_return_sequences=samples,
        pad_token_id=prompts.eos,
        eos_token_id=prompts.eos,
        repetition_penalty=1.0,
        **sampling,
    )
    ended = (out == prompts.eos).int()
    counts = (ended.cumsum(-1) - ended == 0).sum(-1)  # everything up to and including the first end token
    return prompts.tok.batch_decode(out, skip_special_tokens=True), counts.tolist()


def measure(run: Callable, p: Puzzles, n_single: int) -> dict:
    """Runs one arm at batch 32 on every puzzle and at batch 1 on the first ``n_single``."""

    def timed(rows: slice) -> tuple[list, float]:
        torch.cuda.synchronize()
        begin = time.perf_counter()
        out = run(p[rows])
        torch.cuda.synchronize()
        return out, (time.perf_counter() - begin) * 1000

    timed(slice(0, 1))  # warm-up
    single = [timed(slice(i, i + 1))[1] for i in range(n_single)]
    timed(slice(0, 32))
    torch.cuda.reset_peak_memory_stats()
    answers, total = [], 0.0
    for i in range(0, len(p), 32):
        out, ms = timed(slice(i, i + 32))
        answers += out
        total += ms
    passed = [check_path(p, i, moves) for i, (moves, _) in enumerate(answers)]
    return {
        "pass": sum(passed) / len(passed),
        "tokens": sum(n for _, n in answers) / len(answers),
        "ms_batch1": sum(single) / len(single),
        "ms_batch32": total / len(p),
        "vram_mb": torch.cuda.max_memory_allocated() / 2**20,
        "sample": "".join(LETTERS[m] for m in answers[0][0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--n_train", type=int, default=64_000)
    parser.add_argument("--n_eval", type=int, default=512)
    parser.add_argument("--steps", type=int, default=3000, help="training steps for every adapter")
    parser.add_argument("--policy_steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--budget", type=int, default=2048, help="candidate walks per puzzle")
    parser.add_argument("--best_of", type=int, default=64, help="samples per puzzle for control C")
    parser.add_argument("--n_single", type=int, default=32, help="puzzles timed at batch size 1")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--bridge_lr", type=float, default=1e-3)
    parser.add_argument("--lambda_kl", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/reasoning_vs_baseline", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    rng = torch.Generator("cuda").manual_seed(args.seed)
    test = generate(args.n_eval, "cuda", rng)
    train = generate(args.n_train, "cuda", rng)
    seen = set(test.keys())
    train = train[torch.tensor([k not in seen for k in train.keys()], device="cuda")]
    # Baselines learn one consistent route per puzzle; plan readers must cope with any valid route.
    fixed, varied = shortest_plans(train), shortest_plans(train, randomise=True)

    local = {"local_files_only": not args.allow_download}
    prompts = Prompts(AutoTokenizer.from_pretrained(args.model_id, **local))
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, **local).to("cuda")
    config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, config, adapter_name="direct")
    for name in ("cot", "latent", "text"):
        model.add_adapter(name, config)
    codec = RoPEBitWalkCodec(d=256, steps=HORIZON).to("cuda")
    bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")

    begin = time.time()
    policy, nll = train_policy(train, args.policy_steps)
    print(f"  architect: nll {nll:.2f} in {time.time() - begin:.0f}s", flush=True)
    logs = {"architect": {"nll": nll, "seconds": round(time.time() - begin)}}
    torch.cuda.reset_peak_memory_stats()
    for arm in ("direct", "cot", "latent", "text"):
        model.set_adapter(arm)
        plans = fixed if arm in ("direct", "cot") else varied
        logs[arm] = train_adapter(arm, model, prompts, train, plans, args, bridge, codec)
        torch.cuda.empty_cache()
    train_vram = torch.cuda.max_memory_allocated() / 2**20
    model.eval()
    saved = ROOT / "checkpoints" / dest.name
    model.save_pretrained(saved)
    torch.save({"bridge": bridge.state_dict(), "policy": policy.state_dict()}, saved / "bitwalk.pt")

    def answers(texts: list[str], counts: list[int]) -> list[tuple[list[int], int]]:
        return [(prompts.parse(t), n) for t, n in zip(texts, counts)]

    def find(p: Puzzles) -> Tensor:
        return search(p, policy, codec, args.budget, grader_weight=0.5)[0]

    def direct(p: Puzzles):
        return answers(*generate_text(model, prompts, "direct", p))

    def cot(p: Puzzles):
        return answers(*generate_text(model, prompts, "cot", p, max_new=256))

    def build(p: Puzzles, paths: Tensor):
        with torch.no_grad():
            soft = bridge(codec.encode(paths))
        return answers(*generate_text(model, prompts, "latent", p, soft=soft))

    def text_plan(p: Puzzles):
        return answers(*generate_text(model, prompts, "text", p, codec.unpack_int64(find(p))))

    def best_of(p: Puzzles):
        out = []
        for i in range(0, len(p), 8):  # small chunks keep memory low
            part = p[slice(i, i + 8)]
            tries = answers(*generate_text(model, prompts, "direct", part, samples=args.best_of))
            for row in range(len(part)):
                group = tries[row * args.best_of : (row + 1) * args.best_of]
                chosen = next((m for m, _ in group if check_path(part, row, m)), group[0][0])
                out.append((chosen, sum(n for _, n in group)))
        return out

    # The oracle route is prepared outside the timer, by puzzle identity.
    oracle = dict(zip(test.keys(), codec.pack_int64(shortest_plans(test)).tolist()))
    arms = {
        "1. Base, direct answer": ("direct", direct),
        "2. Base + text CoT": ("cot", cot),
        "3. BitWalk: search + soft token": ("latent", lambda p: build(p, find(p))),
        "4. BitWalk oracle plan": (
            "latent",
            lambda p: build(p, torch.tensor([oracle[k] for k in p.keys()], device="cuda")),
        ),
        "A. Same search, no LLM": ("latent", lambda p: [(m, 0) for m in codec.unpack_int64(find(p)).tolist()]),
        "B. Same search, plan as text": ("text", text_plan),
        f"C. Arm 1 + checker, best of {args.best_of}": ("direct", best_of),
        "D. Plain BFS on CPU, no learning": ("direct", lambda p: [(bfs_plan(p, i), 0) for i in range(len(p))]),
    }
    results = {}
    for name, (adapter, run) in arms.items():
        model.set_adapter(adapter)
        results[name] = measure(run, test, args.n_single)
        print(f"  {name}: {results[name]}", flush=True)
        save(dest, {"args": vars(args), "results": results, "train_log": logs})

    begin, checked = time.perf_counter(), find(test)
    torch.cuda.synchronize()
    search_batch = (time.perf_counter() - begin) * 1000 / len(test)
    solved = verify(test, codec.unpack_int64(checked)[:, None])[0].float().mean().item()

    lines = [
        "| Arm | Pass@1 | Avg output tokens | ms/puzzle, batch 1 | ms/puzzle, batch 32 | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {name} | {r['pass']:.1%} | {r['tokens']:.1f} | {r['ms_batch1']:.1f} | {r['ms_batch32']:.2f} "
        f"| {r['vram_mb']:.0f} |"
        for name, r in results.items()
    ]
    lines += [
        "",
        f"Search alone solves {solved:.1%} of puzzles ({search_batch:.2f} ms/puzzle when batched over all of them). "
        f"Peak training VRAM: {train_vram:.0f} MB.",
        f"{len(test)} unseen puzzles, {len(train)} training puzzles, {args.steps} steps x batch {args.batch_size} "
        f"per adapter, seed {args.seed}.",
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "results": results, "search_solved": solved, "train_log": logs}
    save(dest, record, "# Grid planning: BitWalk against the base model\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
