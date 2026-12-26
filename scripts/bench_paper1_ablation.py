"""Phase 1 causal ablation: can an LLM execute a plan that it only receives as one soft token?

Task: a random scope-valid AST walk is rendered as a bracket/leaf string. The prompt never contains the
walk, so arms 1-3 cannot succeed except by luck. Arm 5 writes the same walk in the prompt as text: only
4 vs 5 says whether the soft token is competitive with plain language.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bitwalk import CODEBOOKS, BitWalkSoftTokenBridge, RoPEBitWalkCodec, forced_latent_alignment_step  # noqa: E402
from bitwalk.bridge import splice_soft_token, symmetric_kl  # noqa: E402
from bitwalk.codec import DOWN, UP  # noqa: E402

GLYPHS = ("(", ")", ",", "x")
PREFIX = "Write the nested expression described by the plan. Use ( ) , and x separated by spaces.\nPlan:"
SUFFIX = "\nExpression:"
ARMS = ("1 base, no token", "2 zeroed token", "3 random int64 token", "4 true int64 token", "5 clue as text")


def random_walk(steps: int, rng: random.Random) -> tuple[int, ...]:
    """A walk that never pops below the root and closes every block."""
    walk, depth = [], 0
    for left in range(steps, 0, -1):
        options = [2, 3] if depth < left else []
        options += [DOWN] if depth + 1 < left else []
        options += [UP] if depth else []
        move = rng.choice(options)
        depth += (move == DOWN) - (move == UP)
        walk.append(move)
    return tuple(walk)


class Task:
    """Tokenised prompts and answers for batches of walks."""

    def __init__(self, tokenizer, device: str):
        self.tok, self.device = tokenizer, device
        self.prefix = tokenizer(PREFIX, add_special_tokens=False).input_ids
        self.suffix = tokenizer(SUFFIX, add_special_tokens=False).input_ids

    @staticmethod
    def answer(walk: tuple[int, ...]) -> str:
        return " ".join(GLYPHS[m] for m in walk)

    def prompt_ids(self, walk: tuple[int, ...], as_text: bool) -> list[int]:
        clue = " " + " ".join(CODEBOOKS["AST"][m] for m in walk) if as_text else ""
        return self.prefix + (self.tok(clue, add_special_tokens=False).input_ids if clue else []) + self.suffix

    def batch(self, walks: list[tuple[int, ...]], as_text: bool) -> tuple[Tensor, Tensor, Tensor]:
        """Right-padded ids, labels (-100 outside the answer) and attention mask."""
        rows = []
        for walk in walks:
            prompt = self.prompt_ids(walk, as_text)
            target = self.tok(" " + self.answer(walk), add_special_tokens=False).input_ids + [self.tok.eos_token_id]
            rows.append((prompt + target, [-100] * len(prompt) + target))
        width = max(len(ids) for ids, _ in rows)
        ids = [r + [self.tok.eos_token_id] * (width - len(r)) for r, _ in rows]
        labels = [r + [-100] * (width - len(r)) for _, r in rows]
        mask = [[1] * len(r) + [0] * (width - len(r)) for r, _ in rows]
        return tuple(torch.tensor(x, device=self.device) for x in (ids, labels, mask))


def train(model, task: Task, args, rng, held_out: set, bridge=None, codec=None) -> list[dict]:
    """Trains the active LoRA, and the bridge if given, on walks outside ``held_out``."""
    lora = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": lora, "lr": args.lr}]
    if bridge is not None:
        groups.append({"params": list(bridge.parameters()), "lr": args.bridge_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [g["lr"] for g in groups], total_steps=args.train_steps, pct_start=0.05
    )
    log, start = [], time.time()
    for step in range(1, args.train_steps + 1):
        walks = []
        while len(walks) < args.batch_size:
            walk = random_walk(args.walk_steps, rng)
            if walk not in held_out:
                walks.append(walk)
        ids, labels, mask = task.batch(walks, as_text=bridge is None)
        if bridge is not None:
            paths = codec.pack_int64(torch.tensor(walks, device=task.device))
            stats = forced_latent_alignment_step(
                model, bridge, codec, paths, ids, labels, mask, len(task.prefix), args.lambda_kl, optimizer=optimizer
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
        if step % max(1, args.train_steps // 20) == 0:
            log.append({"step": step, **{k: round(float(v), 4) for k, v in stats.items()}})
            print(f"  {log[-1]}  {time.time() - start:.0f}s", flush=True)
    return log


@torch.no_grad()
def evaluate(model, task: Task, walks: list, args, soft: Tensor | None, as_text: bool) -> dict:
    """Pass@1 under greedy decoding, single-prompt latency, peak VRAM and teacher-forced logits."""
    torch.cuda.reset_peak_memory_stats()
    embed = model.get_input_embeddings()

    def generate(rows: slice) -> list[str]:
        prompts = [task.prompt_ids(w, as_text) for w in walks[rows]]
        width = max(map(len, prompts))  # left padding, in case text clues differ in length
        ids = torch.tensor([[task.tok.eos_token_id] * (width - len(p)) + p for p in prompts], device=task.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=task.device)
        embeds = embed(ids)
        if soft is not None:
            embeds = splice_soft_token(embeds, soft[rows], len(task.prefix))
            mask = F.pad(mask, (1, 0), value=1)
        out = model.generate(
            inputs_embeds=embeds,
            attention_mask=mask,
            max_new_tokens=args.walk_steps * 2 + 2,
            do_sample=False,
            pad_token_id=task.tok.eos_token_id,
        )
        return task.tok.batch_decode(out, skip_special_tokens=True)

    outputs = [o for i in range(0, len(walks), 64) for o in generate(slice(i, i + 64))]
    exact = [o.strip() == task.answer(w) for o, w in zip(outputs, walks)]
    chars = [
        sum(a == b for a, b in zip(o.split(), task.answer(w).split())) / args.walk_steps for o, w in zip(outputs, walks)
    ]
    peak = torch.cuda.max_memory_allocated() / 2**30

    times = []
    for i in range(22):
        torch.cuda.synchronize()
        start = time.perf_counter()
        generate(slice(i, i + 1))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)

    ids, labels, mask = task.batch(walks[:64], as_text)
    embeds = embed(ids)
    if soft is not None:
        pos = len(task.prefix)
        embeds = splice_soft_token(embeds, soft[:64], pos)
        labels = torch.cat([labels[:, :pos], labels.new_full((len(labels), 1), -100), labels[:, pos:]], 1)
        mask = F.pad(mask, (1, 0), value=1)
    logits = model(inputs_embeds=embeds, attention_mask=mask, use_cache=False).logits[:, :-1]
    return {
        "pass@1": sum(exact) / len(exact),
        "move_acc": sum(chars) / len(chars),
        "latency_ms": sorted(times[2:])[10],
        "peak_vram_gb": peak,
        "prompt_tokens": len(task.prompt_ids(walks[0], as_text)) + (soft is not None),
        "sample": outputs[0],
        "logits": logits[labels[:, 1:] != -100].cpu(),  # off the GPU, so it does not count in the next arm
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--walk_steps", type=int, default=12)
    parser.add_argument("--train_steps", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--bridge_lr", type=float, default=1e-3)
    parser.add_argument("--lambda_kl", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default=str(ROOT / "results" / "paper1_ablation"))
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = {"local_files_only": not args.allow_download}
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, **local)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, **local).to("cuda")
    config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, config, adapter_name="latent")
    model.add_adapter("text", config)

    codec = RoPEBitWalkCodec(d=256, steps=args.walk_steps).to("cuda")
    bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")
    task = Task(tokenizer, "cuda")
    held_out: dict = {}
    while len(held_out) < args.eval_size:
        held_out[random_walk(args.walk_steps, rng)] = None
    walks = list(held_out)

    logs, train_vram = {}, {}
    for name in ("latent", "text"):
        print(f"Training the {name} adapter for {args.train_steps} steps")
        model.set_adapter(name)
        torch.cuda.reset_peak_memory_stats()
        latent = name == "latent"
        logs[name] = train(model, task, args, rng, set(walks), bridge if latent else None, codec if latent else None)
        train_vram[name] = torch.cuda.max_memory_allocated() / 2**30

    model.eval()
    with torch.no_grad():
        true = bridge(codec.encode(codec.pack_int64(torch.tensor(walks, device="cuda"))))
        noise = bridge(codec.encode(codec.random_paths(len(walks))))
    results = {}
    with model.disable_adapter():
        results[ARMS[0]] = evaluate(model, task, walks, args, None, False)
    model.set_adapter("latent")
    for arm, soft in zip(ARMS[1:4], (torch.zeros_like(true), noise, true)):
        results[arm] = evaluate(model, task, walks, args, soft, False)
    model.set_adapter("text")
    results[ARMS[4]] = evaluate(model, task, walks, args, None, True)

    reference = results[ARMS[3]]["logits"]
    for r in results.values():
        r["kl_vs_true"] = symmetric_kl(reference, r.pop("logits")).item()

    lines = [
        "| Arm | Pass@1 | Moves correct | KL vs true token | Latency (ms) | Peak eval VRAM (GB) | Prompt tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {arm} | {r['pass@1']:.1%} | {r['move_acc']:.1%} | {r['kl_vs_true']:.2f} | {r['latency_ms']:.0f} "
        f"| {r['peak_vram_gb']:.2f} | {r['prompt_tokens']} |"
        for arm, r in results.items()
    ]
    lines.append("\nPeak training VRAM: " + ", ".join(f"{k} {v:.2f} GB" for k, v in train_vram.items()))
    print("\n" + "\n".join(lines))
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    record = {"args": vars(args), "results": results, "train_vram_gb": train_vram, "train_log": logs}
    out.with_suffix(".json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
