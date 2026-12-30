"""One Boxoban solver made of the proposer, the search, the BitWalk token and the LLM, trained to work together.

Stage 1 trains the LLM to copy any plan out of the token. Stage 2 trains the proposer with GRPO and stage 3 the LLM
with GRPO; both rewards come from the game rules alone, never from released solutions. A stage is kept only if it
helps on validation levels. The test set only gives the final scores and decides nothing.
Starts from the checkpoints of bench_boxoban_search.py and bench_boxoban.py.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from bench_boxoban import TAIL, prompt, read_plan, words  # noqa: E402
from bench_boxoban_search import T, read_levels, solves  # noqa: E402
from common import collate, decode, encode, fit, keep_weights, load_lm, out_path, save, timed  # noqa: E402
from textplans import versus  # noqa: E402

from bitwalk import (  # noqa: E402
    BitWalkSoftTokenBridge,
    LatentBitWalkGRUProposer,
    RoPEBitWalkCodec,
    forced_latent_alignment_step,
)
from bitwalk.boxoban import Levels, parse, play, search  # noqa: E402
from bitwalk.bridge import splice_soft_token  # noqa: E402
from bitwalk.ppnl import pad  # noqa: E402


class Solver:
    """``solver(levels)`` returns the LLM's plan for every level, or None where the search found nothing."""

    def __init__(self, model_id: str, budget: int = 32768, allow_download: bool = False):
        self.tok, self.model = load_lm(model_id, ["latent"], allow_download)
        self.codec = RoPEBitWalkCodec(d=256, steps=T).to("cuda")
        self.bridge = BitWalkSoftTokenBridge(256, self.model.get_input_embeddings().weight).to("cuda")
        self.policy, self.budget = LatentBitWalkGRUProposer(T, 1024, 400).to("cuda"), budget
        self.tail = encode(self.tok, [TAIL])[0]

    def load(self, reader: Path, proposer: Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(self.model, load_file(reader / "latent/adapter_model.safetensors"), "latent")
        self.bridge.load_state_dict(torch.load(reader / "bridge.pt"))
        self.policy.load_state_dict(torch.load(proposer))

    def save(self, folder: Path) -> None:
        self.model.save_pretrained(folder)
        torch.save(self.bridge.state_dict(), folder / "bridge.pt")
        torch.save(self.policy.state_dict(), folder / "policy.pt")

    def propose(self, levels: Levels, n: int) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.policy(len(levels) * n, levels.features().repeat_interleave(n, 0))[0].view(len(levels), n, T)

    def find(self, texts: list[str], budget: int | None = None) -> list[list[int] | None]:
        """Search only. The LLM's plan needs an end marker, so 32-move plans are left out."""
        budget, levels, found = budget or self.budget, parse(texts).to("cuda"), []
        size = max(1, 65536 // budget)
        for i in range(0, len(texts), size):
            found += search(levels[slice(i, i + size)], self.propose, self.codec, budget)
        return [p if p and len(p) < T else None for p in found]

    def pack(self, plans: list[list[int]]) -> torch.Tensor:
        return self.codec.pack_int64(torch.tensor([pad(p, T) for p in plans], device="cuda"))

    def ask(self, texts: list[str]) -> list[list[int]]:
        return [i + self.tail for i in encode(self.tok, [prompt(t) for t in texts])]

    def read(self, texts: list[str], plans: list[list[int]], samples: int = 1, size: int = 64) -> list[str]:
        """The LLM's answers when each plan is given as one soft token."""
        out = []
        for i in range(0, len(texts), size):
            soft = self.bridge(self.codec.encode(self.pack(plans[i : i + size])))
            out += decode(self.tok, self.model, self.ask(texts[i : i + size]), 40, soft, len(self.tail), samples)[0]
        return out

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> list[list[int] | None]:
        found = self.find(texts)
        keys = [i for i, p in enumerate(found) if p]
        answers = iter(self.read([texts[i] for i in keys], [found[i] for i in keys]))
        return [read_plan(next(answers)) if p else None for p in found]


def won(texts: list[str], plans: list) -> list[bool]:
    return [bool(p) and solves(t, p, strict=False) for t, p in zip(texts, plans)]


def train_reader(s: Solver, texts: list[str], steps: int, rng: random.Random, check) -> list[dict]:
    def loss(_: int):
        some = rng.sample(texts, 8)
        # Random routes: the level gives no hint about them, so every move has to come out of the token.
        plans = [[rng.randrange(4) for _ in range(rng.randint(1, T - 1))] for _ in some]
        ids = s.ask(some)
        targets = [a + [s.tok.eos_token_id] for a in encode(s.tok, [words(p) for p in plans])]
        tensors = collate(ids, targets, s.tok.eos_token_id)
        position = max(map(len, ids)) - len(s.tail)
        return forced_latent_alignment_step(s.model, s.bridge, s.codec, s.pack(plans), *tensors, position)["loss"]

    groups = [{"params": [p for p in s.model.parameters() if p.requires_grad], "lr": 2e-4}]
    return fit("reader", loss, [*groups, {"params": s.bridge.parameters(), "lr": 5e-4}], steps, 2, after=check)


def advantages(reward: torch.Tensor) -> torch.Tensor:
    """GRPO: rewards normalised within each level's group (rows)."""
    return (reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-4)


def train_proposer(s: Solver, texts: list[str], steps: int, check) -> list[dict]:
    """GRPO on the moves; the entropy bonus keeps samples different, which the search needs."""
    levels, n = parse(texts).to("cuda"), 64

    def loss(_: int):
        part = levels[torch.randint(len(levels), (192,), device="cuda")]
        with torch.no_grad():
            walks = s.propose(part, n)
            solved = (play(part, walks)[0] < 999).float()
        # Only levels that some tries solve and others miss teach anything; 48 at a time fit in memory.
        keep = (solved.std(1) > 0).nonzero().squeeze(1)[:48]
        if not len(keep):
            return 0 * sum(p.sum() for p in s.policy.parameters())
        context = part[keep].features().repeat_interleave(n, 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, logp, entropy = s.policy(len(context), context, walks[keep].view(-1, T))
        return -(advantages(solved[keep]).flatten() * logp.float()).mean() - 0.01 * T * entropy.float().mean()

    return fit("proposer", loss, [{"params": s.policy.parameters(), "lr": 5e-5}], steps, after=check)


def train_llm(s: Solver, texts: list[str], steps: int, rng: random.Random, check) -> list[dict]:
    """GRPO on the LLM's own answers to plans from the search: 1 if the written plan solves the level, else 0."""
    pool = []
    for i in range(0, len(texts), 512):
        part = texts[i : i + 512]
        pool += [(t, p) for t, p in zip(part, s.find(part, 4096)) if p]
    print(f"  search solves {len(pool)} of {len(texts)} training levels for the LLM's RL", flush=True)

    def loss(_: int):
        n, eos = 8, s.tok.eos_token_id
        some = rng.sample(pool, 2)
        texts_, plans = [t for t, _ in some for _ in range(n)], [p for _, p in some for _ in range(n)]
        s.model.eval()
        answers = s.read([t for t, _ in some], [p for _, p in some], n)
        s.model.train()
        reward = torch.tensor(won(texts_, [read_plan(a) for a in answers]), device="cuda").float().view(-1, n)
        gain = (advantages(reward) * (reward.std(1, keepdim=True) > 0)).flatten()
        ids = s.ask(texts_)
        tokens, labels, mask = collate(ids, [a + [eos] for a in encode(s.tok, answers)], eos)
        cut, one = max(map(len, ids)) - len(s.tail), mask.new_ones(len(mask), 1)
        embeds = splice_soft_token(s.model.get_input_embeddings()(tokens), s.bridge(s.codec.encode(s.pack(plans))), cut)
        mask, labels = torch.cat([mask[:, :cut], one, mask[:, cut:]], 1), torch.cat([labels[:, :1], labels], 1)
        span = labels.shape[1] - max(map(len, ids))
        logits = s.model(inputs_embeds=embeds, attention_mask=mask, use_cache=False, logits_to_keep=span).logits[:, :-1]
        target = labels[:, -span + 1 :]
        kept = target != -100
        nll = torch.nn.functional.cross_entropy(logits[kept].float(), target[kept], reduction="none")
        return (gain[:, None].expand_as(target)[kept] * nll).sum() / len(gain) / 8

    groups = [{"params": [p for p in s.model.parameters() if p.requires_grad], "lr": 2e-5}]
    return fit("llm", loss, [*groups, {"params": s.bridge.parameters(), "lr": 5e-5}], steps, 4, after=check)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--read_steps", type=int, default=6000)
    parser.add_argument("--proposer_steps", type=int, default=3000)
    parser.add_argument("--llm_steps", type=int, default=300)
    parser.add_argument("--files", type=int, default=900, help="training files of 1,000 levels")
    parser.add_argument("--n_valid", type=int, default=500)
    parser.add_argument("--n_eval", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/pipeline", help="output path without extension")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng, dest = random.Random(args.seed), out_path(args.out)
    keep_weights(ROOT / "checkpoints" / dest.name / "policy.pt")
    s = Solver(args.model_id, args.budget, args.allow_download)
    s.load(ROOT / "checkpoints/boxoban", ROOT / "checkpoints/boxoban_search/policy.pt")
    train = [t for file in read_levels("train", args.files) for t in file]
    valid, test = read_levels("valid", 1)[0][: args.n_valid], read_levels("test", 1)[0][: args.n_eval]
    known, logs, history, results = set(valid) | set(test), {}, [], {}
    train = [t for t in train if t not in known]

    def final(name: str) -> None:
        """Test-set scores: search alone, the whole solver, and how the solver's time splits."""
        found, search_ms = timed(s.find, test)
        keys = [i for i, p in enumerate(found) if p]
        answers, read_ms = timed(s.read, [test[i] for i in keys], [found[i] for i in keys])
        plans = [None] * len(test)
        for i, a in zip(keys, answers):
            plans[i] = read_plan(a)
        results[name] = {
            "search": won(test, found),
            "solver": won(test, plans),
            "copied": sum(plans[i] == found[i] for i in keys) / max(1, len(keys)),
            "ms": (search_ms + read_ms) / len(test),
        }
        c = results[name]
        print(f"  {name}: search {sum(c['search'])}, solver {sum(c['solver'])}, copied {c['copied']:.1%}", flush=True)
        save(dest, {"args": vars(args), "results": results, "validation": history, "train_log": logs})

    def reader_score() -> float:
        """Validation: share of random routes read back without a mistake."""
        draw = random.Random(1)
        plans = [[draw.randrange(4) for _ in range(draw.randint(1, T - 1))] for _ in valid]
        return sum(read_plan(a) == p for a, p in zip(s.read(valid, plans), plans)) / len(valid)

    def keep_best(name: str, score, modules: list, every: int):
        """A callback that scores on validation levels, plus a function that puts the best weights back."""
        grab = lambda: [{k: v.detach().clone() for k, v in m.named_parameters() if v.requires_grad} for m in modules]  # noqa: E731
        best = {"score": score(), "step": 0, "weights": grab()}
        history.append({"stage": name, "step": 0, "score": best["score"]})
        print(f"  {name} on validation before: {best['score']:.1%}", flush=True)

        def check(step: int) -> None:
            if step % every:
                return
            for m in modules:
                m.eval()
            now = score()
            for m in modules:
                m.train()
            history.append({"stage": name, "step": step, "score": now})
            print(f"  {name} on validation at step {step}: {now:.1%}", flush=True)
            if now > best["score"]:
                best.update(score=now, step=step, weights=grab())

        def restore() -> None:
            for m, saved in zip(modules, best["weights"]):
                m.load_state_dict(saved, strict=False)
                m.eval()
            print(f"  {name}: keeping step {best['step']} ({best['score']:.1%})", flush=True)

        return check, restore

    s.model.eval()
    s.policy.eval()
    final("Before")
    begin = time.time()

    check, restore = keep_best("reader", reader_score, [s.model, s.bridge], max(1, args.read_steps // 6))
    logs["reader"] = train_reader(s, train, args.read_steps, rng, check)
    restore()
    final("After reader training")

    search_score = lambda: sum(p is not None for p in s.find(valid)) / len(valid)  # noqa: E731
    check, restore = keep_best("search", search_score, [s.policy], max(1, args.proposer_steps // 6))
    logs["proposer"] = train_proposer(s, train, args.proposer_steps, check)
    restore()

    fixed = s.find(valid)
    keys = [i for i, p in enumerate(fixed) if p]
    asked, given = [valid[i] for i in keys], [fixed[i] for i in keys]
    llm_score = lambda: sum(won(asked, [read_plan(a) for a in s.read(asked, given)])) / max(1, len(keys))  # noqa: E731
    check, restore = keep_best("llm", llm_score, [s.model, s.bridge], max(1, args.llm_steps // 4))
    logs["llm"] = train_llm(s, rng.sample(train, min(len(train), 8192)), args.llm_steps, rng, check)
    restore()
    s.save(ROOT / "checkpoints" / dest.name)
    final("After reader training and RL")

    lines = [
        f"| Boxoban, {len(test)} test levels | Search alone | Whole solver (LLM answers) | Plans copied exactly | ms per level |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, c in results.items():
        a, b = sum(c["search"]) / len(test), sum(c["solver"]) / len(test)
        lines.append(f"| {name} | {a:.1%} | {b:.1%} | {c['copied']:.1%} | {c['ms']:.0f} |")
    after = "After reader training and RL"
    lines += [
        "",
        versus("Solver after", results[after]["solver"], "solver before", results["Before"]["solver"]),
        versus("Search after RL", results[after]["search"], "search before", results["Before"]["search"]),
        "",
        "| Validation, never used for training | Step | Score |",
        "|---|---:|---:|",
        *[f"| {h['stage']} | {h['step']} | {h['score']:.1%} |" for h in history],
        "",
        f"Model {args.model_id}; search budget {args.budget:,} walks; {args.read_steps} reader steps, {args.proposer_steps} "
        f"proposer RL steps, {args.llm_steps} LLM RL steps; {(time.time() - begin) / 60:.0f} minutes; seed {args.seed}. "
        "Reader score: random routes read back exactly. Search score: levels solved. LLM score: searched plans that "
        "still solve the level after the LLM wrote them out. Plans of 32 moves are not used (no room for the end mark).",
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "results": results, "validation": history, "train_log": logs}
    save(dest, record, "# The joined solver\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
