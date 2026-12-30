"""MATH-500: does a BitWalk plan help an ordinary LLM solve maths, compared with the same LLM without one?

Training solutions are cut into steps, and k-means on the LLM's own step embeddings gives each step one of four
types. BitWalk learns to write solutions from that packed plan; a proposer learns to guess the plan from the problem.
Uses the cached EleutherAI/hendrycks_math training split (7,500 problems) and HuggingFaceH4/MATH-500 as the test.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import encode, load_lm, out_path, save  # noqa: E402
from textplans import TextPlans, versus  # noqa: E402

from bitwalk.steps import normalise, split_steps  # noqa: E402
from bitwalk.verifiers import boxed  # noqa: E402

SUBJECTS = "algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus"
HEAD = "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>user\n"


def load() -> tuple[list[dict], list[dict]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    def rows(repo: str, file: str) -> list[dict]:
        found = try_to_load_from_cache(repo, file, repo_type="dataset", revision="refs/convert/parquet")
        if not isinstance(found, str):
            found = hf_hub_download(repo, file, repo_type="dataset", revision="refs/convert/parquet", local_files_only=True)
        return pq.read_table(found).to_pylist()

    train = [r for s in SUBJECTS.split() for r in rows("EleutherAI/hendrycks_math", f"{s}/train/0000.parquet")]
    return train, rows("HuggingFaceH4/MATH-500", "default/test/0000.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=1400, help="steps of 16 problems for both trained arms")
    parser.add_argument("--policy_steps", type=int, default=600)
    parser.add_argument("--n_eval", type=int, default=500)
    parser.add_argument("--votes", type=int, default=8)
    parser.add_argument("--eval_batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/math", help="output path without extension")
    args = parser.parse_args()
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train, test = load()
    rng.shuffle(train)
    test = test[: args.n_eval]
    tok, model = load_lm(args.model_id, ["tuned", "latent", "grid"], args.allow_download)
    set_peft_model_state_dict(model, load_file(ROOT / "checkpoints/ppnl/latent/adapter_model.safetensors"), "grid")
    fits = zip(train, encode(tok, [HEAD + r["problem"] for r in train]), encode(tok, [r["solution"] for r in train]))
    train = [(r["problem"], r["solution"]) for r, p, s in fits if len(p) < 300 and len(s) < 500]
    trial = TextPlans(tok, model, HEAD, train, [(r["problem"], r["solution"]) for r in test], split_steps, args.seed)
    trial.fit(args.steps, args.policy_steps, ROOT / "checkpoints" / dest.name, {"tuned": 4, "latent": 2})

    results, right = {}, {}

    def run(name: str, arm: str | None, plans: torch.Tensor | None = None, votes: int = 1) -> None:
        texts, tokens, ms = trial.write(arm, plans, votes, size=args.eval_batch, heat=0.7 if votes > 1 else None)
        answers = [boxed(t) for t in texts]
        final = []
        for i in range(len(test)):
            given = [normalise(a) for a in answers[i * votes : (i + 1) * votes] if a is not None]
            final.append(Counter(given).most_common(1)[0][0] if given else None)
        right[name] = [a == normalise(r["answer"]) for a, r in zip(final, test)]
        results[name] = {
            "accuracy": sum(right[name]) / len(test),
            "no_answer": sum(a is None for a in final) / len(test),
            "tokens": tokens,
            "ms": ms,
        }
        print(f"  {name}: {results[name]}", flush=True)
        save(dest, {"args": vars(args), "results": results, "right": right, "train_log": trial.logs})

    v = args.votes
    run("Normal model", None)
    run("Normal model, fine-tuned", "tuned")
    run("BitWalk, guessed plan", "latent", trial.guess(1))
    run("BitWalk, another problem's plan", "latent", trial.guess(1).roll(1, 0))
    run("BitWalk, plan taken from the answer key", "latent", trial.true_plans[:, None])
    run("BitWalk adapter trained on PPNL grids", "grid")
    run(f"Normal model, vote of {v}", None, votes=v)
    run(f"Normal model, fine-tuned, vote of {v}", "tuned", votes=v)
    run(f"BitWalk, vote of {v} guessed plans", "latent", trial.guess(v), v)

    def compare(a: str, b: str) -> str:
        return versus(a, right[a], b, right[b])

    lines = [f"| MATH-500 ({len(test)} problems) | Correct | No answer | Tokens | ms per problem |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {a} | {c['accuracy']:.1%} | {c['no_answer']:.1%} | {c['tokens']:.0f} | {c['ms']:.0f} |" for a, c in results.items()]
    lines += [
        "",
        compare("BitWalk, guessed plan", "Normal model"),
        compare("BitWalk, guessed plan", "Normal model, fine-tuned"),
        compare("BitWalk, guessed plan", "BitWalk, another problem's plan"),
        compare(f"BitWalk, vote of {v} guessed plans", f"Normal model, vote of {v}"),
        compare(f"BitWalk, vote of {v} guessed plans", f"Normal model, fine-tuned, vote of {v}"),
        "",
        f"Model {args.model_id}; {args.steps} steps x 16 on {len(train)} MATH training problems; seed {args.seed}. "
        "The plan from the answer key uses the reference solution, so it is a ceiling and not a score.",
    ]
    print("\n" + "\n".join(lines))
    record = {"args": vars(args), "results": results, "right": right, "train_log": trial.logs}
    save(dest, record, "# MATH-500\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
