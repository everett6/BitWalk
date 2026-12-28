"""WritingPrompts: does a BitWalk plan make an LLM's short stories better?

Trains on short stories of the validation split, writes stories for test prompts, and a larger local model picks the
better of two stories without knowing who wrote them. Every pair is judged in both orders.
Data: data/writingprompts/{validation,test}.parquet (euclaise/writingprompts).
"""

from __future__ import annotations

import argparse
import gc
import random
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import encode, load_lm, out_path, save  # noqa: E402
from textplans import TextPlans  # noqa: E402

from bitwalk.steps import split_steps  # noqa: E402

HEAD = "<|im_start|>system\nYou write short stories of about 200 words.<|im_end|>\n<|im_start|>user\nWrite a short story for this prompt: "


# Explicit stories are left out of training and testing.
EXPLICIT = re.compile(
    r"\b(sex\w*|erotic\w*|porn\w*|nude\w*|naked|horny|orgasm\w*|penis\w*|vagina\w*|cock|dick|pussy|cum|cumming|tits?|boobs?|breasts?"
    r"|nipples?|hump\w*|rap(?:e|ed|es|ing|ist)|molest\w*|incest\w*|genital\w*|masturbat\w*|blowjob|moan\w*|whore\w*|slut\w*|lust\w*"
    r"|thrust\w*|panties|prostitut\w*|brothel|stripper\w*|condoms?|virgin\w*|seduc\w*)\b",
    re.I,
)


def tidy(text: str) -> str:
    """Undoes the data set's tokenisation (`` It 's '' , she said .), which the judge would otherwise punish."""
    text = re.sub(r"``\s*|\s*''", '"', text.replace("’", "'").replace("“ ", '"').replace(" ”", '"'))
    text = re.sub(r" +([.,!?;:)]|n't\b|'(?:s|re|ve|ll|d|m)\b)", r"\1", re.sub(r"(\w) ' (s|t|re|ve|ll|d|m)\b", r"\1'\2", text))
    return re.sub(r"[ \t]*\n\s*", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def load(split: str) -> list[tuple[str, str]]:
    import pyarrow.parquet as pq

    rows = pq.read_table(ROOT / f"data/writingprompts/{split}.parquet").to_pylist()
    rows = [r for r in rows if re.match(r"\[ ?WP ?\]", r["prompt"]) and 80 <= len(r["story"].split()) <= 260]
    rows = [r for r in rows if not EXPLICIT.search(r["prompt"] + " " + r["story"])]
    return [(tidy(re.sub(r"^\[ ?WP ?\]", "", r["prompt"])), tidy(r["story"])) for r in rows]


ASK = (
    "Two {many} were written for this prompt:\n{prompt}\n\n### {One} A\n{a}\n\n### {One} B\n{b}\n\n"
    "Which {one} is better as a piece of writing: does it fit the prompt, make sense from start to end, "
    "and hold interest? Length alone does not matter. Answer with one letter, A or B."
)


class Judge:
    """Probability that the first of two stories is the better one, averaged over both orders."""

    def __init__(self, path: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}
        ).eval()

    @torch.no_grad()
    def odds(self, asks: list[str], opener: str, letters: str = "AB", size: int = 8) -> torch.Tensor:
        """(asks, letters) logits of the letter that follows ``opener`` in the model's answer."""
        texts = []
        for ask in asks:
            chat = self.tok.apply_chat_template(
                [{"role": "user", "content": ask}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            # Left to itself it opens with "Okay" and the odds of A and B are noise, so the answer is started for it.
            texts.append(chat + ("" if "</think>" in chat else "<think>\n\n</think>\n\n") + opener)
        ids, out = [self.tok.encode(f" {c}", add_special_tokens=False)[0] for c in letters], []
        for i in range(0, len(texts), size):
            x = self.tok(texts[i : i + size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            out.append(self.model(**x, logits_to_keep=1).logits[:, -1, ids].float())
        return torch.cat(out)

    def __call__(self, prompts: list[str], first: list[str], second: list[str], many="short stories", one="story") -> list[float]:
        asks = [
            ASK.format(many=many, one=one, One=one.capitalize(), prompt=p, a=x, b=y)
            for p, a, b in zip(prompts, first, second)
            for x, y in ((a, b), (b, a))
        ]
        p = self.odds(asks, f"The better {one} is {one.capitalize()}").softmax(-1)[:, 0].view(-1, 2)
        return ((p[:, 0] + 1 - p[:, 1]) / 2).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--judge", default="janhq/Jan-v1-4B", help="local chat model, folder or cached name")
    parser.add_argument("--steps", type=int, default=600, help="steps of 16 stories for both trained arms")
    parser.add_argument("--policy_steps", type=int, default=400)
    parser.add_argument("--n_eval", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/writing", help="output path without extension")
    args = parser.parse_args()

    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, ["tuned", "latent"], args.allow_download)
    train, test = load("validation"), load("test")
    seen = {p for p, _ in train}
    test = random.Random(args.seed).sample([r for r in test if r[0] not in seen], args.n_eval)
    train = [r for r, a in zip(train, encode(tok, [a for _, a in train])) if len(a) < 420]
    trial = TextPlans(tok, model, HEAD, train, test, split_steps, args.seed)
    trial.fit(args.steps, args.policy_steps, ROOT / "checkpoints" / dest.name, {"tuned": 4, "latent": 2})

    stories, results = {"Person": [a for _, a in test]}, {}
    for name, arm, plans in (
        ("Normal model", None, None),
        ("Normal model, fine-tuned", "tuned", None),
        ("BitWalk, guessed plan", "latent", trial.guess()),
        ("BitWalk, another prompt's plan", "latent", trial.guess().roll(1, 0)),
        ("BitWalk, plan of the person's story", "latent", trial.true_plans[:, None]),
    ):
        stories[name], tokens, ms = trial.write(arm, plans, max_new=420, heat=0.7)
        words = [s.split() for s in stories[name]]
        distinct = [len({*zip(w, w[1:], w[2:])}) / max(1, len(w) - 2) for w in words]
        results[name] = {"words": sum(map(len, words)) / len(words), "distinct": sum(distinct) / len(words), "ms": ms}
        print(f"  {name}: {results[name]}", flush=True)
        save(dest, {"args": vars(args), "stories": results, "texts": stories, "train_log": trial.logs})
    logs = trial.logs
    del trial, model
    gc.collect()
    torch.cuda.empty_cache()

    judge, prompts, wins = Judge(args.judge), [p for p, _ in test], {}

    def duel(name: str, a: list[str], b: list[str]) -> str:
        score = judge(prompts, a, b)
        won = torch.tensor([(s > 0.5) + 0.5 * (s == 0.5) for s in score])
        means = won[torch.randint(len(won), (10_000, len(won)))].mean(1).sort().values
        wins[name] = {"won": won.mean().item(), "low": means[250].item(), "high": means[9749].item(), "score": score}
        print(f"  {name}: {wins[name]['won']:.1%}", flush=True)
        save(dest, {"args": vars(args), "stories": results, "texts": stories, "wins": wins, "train_log": logs})
        return f"| {name} | {won.mean():.1%} | {means[250]:.1%} to {means[9749]:.1%} |"

    lines = [f"| Blind comparison on {len(test)} test prompts | First one wins | 95% interval |", "|---|---:|---:|"]
    ours = "BitWalk, guessed plan"
    for a, b in (
        (ours, "Normal model"),
        (ours, "Normal model, fine-tuned"),
        (ours, "BitWalk, another prompt's plan"),
        ("BitWalk, plan of the person's story", "Normal model, fine-tuned"),
        ("Normal model, fine-tuned", "Normal model"),
        ("Person", "Normal model"),
    ):
        lines.append(duel(f"{a} vs {b}", stories[a], stories[b]))
    person = stories["Person"]
    lines.append(duel("Judge check: a person's story vs a person's story for another prompt", person, person[1:] + person[:1]))
    lines += ["", "| Stories | Words | Distinct three-word phrases | ms per story |", "|---|---:|---:|---:|"]
    lines += [f"| {n} | {c['words']:.0f} | {c['distinct']:.0%} | {c['ms']:.0f} |" for n, c in results.items()]
    lines += [
        "",
        f"Model {args.model_id}; {args.steps} steps x 16 on {len(train)} stories; seed {args.seed}; one story per prompt "
        f"at temperature 0.7. Judge: {Path(args.judge).name}. 50% means no difference.",
    ]
    print("\n" + "\n".join(lines))
    named = vars(args) | {"judge": Path(args.judge).name}
    record = {"args": named, "stories": results, "wins": wins, "train_log": logs}
    save(dest, record, "# Writing\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
