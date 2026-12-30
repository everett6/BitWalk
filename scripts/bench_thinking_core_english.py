"""Can the thinking core reason about real English? Same training, arms and controls as bench_thinking_core.py, on real problems.

- musique: 2 to 4 questions that build on each other, over Wikipedia paragraphs. A thought is one sub-question and its answer.
- gsm8k: school maths. A thought is one written English sentence of the solution.

The LLM reads the whole prompt once, the core takes 4 or 8 steps for every problem, and the LLM writes the answer. When it
writes, it sees the paragraphs or the story but not the question, so what was asked must come through the thoughts. The
control hands every problem the thoughts of another one.
"""

from __future__ import annotations

import random
import re
import string
import sys

import bench_thinking_core as bench
from common import encode
from thoughts import Row

FULL_TEXT = 3600  # characters of all paragraphs together, about 900 tokens; other paragraphs are added up to here
MOST_TOKENS = 1100  # of a training problem; the longest 1.5% go up to 2,263, and a batch needs memory for its longest one


def musique(row: dict, paragraphs: int = 6) -> Row:
    """All paragraphs that hold a fact, and random others."""
    rng, steps, known = random.Random(row["id"]), [], {}
    for part in row["question_decomposition"]:
        # "#2" is the answer of the second question; a few questions hold a real "#9".
        asked = re.sub(r"#(\d+)", lambda m: known.get(m[1], m[0]), part["question"])
        steps.append(f"\n{asked.strip()}: {part['answer']}")
        known[str(len(steps))] = part["answer"]
    text = lambda p: f"{p['title']}: {p['paragraph_text']}"  # noqa: E731
    kept, others = ([text(p) for p in row["paragraphs"] if p["is_supporting"] == x] for x in (True, False))
    for other in rng.sample(others, len(others)):
        if len(kept) < paragraphs and sum(map(len, kept)) + len(other) <= FULL_TEXT:
            kept.append(other)
    rng.shuffle(kept)
    return Row("\n\n".join(kept), f"\n\nQuestion: {row['question']}", steps, f" {row['answer']}", aliases=tuple(row["answer_aliases"]))


def gsm8k(row: dict) -> Row:
    """The last sentence is the question."""
    text, (solution, answer) = " ".join(row["question"].split()), row["answer"].split("####")
    cut = max(text.rfind(s, 0, -1) for s in (". ", "! ", "? ")) + 1
    steps = [f"\n{x.strip()}" for x in re.sub(r"<<.*?>>", "", solution).split("\n") if x.strip()]
    return Row(text[:cut], text[cut:], steps, f" {answer.strip().replace(',', '')}")


def same_name(text: str, row: Row) -> bool:
    """The usual comparison for question answering: without case, punctuation and articles."""
    plain = lambda s: " ".join(re.sub(r"\b(a|an|the)\b", " ", s.lower().translate(str.maketrans("", "", string.punctuation))).split())  # noqa: E731
    return plain(text) in {plain(x) for x in (row.answer, *row.aliases)}


def same_number(text: str, row: Row) -> bool:
    try:
        return float(text.replace(",", "").strip(" .$\n")) == float(row.answer)
    except ValueError:
        return False


def load(allow_download: bool) -> None:
    import datasets
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    datasets.config.HF_HUB_OFFLINE = not allow_download
    get = lambda split: pq.read_table(hf_hub_download(  # noqa: E731
        "dgslibisey/MuSiQue", f"default/{split}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet", local_files_only=not allow_download)).to_pylist()  # fmt: skip
    train, test = ([musique(r) for r in get(split)] for split in ("train", "validation"))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct", local_files_only=not allow_download)
    sizes = map(len, encode(tok, ["".join((r.facts, r.question, *r.steps, r.answer)) for r in train]))
    bench.DATA["musique"] = bench.Data(
        [r for r, n in zip(train, sizes) if n <= MOST_TOKENS], {h: [r for r in test if len(r.steps) == h] for h in (2, 3, 4)}, ["2 hops", "3 hops", "4 hops"],
        same_name, "MuSiQue: exact match or a listed alias; at most 6 paragraphs instead of the official 20, so not comparable with published scores.")  # fmt: skip
    train, test = ([gsm8k(r) for r in datasets.load_dataset("openai/gsm8k", "main", split=split)] for split in ("train", "test"))
    bench.DATA["gsm8k"] = bench.Data([r for r in train if len(r.steps) <= 8], {8: test}, ["all problems"], same_number, "GSM8K: the same number.")


if __name__ == "__main__":
    bench.TRAIN, bench.TEST = {"musique": (4,), "gsm8k": (8,)}, {"musique": (2, 3, 4), "gsm8k": (8,)}
    bench.LONG, bench.SEEN = {"musique"}, {"musique", "gsm8k"}
    bench.ARMS = ("direct_answer", "written_english_cot", "continuous_core", "bitwalk_core_int64", "bitwalk_core_tree")
    bench.__doc__ = __doc__
    load("--allow_download" in sys.argv)
    bench.main(registers=4, arms=list(bench.ARMS[:4]), out="results/thinking_core_english")
