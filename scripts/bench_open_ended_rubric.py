"""Open-ended prompts without a rule checker: does a chosen rhetorical arc make better texts than a wrong one?

A local 4B model labels the beats of human stories, so the 0.5B builder can learn to write from a packed arc. The builder
then writes its own rubric for each prompt and grades its own texts with it; a small critic learns those grades and picks
one of 64 arcs. The 4B model judges the final texts blind, in both orders.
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
from bench_writing import Judge, load  # noqa: E402
from common import decode, encode, fit, keep_weights, load_lm, out_path, save  # noqa: E402
from textplans import TAIL, TextPlans, versus  # noqa: E402

from bitwalk import BitWalkSoftTokenBridge, RoPEBitWalkCodec, RubricCritic  # noqa: E402
from bitwalk.codec import HALT  # noqa: E402
from bitwalk.rubric_planner import MAX_MOVES, beats, candidates, pairwise_loss, plan_scores  # noqa: E402

HEAD = "<|im_start|>system\nYou write short texts of about 200 words.<|im_end|>\n<|im_start|>user\n"
STORY, DILEMMA = "Write a short story for this prompt: ", "Think this ambiguous question through and give a clear answer: "
CHUNK = 48
KINDS = (
    "A passage from a longer text:\n{}\n\nWhat does this passage mainly do?\n"
    "A: it grounds the text: setting, facts, who is there or what is given\n"
    "B: it raises tension: a twist, a threat, a conflict, a counter-argument or a hard case\n"
    "C: it shifts perspective: a new way to see things, a realisation or a hidden connection\n"
    "Answer with one letter, A, B or C."
)
DILEMMAS = """A nurse learns that a dying patient's family has been lying to the patient about the diagnosis. Should the nurse speak up?
A town can save either its old library or its only sports field. Which should it keep?
Your closest friend asks for honest feedback on a novel that is weak but took ten years. What do you say?
A self-driving taxi is safer than human drivers on average but fails in ways no human would. Should a city allow it?
A teacher finds that the best essay of the year was partly written by the student's older sister. What is fair?
Is a ship whose every plank was replaced over the years still the same ship?
A worker is offered twice the pay by a company whose product they think is harmless but useless. Should they go?
A village's dam gives power to thousands and slowly kills the river. Should it be taken down?
Two siblings inherit a house; one lived there and cared for the parents, one paid the bills from afar. Who should get it?
A scientist finds a result that is true, important and easy to misuse. Should it be published?
Can a promise made to someone who has since died still bind you?
A restaurant owner can keep all staff on lower wages or let two go and pay the rest well. What should the owner do?
A witness is nearly sure, but not certain, of what they saw. What should they tell the court?
Is it wrong to enjoy the music of a cruel composer?
A small shop's owner sees a hungry child steal bread. What should the owner do?
A doctor must choose between a proven drug that helps a little and a new one that may help a lot. How should they decide?
If a machine tells you it is sad, do you owe it anything?
A coach can play the star who broke a team rule or lose the final. What should the coach do?
A translator notices that an exact translation of a joke would insult the guests. What should they say?
Is it better to have a few deep friendships or many light ones?
A city wants to remove a statue of a founder who did both great and terrible things. What should happen to it?
A parent reads a teenager's diary by accident and finds a worrying secret. What now?
Should a museum return an object that it saved from destruction but never owned?
A manager must rank two people: one is brilliant and hard to work with, one is steady and kind. Who gets promoted?
An explorer can turn back safely with half a map or go on and maybe finish it. Which is wiser?
Does a forgotten good deed still matter?
A farmer can sell the family land to a school that needs it or keep a promise to a grandparent. What should they do?
A journalist can reveal a corrupt official only by exposing a frightened source. Should the story run?
Is a painting made by following exact instructions the work of the painter or of the person who wrote them?
A neighbour plays the piano beautifully, every night, too late. How should this be settled?
A rescue team has one boat, two islands in trouble and no idea which is worse. How should they choose?
If you could forget one painful memory for good, should you?""".splitlines()  # noqa: E501


class ArcTexts(TextPlans):
    """The trainer of the writing benchmark, with labelled rhetorical arcs in place of k-means step types."""

    def __init__(self, tok, model, train: list, test: list, arcs: torch.Tensor, seed: int):
        self.tok, self.model, self.head, self.train, self.test, self.train_plans = tok, model, HEAD, train, test, arcs
        self.tail, self.rng, self.logs = encode(tok, [TAIL])[0], random.Random(seed), {}
        self.codec = RoPEBitWalkCodec(d=256, steps=MAX_MOVES, halt=True).to("cuda")
        self.bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")


def label(judge: Judge, texts: list[str], centre: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(texts, 16) arcs, and the mean logits, which are taken off so that no move is a habit of the labeller."""
    parts = [beats(t) or [""] for t in texts]
    odds = judge.odds([KINDS.format(b) for p in parts for b in p], "The passage mainly does", "ABC", 32)
    centre = odds.mean(0) if centre is None else centre
    kinds = iter((odds - centre).argmax(-1).tolist())
    arcs = [[next(kinds) for _ in p] for p in parts]
    return torch.tensor([a + [HALT] * (MAX_MOVES - len(a)) for a in arcs], device="cuda"), centre


def agreement(written: torch.Tensor, plan: torch.Tensor) -> list[float]:
    """Share of beats on which two arcs agree; beats that only one of them has count as wrong."""
    either = (written != HALT) | (plan != HALT)
    return (((written == plan) & either).sum(1) / either.sum(1)).tolist()


@torch.no_grad()
def rubrics(trial: ArcTexts, prompts: list[str]) -> list[list[str]]:
    """Three criteria per prompt, written by the untouched builder."""
    ask = "{}\n\nBefore writing, list exactly 3 short criteria that a great answer to this particular request must meet. One line each, numbered."
    ids = [x + trial.tail + encode(trial.tok, ["1."])[0] for x in encode(trial.tok, [HEAD + ask.format(p) for p in prompts])]
    out = []
    with trial.model.disable_adapter():
        for i in range(0, len(ids), 64):
            for text in decode(trial.tok, trial.model, ids[i : i + 64], 110)[0]:
                lines = [re.sub(r"^\W*\d*[.)]?\W*", "", s).strip() for s in text.splitlines()]
                lines = [s for s in lines if len(s.split()) >= 3][:3]
                out.append(lines + ["It fits the request and holds interest from the first line to the last."] * (3 - len(lines)))
    return out


@torch.no_grad()
def grade(trial: ArcTexts, prompts: list[str], criteria: list[list[str]], texts: list[str]) -> torch.Tensor:
    """Mean yes-minus-no logit of the untouched builder over the three criteria of each text."""
    yes, no = (encode(trial.tok, [w])[0][0] for w in ("Yes", "No"))
    asks = [
        f"{HEAD}Request: {p}\n\nText:\n{t}\n\nCriterion: {c}\nDoes the text clearly meet this criterion? Answer Yes or No."
        for p, three, t in zip(prompts, criteria, texts)
        for c in three
    ]
    out, ids = [], [x + trial.tail for x in encode(trial.tok, asks)]
    eos = trial.tok.eos_token_id
    with trial.model.disable_adapter():
        for i in range(0, len(ids), 32):
            part = ids[i : i + 32]
            width = max(map(len, part))
            x = torch.tensor([[eos] * (width - len(r)) + r for r in part], device="cuda")
            mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in part], device="cuda")
            logits = trial.model(input_ids=x, attention_mask=mask, logits_to_keep=1).logits[:, -1].float()
            out.append(logits[:, yes] - logits[:, no])
    return torch.cat(out).view(-1, 3).mean(1)


def chunks(tok, prompts: list[str], criteria: list[list[str]]) -> tuple[torch.Tensor, torch.Tensor]:
    """The prompt and its three criteria as four padded chunks per row, with the mask of real tokens."""
    rows = [encode(tok, [s + "\n" + s for s in (p, *three)]) for p, three in zip(prompts, criteria)]  # twice: never under 8 tokens
    ids = [[t for part in row for t in part[:CHUNK] + [tok.eos_token_id] * (CHUNK - len(part))] for row in rows]
    mask = [[i < len(part) for part in row for i in range(CHUNK)] for row in rows]
    return torch.tensor(ids, device="cuda"), torch.tensor(mask, device="cuda")


def report(record: dict) -> str:
    a = record["args"]
    lines = [
        "# Open-ended prompts: rhetorical arcs chosen with a self-written rubric",
        "",
        "| Blind comparison | All prompts, first one wins | 95% interval | Stories | Dilemmas |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {n} | {w['won']:.1%} | {w['low']:.1%} to {w['high']:.1%} | {w['stories']:.1%} | {'-' if w['dilemmas'] is None else format(w['dilemmas'], '.1%')} |"
        for n, w in record["wins"].items()
    ]
    lines += ["", "| Texts | Words | Distinct three-word phrases | Beats that match the chosen arc | Own rubric grade | ms per text |", "|---|---:|---:|---:|---:|---:|"]
    lines += [
        f"| {n} | {r['words']:.0f} | {r['distinct']:.0%} | {r['match']:.1%} | {r['grade']:+.2f} | {r['ms']:.0f} |"
        for n, r in record["texts"].items()
    ]
    c = record["critic"]
    return "\n".join(lines) + (
        f"\n\n{record['checks']}\n"
        f"- The critic picks the text that the builder's own rubric prefers in {c['accuracy']:.1%} of held-out pairs (chance 50%).\n"
        f"- The chosen arc differs from the arc of another prompt in {c['differ']:.0%} of its beats.\n\n"
        f"{a['n_eval']} unseen prompts: {a['n_eval'] - len(DILEMMAS)} story prompts and {len(DILEMMAS)} hand-written dilemmas. All "
        f"training texts are stories. Builder {a['model_id']}; {a['steps']} steps x 16 on {record['n_train']} stories for both "
        f"trained arms; critic: {a['critic_prompts']} training prompts x 4 texts; 64 arcs per prompt; seed {a['seed']}; one text per "
        f"prompt at temperature 0.7. Judge and beat labeller: {a['judge']}. 50% means no difference.\n"
    )


def write_texts(args, train: list, test: list, arcs: torch.Tensor, saved: Path) -> dict:
    """Trains both arms and the critic, chooses the arcs and writes all texts. The builder is freed on return."""
    tok, model = load_lm(args.model_id, ["tuned", "latent"])
    trial = ArcTexts(tok, model, train, test, arcs, args.seed)
    for arm, micro in (("tuned", 4), ("latent", 2)):
        trial._fit_arm(arm, args.steps, micro)
    model.save_pretrained(saved, selected_adapters=["tuned", "latent"])
    model.eval()

    # The builder writes four texts per training prompt from random arcs and grades them with its own rubric.
    codec, pool = trial.codec, trial.codec.pack_int64(arcs)
    some = random.Random(args.seed).sample(range(len(train)), args.critic_prompts)
    asked = [train[i][0] for i in some]
    tried = candidates(codec, pool, (len(asked), 4))
    trial.test = [train[i] for i in some]
    texts = trial.write("latent", codec.unpack_int64(tried), each=4, max_new=args.max_new, heat=0.7)[0]
    trial.test = test
    criteria = rubrics(trial, asked)
    four = lambda rows: [r for r in rows for _ in range(4)]  # noqa: E731
    reward = grade(trial, four(asked), four(criteria), texts).view(-1, 4)

    critic, body = RubricCritic(model.config).to("cuda"), model.get_base_model().model
    ids, mask = chunks(tok, asked, criteria)
    n_dev = len(asked) // 8
    vectors = codec.encode(tried)

    def critic_loss(_: int) -> torch.Tensor:
        pick = torch.randint(n_dev, len(asked), (64,), device="cuda")
        with model.disable_adapter():
            memory = critic.read(body, ids[pick], mask[pick], CHUNK, soft=True)
        return pairwise_loss(critic(memory, vectors[pick]), reward[pick])

    trial.logs["critic"] = fit("critic", critic_loss, [{"params": list(critic.parameters()), "lr": 3e-4}], args.critic_steps)

    @torch.no_grad()
    def judge_arcs(ids: torch.Tensor, mask: torch.Tensor, arcs: torch.Tensor) -> torch.Tensor:
        with model.disable_adapter():
            return critic(critic.read(body, ids, mask, CHUNK), codec.encode(arcs))

    scores = judge_arcs(ids[:n_dev], mask[:n_dev], tried[:n_dev])
    upper = torch.ones(4, 4, dtype=torch.bool, device="cuda").triu(1)
    same = ((scores[:, :, None] > scores[:, None]) == (reward[:n_dev, :, None] > reward[:n_dev, None]))[:, upper]

    prompts = [p for p, _ in test]
    test_criteria = rubrics(trial, prompts)
    options = candidates(codec, pool, (len(test), 64))
    near = torch.nn.functional.normalize(trial.embed(trial.ask(test)), dim=-1) @ torch.nn.functional.normalize(trial.embed(trial.ask(train)), dim=-1).T
    goals = pool[near.topk(4, 1).indices]  # the arcs people used for the four most similar training prompts
    total = plan_scores(codec, judge_arcs(*chunks(tok, prompts, test_criteria), options), options, goals)
    chosen = codec.unpack_int64(options.gather(1, total.argmax(1, keepdim=True)).squeeze(1))
    # Shifted by one inside each kind of prompt, so a story never gets the arc of a dilemma.
    n_stories = len(test) - len(DILEMMAS)
    wrong = torch.cat([chosen[:n_stories].roll(1, 0), chosen[n_stories:].roll(1, 0)])
    critic_row = {"accuracy": same.float().mean().item(), "differ": 1 - sum(agreement(wrong, chosen)) / len(chosen)}

    ours, tuned, shuffled, normal = "BitWalk-Rubric", "Plain fine-tuned", "BitWalk, wrong plan", "Normal model"
    written, rows = {}, {}
    for name, arm, plans in ((normal, None, None), (tuned, "tuned", None), (shuffled, "latent", wrong), (ours, "latent", chosen)):
        torch.manual_seed(args.seed)
        written[name], _, ms = trial.write(arm, None if plans is None else plans[:, None], max_new=args.max_new, heat=0.7)
        words = [s.split() for s in written[name]]
        distinct = [len({*zip(w, w[1:], w[2:])}) / max(1, len(w) - 2) for w in words]
        rows[name] = {
            "words": sum(map(len, words)) / len(words), "distinct": sum(distinct) / len(words), "ms": ms,
            "grade": grade(trial, prompts, test_criteria, written[name]).mean().item(),
        }  # fmt: skip
        print(f"  {name}: {rows[name]}", flush=True)
    return {"written": written, "texts": rows, "criteria": test_criteria, "chosen": chosen, "wrong": wrong,
            "critic": critic_row, "train_log": trial.logs}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--judge", default="janhq/Jan-v1-4B", help="local chat model, folder or cached name")
    parser.add_argument("--steps", type=int, default=600, help="steps of 16 stories for both trained arms")
    parser.add_argument("--critic_prompts", type=int, default=512)
    parser.add_argument("--critic_steps", type=int, default=400)
    parser.add_argument("--n_eval", type=int, default=128)
    parser.add_argument("--max_new", type=int, default=420)
    parser.add_argument("--n_train", type=int, help="use only the first stories, for a quick try")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/open_ended_rubric")
    args = parser.parse_args()
    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    saved = ROOT / "checkpoints" / dest.name
    keep_weights(saved / "latent/adapter_model.safetensors")
    saved.mkdir(parents=True, exist_ok=True)

    train, test = load("validation"), load("test")
    seen = {p for p, _ in train}
    test = random.Random(args.seed).sample([r for r in test if r[0] not in seen], args.n_eval - len(DILEMMAS))
    person = [a for _, a in test]
    test = [(STORY + p, a) for p, a in test] + [(DILEMMA + d, "") for d in DILEMMAS]
    from transformers import AutoTokenizer

    count = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    train = [(STORY + p, a) for p, a in train if len(encode(count, [a])[0]) < 420][: args.n_train]
    judge = Judge(args.judge)
    arcs, centre = label(judge, [a for _, a in train])
    print("  moves:", torch.bincount(arcs.flatten(), minlength=4).tolist(), "distinct arcs:", len(arcs.unique(dim=0)), flush=True)
    del judge
    gc.collect()
    torch.cuda.empty_cache()

    out = write_texts(args, train, test, arcs, saved)
    save(dest, {"args": vars(args)} | {k: v if isinstance(v, (dict, list)) else v.tolist() for k, v in out.items()})
    written, rows, chosen, wrong = (out[k] for k in ("written", "texts", "chosen", "wrong"))
    prompts, n_stories = [p for p, _ in test], len(person)
    normal, tuned, shuffled, ours = written
    gc.collect()
    torch.cuda.empty_cache()

    judge, wins, match = Judge(args.judge), {}, {}
    for name in written:
        found = label(judge, written[name], centre)[0]
        match[name] = agreement(found, chosen)
        rows[name]["match"] = sum(match[name]) / len(match[name])
        if name == shuffled:
            own = agreement(found, wrong)

    def duel(name: str, a: list[str], b: list[str]) -> None:
        n = n_stories
        score = judge(prompts[:n], a[:n], b[:n])
        if len(a) > n:
            score += judge(prompts[n:], a[n:], b[n:], "short answers", "answer")
        won = torch.tensor([(s > 0.5) + 0.5 * (s == 0.5) for s in score])
        means = won[torch.randint(len(won), (10_000, len(won)))].mean(1).sort().values
        wins[name] = {"won": won.mean().item(), "low": means[250].item(), "high": means[9749].item(),
                      "stories": won[:n].mean().item(), "dilemmas": won[n:].mean().item() if len(won) > n else None, "score": score}  # fmt: skip
        print(f"  {name}: {wins[name]['won']:.1%}", flush=True)

    for a, b in ((ours, normal), (ours, tuned), (ours, shuffled), (tuned, normal), (shuffled, tuned)):
        duel(f"{a} vs {b}", written[a], written[b])
    duel("Judge check: a person's story vs a person's story for another prompt", person, person[1:] + person[:1])
    checks = "\n".join([
        versus("Beats that match the chosen arc, BitWalk-Rubric", match[ours], "wrong plan", match[shuffled]),
        versus("Beats that match the chosen arc, BitWalk-Rubric", match[ours], "plain fine-tuned", match[tuned]),
        f"- Texts written from a wrong plan match that wrong plan in {sum(own) / len(own):.1%} of their beats.",
    ])  # fmt: skip
    named = vars(args) | {"judge": Path(args.judge).name}
    record = {"args": named, "wins": wins, "texts": rows, "critic": out["critic"], "checks": checks, "n_train": len(train), "train_log": out["train_log"]}
    save(dest, record, report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    main()
