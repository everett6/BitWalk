"""The swarm bus and the N-gram memory inside a real LLM.

Swarm: two copies of one LLM each hold 16 private letter = number facts and a question about the partner's facts. They cannot
see each other's text. In each of two rounds both write one int64 packet; the packets travel in separate halves of one summed
vector, which both read as one soft token. The scheme is taught, not invented: the first packet asks for a letter, the second
one replies with the number. All 16 facts would need 126 bits, and a packet has 64. Left to find a scheme by itself, the swarm
got stuck at 2 facts, where it could send both numbers without ever asking.

Engram: 5,000 made-up API signatures go into an N-gram table in CPU memory, with the LLM frozen, against a LoRA that is
trained on the same signatures for as long. Both are then asked with a wording that was not used in training.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import Stages, answer_loss, collate, encode, finished_arms, fit, load_lm, out_path, save  # noqa: E402

from bitwalk import ArtificialEngramModule, BitWalkSoftTokenBridge, SwarmRoPECodec, ThoughtQuantizerHead  # noqa: E402
from bitwalk.stacked_25d import base4  # noqa: E402

MB = 2**20
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FACTS, SYMBOLS = 16, 32
USED = 3, 4  # symbols of a request (a letter) and of a reply (a number); the rest stay 0
SYLLABLES = "ba ce di fo gu ha je ki lo mu na pe qui ro su ta ve wi xo zu".split()
PARAMS = "count path mode size name seed axis limit".split()
TYPES = "int str bool float list dict".split()


class Swarm(nn.Module):
    """Two agents, one LLM. ``shift`` hands every pair the bus of another pair, as a control."""

    def __init__(self, embedding: Tensor, d: int = 256):
        super().__init__()
        self.codec, self.shift = SwarmRoPECodec(d, 2, SYMBOLS), 0
        self.head = ThoughtQuantizerHead(embedding.shape[1], SYMBOLS, 1.0)
        self.bridge = BitWalkSoftTokenBridge(d, embedding)
        self.to(embedding.device)

    def hear(self, packets: Tensor) -> Tensor:
        """Packets (pairs, 2) -> what each agent reads (2 * pairs, d): the shared bus, with its own half first."""
        bus = self.codec.encode(packets).sum(1).roll(self.shift, 0).unflatten(-1, (2, -1))
        return torch.stack([bus, bus.flip(1)], 1).flatten(0, 1).flatten(1)

    def talk(self, core: nn.Module, prompt: Tensor, truth: Tensor | None = None) -> tuple[object, Tensor, Tensor | float]:
        """Prompts (2 * pairs, L), agents of a pair in a row -> cache after both rounds, symbols (2 * pairs, 2, T), loss.

        With ``truth`` the right packets are sent, whatever the agents would have written (teacher forcing).
        """
        out, sent, loss = core.model(input_ids=prompt, use_cache=True), [], 0.0
        for turn, used in enumerate(USED):
            logits = self.head.logits(out.last_hidden_state[:, -1])[:, :used]
            if truth is None:
                symbols = F.pad(logits.argmax(-1), (0, SYMBOLS - used))
            else:
                symbols = truth[:, turn]
                loss = loss + F.cross_entropy(logits.flatten(0, 1), symbols[:, :used].flatten())
            sent.append(symbols)
            soft = self.bridge(self.hear(self.codec.sub.pack_int64(symbols).view(-1, 2))).to(out.last_hidden_state.dtype)
            out = core.model(inputs_embeds=soft, past_key_values=out.past_key_values, use_cache=True)
        return out.past_key_values, torch.stack(sent, 1), loss


def signatures(rng: random.Random, n: int) -> list[tuple[str, str]]:
    """Made-up functions and their signatures: 13,824 equally likely ones."""
    word = lambda k: "".join(rng.choice(SYLLABLES) for _ in range(k))  # noqa: E731
    names = set()
    while len(names) < n:
        names.add(f"{word(2)}.{word(2)}_{word(2)}")
    made = []
    for name in sorted(names):
        a, b = rng.sample(PARAMS, 2)
        made.append((name, f"({a}: {rng.choice(TYPES)}, {b}: {rng.choice(TYPES)}) -> {rng.choice(TYPES)}"))
    return made


def report(record: dict) -> str:
    a, r = record["args"], record["results"]
    lines = ["| Two agents, 16 private facts each | Right answers | Right requests (first packet) | Right replies (second packet) | Facts per agent at the end of training |", "|---|" + "---:|" * 4]
    for name, key, log in (("Swarm, two rounds of int64 packets", "swarm", "swarm"), ("Control: packets of another pair", "swapped", "swarm"), ("One agent that sees all 32 facts (upper bound)", "alone", "alone")):  # fmt: skip
        right, request, reply = r["swarm"][key]
        sent = f"{request:.1%} | {reply:.1%}" if key != "alone" else "- | -"
        lines.append(f"| {name} | {right:.1%} | {sent} | {4 * 2 ** len(record['train_log'][log][-1]['stages'])} |")
    lines += ["", "| 5,000 made-up API signatures | Whole signature right, new wording | Whole signature right, training wording | Trained numbers on the GPU | Table in CPU memory (MB) |", "|---|" + "---:|" * 4]
    for name, x in r["engram"].items():
        lines.append(f"| {name} | {x['new']:.1%} | {x['old']:.1%} | {x['gpu']:,} | {x['cpu_mb']:.0f} |")
    minutes = sum(x[-1]["seconds"] for x in record["train_log"].values()) / 60
    lines += [
        "",
        f"{a['n_eval']} pairs of agents (two questions each, numbers 10 to 99, so guessing gives 1%) and {a['n_eval']} random signatures out of 5,000. "
        f"Each trained signature arm: {a['engram_steps']} steps x 64 over all 5,000; the LLM itself stays frozen in the engram arm. Recall of stored facts is measured, "
        f"not new ones: nobody can know a made-up signature that was never stored. Swarm: {a['swarm_steps']} steps x {a['batch']} pairs, a quarter of that for the upper bound. {a['model_id']}; seed {a['seed']}; {minutes:.0f} minutes. "
        "The engram table learns at rate 0.2, picked from 0.01, 0.05 and 0.2 by training loss in short trials. The swarm's scheme (ask for a letter, reply with the number) is taught with the right packets as targets; at the test the agents write their own.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--n_eval", type=int, default=128)
    parser.add_argument("--swarm_steps", type=int, default=8000)
    parser.add_argument("--engram_steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=16, help="pairs of agents")
    parser.add_argument("--layer", type=int, default=2, help="decoder layer that the engram adds to")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow_download", action="store_true", help="fetch the model if it is not cached")
    parser.add_argument("--out", default="results/swarm_engram_llm", help="output path without extension")
    args = parser.parse_args()
    dest = out_path(args.out)
    torch.manual_seed(args.seed)
    tok, model = load_lm(args.model_id, ["swarm", "alone", "api", "api_fast"], args.allow_download)
    core, eos = model.get_base_model(), tok.eos_token_id
    ids = lambda text: tok(text, add_special_tokens=False).input_ids  # noqa: E731
    assert all(len(ids(f" {x}={n}")) == 4 for x in LETTERS for n in (10, 57, 99)), "facts must have equal lengths"
    results, logs = finished_arms(dest, vars(args))
    record = {"args": vars(args), "results": results, "train_log": logs}
    lora = lambda: {"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4}  # noqa: E731

    def pairs(rng: random.Random, n: int, facts: int, alone: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Prompts, answers and right packets, two agents per pair in a row."""
        prompts, answers, packets = [], [], []
        for _ in range(n):
            tables = [{x: rng.randrange(10, 100) for x in rng.sample(LETTERS, facts)} for _ in range(2)]
            wants = [rng.choice(list(t)) for t in tables[::-1]]
            for mine, other, want, asked in ((*tables, *wants), (*tables[::-1], *wants[::-1])):
                text = "My facts:" + "".join(f" {k}={v}" for k, v in mine.items())
                if alone:
                    text += "\nPartner's facts:" + "".join(f" {k}={v}" for k, v in other.items())
                prompts.append(ids(text + f"\nThe partner's {want} is"))
                answers.append(ids(f" {other[want]}")[-2:])
                packets.append([base4(LETTERS.index(want), SYMBOLS), base4(mine[asked] - 10, SYMBOLS)])
        return tuple(torch.tensor(x, device="cuda") for x in (prompts, answers, packets))

    lead = torch.tensor([ids("\nSo it is ")], device="cuda")

    def digits(cache, answers: Tensor) -> Tensor:
        """Logits (agents, 2, vocabulary) for the two digits, the second one given the first."""
        fed = torch.cat([lead.expand(len(answers), -1), answers[:, :1]], 1)
        return core.lm_head(core.model(input_ids=fed, past_key_values=cache, use_cache=True).last_hidden_state[:, -2:]).float()

    @torch.no_grad()
    def share_right(ask) -> list[float]:
        """Share of agents with both digits right (the second digit only counts behind a right first one), a right request, and a right reply."""
        right = torch.zeros(3)
        for i in range(0, args.n_eval, 32):
            prompt, answers, truth = pairs(random.Random(f"final {args.seed} {i}"), min(32, args.n_eval - i), FACTS, ask is all_facts)
            cache, sent, _ = ask(prompt)
            right[0] += (digits(cache, answers).argmax(-1) == answers).all(-1).sum().cpu()
            if sent is not None:
                right[1:] += (sent == truth).all(-1).sum(0).cpu()
        return (right / (2 * args.n_eval)).tolist()

    def all_facts(prompt: Tensor, truth: Tensor | None = None):
        return core.model(input_ids=prompt, use_cache=True).past_key_values, None, 0.0

    if "swarm" not in results:
        swarm = Swarm(core.get_input_embeddings().weight)
        row = {}
        for name, ask in (("swarm", lambda *p: swarm.talk(core, *p)), ("alone", all_facts)):
            torch.manual_seed(args.seed)
            rng, stages = random.Random(f"train {args.seed}"), Stages(2)  # 4, 8, then 16 facts each
            model.set_adapter(name)
            model.train()

            def loss(step: int) -> Tensor:
                prompt, answers, truth = pairs(rng, args.batch, 4 * 2**stages.now, name == "alone")
                cache, _, value = ask(prompt, truth)
                value = value + F.cross_entropy(digits(cache, answers).flatten(0, 1), answers.flatten())
                stages.update(step, value.item())
                return value

            extra = [{"params": list(swarm.parameters()), "lr": 1e-3}] if name == "swarm" else []
            logs[name] = fit(name, loss, [lora(), *extra], args.swarm_steps if name == "swarm" else args.swarm_steps // 4)
            logs[name][-1]["stages"] = stages.reached
            model.eval()
            row[name] = share_right(ask)
            if name == "swarm":
                swarm.shift = 1
                row["swapped"] = share_right(ask)
                swarm.shift = 0
        results["swarm"] = row
        print(f"  swarm: {row}", flush=True)
        save(dest, record)
        torch.cuda.empty_cache()

    apis = signatures(random.Random(args.seed), 5000)
    asks = ("What is the signature of {}?", "Signature: {}", "def {}")
    new_ask = "Please recall how to call {}"
    tests = random.Random(args.seed).sample(apis, args.n_eval)

    @torch.no_grad()
    def recall(ask: str) -> float:
        right = 0
        for i in range(0, args.n_eval, 64):
            part = tests[i : i + 64]
            x, _, mask = collate(encode(tok, [ask.format(n) + "\n->" for n, _ in part]), [[]] * len(part), eos)
            start = x.shape[1]
            for _ in range(24):  # no cache: the engram looks at the ids of the current call only
                x = torch.cat([x, core(input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[:, -1:].argmax(-1)], 1)
                mask = F.pad(mask, (0, 1), value=1)
            made = tok.batch_decode(x[:, start:])
            right += sum(m.split(tok.eos_token)[0].strip() == s for m, (_, s) in zip(made, part))
        return right / args.n_eval

    def learn(name: str, groups: list[dict], after=None) -> None:
        torch.manual_seed(args.seed)
        rng = random.Random(f"train {args.seed}")

        def loss(_step: int) -> Tensor:
            part = rng.sample(apis, 64)
            batch = collate(encode(tok, [rng.choice(asks).format(n) + "\n->" for n, _ in part]), [i + [eos] for i in encode(tok, [f" {s}" for _, s in part])], eos)
            return answer_loss(core, *batch)

        logs[name] = fit(name, loss, groups, args.engram_steps, after=after)

    def row(gpu: int = 0, cpu_mb: float = 0.0) -> dict:
        model.eval()
        return {"new": recall(new_ask), "old": recall(asks[0]), "gpu": gpu, "cpu_mb": cpu_mb}

    if "engram" not in results:
        rows = {}
        with model.disable_adapter():
            rows["LLM alone"] = row()
        # The table's rate was picked from three by training loss, so the LoRA gets a second rate as well.
        for name, adapter, factor in (("LoRA fine-tuning", "api", 1), ("LoRA fine-tuning, 10 x the learning rate", "api_fast", 10)):
            model.set_adapter(adapter)
            model.train()
            group = lora()
            group["lr"] *= factor
            learn(name, [group])
            rows[name] = row(sum(p.numel() for p in group["params"]))
        with model.disable_adapter():
            for p in model.parameters():
                p.requires_grad_(False)
            torch.manual_seed(args.seed)
            engram = ArtificialEngramModule(core.config.hidden_size).cuda()
            handles = engram.attach(core, core.model.layers[args.layer])
            small = [p for n, p in engram.named_parameters() if n != "table"]
            slow = torch.optim.SparseAdam([engram.table], lr=0.2)

            def write_table(_step: int) -> None:
                slow.step()
                slow.zero_grad()

            learn("engram", [{"params": small, "lr": 1e-3}], write_table)
            size = engram.table.numel() * 4 / MB
            assert engram.table.device.type == "cpu"
            rows["Engram table, frozen LLM"] = row(sum(p.numel() for p in small), size)
            with torch.no_grad():
                engram.table.copy_(engram.table[torch.randperm(len(engram.table))])
            rows["Control: engram with its rows shuffled"] = row(sum(p.numel() for p in small), size)
            for h in handles:
                h.remove()
        results["engram"] = rows
        print(f"  engram: {rows}", flush=True)
    save(dest, record, "# The swarm bus and the N-gram memory inside a real LLM\n\n" + report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    begin = time.time()
    main()
    print(f"Total {time.time() - begin:.0f}s")
