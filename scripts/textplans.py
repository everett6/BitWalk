"""BitWalk for ordinary text tasks, next to the same model fine-tuned without a plan (maths, kernels and writing).

Training answers are cut into steps, and k-means on the LLM's own step embeddings gives each step one of four types.
BitWalk learns to write answers from that packed plan; a proposer learns to guess the plan from the prompt.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import torch
from common import answer_loss, collate, decode, encode, fit, replace, timed

from bitwalk import (
    BitWalkSoftTokenBridge,
    LatentBitWalkGRUProposer,
    RoPEBitWalkCodec,
    forced_latent_alignment_step,
)
from bitwalk.ppnl import pad

T = 32
TAIL = "<|im_end|>\n<|im_start|>assistant\n"


class TextPlans:
    """``train`` and ``test`` are (prompt, answer) pairs; ``head`` goes before every prompt."""

    def __init__(self, tok, model, head: str, train: list, test: list, split: Callable, seed: int = 0):
        from sklearn.cluster import KMeans

        self.tok, self.model, self.head, self.train, self.test, self.split = tok, model, head, train, test, split
        self.tail, self.seed, self.rng, self.logs = encode(tok, [TAIL])[0], seed, random.Random(seed), {}
        # Step types come from training answers only; test answers are used for the "plan from the answer key" control.
        vectors, counts = self.step_vectors(train)
        self.centre, self.scale = vectors.mean(0), vectors.std(0)
        scaled = ((vectors - self.centre) / self.scale).cpu().numpy()
        self.kmeans = KMeans(4, n_init=4, random_state=seed).fit(scaled)
        print("  steps per type:", Counter(self.kmeans.labels_.tolist()), flush=True)
        self.train_plans = self.plans_of(vectors, counts)
        self.true_plans = self.plans_of(*self.step_vectors(test))
        context, test_context = self.embed(self.ask(train)), self.embed(self.ask(test))
        mean, std = context.mean(0), context.std(0)
        self.context, self.test_context = (context - mean) / std, (test_context - mean) / std
        self.codec = RoPEBitWalkCodec(d=256, steps=T).to("cuda")
        self.bridge = BitWalkSoftTokenBridge(256, model.get_input_embeddings().weight).to("cuda")
        self.policy = LatentBitWalkGRUProposer(T, 512, self.context.shape[1]).to("cuda")

    def ask(self, rows: list) -> list[list[int]]:
        return [i + self.tail for i in encode(self.tok, [self.head + p for p, _ in rows])]

    @torch.no_grad()
    def embed(self, ids: list[list[int]]) -> torch.Tensor:
        """Mean last hidden state of the untouched model."""
        out = []
        with self.model.disable_adapter():
            for i in range(0, len(ids), 64):
                x, _, mask = collate(ids[i : i + 64], [[]] * len(ids[i : i + 64]), self.tok.eos_token_id)
                h = self.model.get_base_model().model(input_ids=x, attention_mask=mask).last_hidden_state.float()
                out.append((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))
        return torch.cat(out)

    def step_vectors(self, rows: list) -> tuple[torch.Tensor, list[int]]:
        steps = [self.split(a) for _, a in rows]
        return self.embed(encode(self.tok, [s for part in steps for s in part])), [len(s) for s in steps]

    def plans_of(self, vectors: torch.Tensor, counts: list[int]) -> torch.Tensor:
        kinds = iter(self.kmeans.predict(((vectors - self.centre) / self.scale).cpu().numpy()).tolist())
        return torch.tensor([pad([next(kinds) for _ in range(n)], T) for n in counts], device="cuda")

    def fit(self, steps: int, policy_steps: int, saved: Path, micro: dict[str, int]) -> None:
        """Trains the proposer, the plain fine-tune and BitWalk, 16 examples per step for the last two.

        A finished training with the same settings and data is loaded instead.
        """
        kept, asked = saved / "trained.pt", {"steps": steps, "policy_steps": policy_steps, "micro": micro, "seed": self.seed}
        parts = {"bridge": self.bridge, "policy": self.policy}
        lora = {k: p for k, p in self.model.named_parameters() if ".tuned." in k or ".latent." in k}
        old = torch.load(kept, weights_only=True) if kept.exists() else {}
        if old.get("asked") == asked and self.same_plans(old["plans"]):
            for k, p in lora.items():
                p.data.copy_(old["lora"][k])
            for k, part in parts.items():
                part.load_state_dict(old[k])
            self.logs = old["logs"]
            print(f"  using the weights in {saved}", flush=True)
        else:
            self._train(steps, policy_steps, micro)
            saved.mkdir(parents=True, exist_ok=True)
            state = {"asked": asked, "plans": self.train_plans, "lora": lora, "logs": self.logs}
            replace(kept, lambda p: torch.save(state | {k: part.state_dict() for k, part in parts.items()}, p))
        self.policy.eval()
        self.model.eval()

    def same_plans(self, old: torch.Tensor) -> bool:
        """The weights only fit these four step types. A GPU may round one step of many to another type, so not every one must match."""
        return old.shape == self.train_plans.shape and (old == self.train_plans).float().mean().item() > 0.99

    def _train(self, steps: int, policy_steps: int, micro: dict[str, int]) -> None:
        def policy_loss(_: int):
            pick = torch.randint(len(self.train), (512,), device="cuda")
            return -self.policy(512, self.context[pick], self.train_plans[pick])[1].mean() / T

        groups = [{"params": self.policy.parameters(), "lr": 3e-4}]
        self.logs["proposer"] = fit("proposer", policy_loss, groups, policy_steps)
        for arm in ("tuned", "latent"):
            self._fit_arm(arm, steps, micro[arm])
        print(f"  peak training VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MB", flush=True)

    def _fit_arm(self, arm: str, steps: int, micro: int) -> None:
        self.model.set_adapter(arm)
        order = []

        def loss(_: int):
            if len(order) < micro:
                order[:] = self.rng.sample(range(len(self.train)), len(self.train))
            pick = [order.pop() for _ in range(micro)]
            rows = [self.train[i] for i in pick]
            ids = self.ask(rows)
            answers = [a + [self.tok.eos_token_id] for a in encode(self.tok, [a for _, a in rows])]
            tensors = collate(ids, answers, self.tok.eos_token_id)
            if arm == "tuned":
                return answer_loss(self.model, *tensors)
            paths = self.codec.pack_int64(self.train_plans[torch.tensor(pick, device="cuda")])
            position = max(map(len, ids)) - len(self.tail)
            return forced_latent_alignment_step(self.model, self.bridge, self.codec, paths, *tensors, position)["loss"]

        groups = [{"params": [q for q in self.model.parameters() if q.requires_grad], "lr": 2e-4}]
        if arm == "latent":
            groups.append({"params": self.bridge.parameters(), "lr": 1e-3})
        self.logs[arm] = fit(arm, loss, groups, steps, accumulate=16 // micro)
        torch.cuda.empty_cache()

    @torch.no_grad()
    def guess(self, n: int = 1) -> torch.Tensor:
        """(prompts, n, T) plans guessed from the prompts alone; for n = 1 the likeliest of 64."""
        size, many = len(self.test), max(n, 64)
        walks, logp, _ = self.policy(size * many, self.test_context.repeat_interleave(many, 0))
        walks, logp = walks.view(size, -1, T), logp.view(size, -1)
        return walks[:, :n] if n > 1 else walks.gather(1, logp.argmax(1)[:, None, None].expand(-1, 1, T))

    def write(
        self, arm: str | None, plans=None, each: int = 1, max_new: int = 512, size: int = 64, heat=None, prompts=None
    ):
        """``each`` answers per test prompt in a row, tokens per prompt and ms per prompt. No arm: the untouched model.

        ``prompts`` replaces the test prompts, one for one.
        """
        self.model.set_adapter(arm or "tuned")
        ids = [x for x in self.ask(prompts or self.test) for _ in range(each)]
        texts, tokens, total = [], 0, 0.0
        for i in range(0, len(ids), size):
            some = None if plans is None else plans.flatten(0, 1)[i : i + size]

            def go():
                soft = None if some is None else self.bridge(self.codec.encode(self.codec.pack_int64(some)))
                return decode(self.tok, self.model, ids[i : i + size], max_new, soft, len(self.tail), 1, heat)

            with nullcontext() if arm else self.model.disable_adapter():
                (part, n), ms = timed(go)
            texts, tokens, total = texts + part, tokens + sum(n), total + ms
        return texts, tokens / len(self.test), total / len(self.test)


def versus(name_a: str, a: list, name_b: str, b: list) -> str:
    """Paired difference of two pass/fail lists with a 95% bootstrap interval."""
    d = torch.tensor(a).float() - torch.tensor(b).float()
    means = d[torch.randint(len(d), (10_000, len(d)))].mean(1).sort().values
    return f"- {name_a} minus {name_b}: {d.mean():+.1%} (95% interval {means[250]:+.1%} to {means[9749]:+.1%})"
