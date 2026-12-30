import random
import sys
import zlib
from pathlib import Path

import pytest
import sympy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_world_model as bench  # noqa: E402
import worlds  # noqa: E402
from worlds import COLUMNS, WORLDS, draw_task, tasks  # noqa: E402

from bitwalk import BitWalkWorldModel, LearnedBitWalkFSQ  # noqa: E402
from bitwalk.thinking_core import State  # noqa: E402
from bitwalk.verifiers import backend  # noqa: E402

sandboxed = pytest.mark.skipif(backend() is None, reason="needs bubblewrap or Docker")
FSQ = LearnedBitWalkFSQ(8)


def encode(texts: list[str]) -> State:
    """Stands in for the codec: every text has two fixed random codes."""
    codes = torch.tensor([[[random.Random(f"{t}{i}").getrandbits(63) for i in range(2)]] for t in texts])
    bits = FSQ.unpack(codes)
    return State(FSQ.codec.encode(codes), codes, bits, 8 * bits - 4)


def model(world="equations", **kw) -> BitWalkWorldModel:
    torch.manual_seed(0)
    return BitWalkWorldModel(torch.randn(50, 32), bench.allowed(WORLDS[world]), registers=2, d=64, layers=2, hidden=256, **kw)


# ---------------------------------------------------------------- worlds


@sandboxed
def test_python_and_tensors_agree_on_random_operations():
    rng, world = random.Random(0), WORLDS["lists"]
    lists = [tuple(rng.randint(0, 200) for _ in range(rng.randint(2, 6))) for _ in range(1000)]
    ops = [(k, rng.choice(world.numbers[k])) for k in rng.choices(world.kinds, k=1000)]
    got = world.run(lists, ops)  # raises if the two differ
    assert got == [a if world.allowed(a) else None for a in map(worlds.plain, lists, ops)]
    assert world.run([(1, 2), (999, 1)], [("drop", 0), ("+", 1)]) == [None, None]


@sandboxed
def test_a_broken_executor_is_noticed(monkeypatch):
    monkeypatch.setattr(worlds, "by_tensor", lambda lists, ops: [a[::-1] for a in lists])
    with pytest.raises(RuntimeError, match="disagree"):
        WORLDS["lists"].run([(3, 1, 2)], [("sort", 0)])


def test_equation_steps_keep_the_solution_and_wrong_ones_are_refused():
    rng, world = random.Random(1), WORLDS["equations"]
    solve = lambda m: sympy.solve(sympy.Eq(*map(sympy.sympify, world.text(m).split("="))))  # noqa: E731
    for _ in range(40):
        task = world.task(rng, rng.randint(1, 5))
        assert world.run(task.states[:-1], task.operations) == task.states[1:]
        assert len({tuple(solve(m)) for m in task.states}) == 1 and world.solved(task, task.states[-1])
        kind, n = task.operations[0]
        assert world.run([task.states[0]] * 2 + [task.states[-1]], [(kind, n + 1), ("+" if kind != "+" else "-", n), (kind, n)]) == [None] * 3
        assert not world.solved(task, ((), task.states[-1][1] + 1))


@pytest.mark.parametrize("name", WORLDS)
def test_training_never_passes_through_a_test_task(name):
    world, rng = WORLDS[name], random.Random(2)
    key = (lambda t: world.key(t.states[0])) if name == "equations" else (lambda t: tuple(sorted(t.states[0])))
    starts = {key(t) for c in COLUMNS for t in tasks(world, c, 40)}
    seen = [draw_task(world, rng, "train") for _ in range(1000)]
    assert not starts & {key(worlds.Task([s], [])) for t in seen for s in t.states[:-1]}
    assert not any(worlds.kept_out(tuple(k for k, _ in t.operations)) for t in seen)
    assert {len(t.operations) for t in tasks(world, "deep", 60)} == {4, 5}


# ---------------------------------------------------------------- model


def test_the_next_state_is_int64_and_depends_on_the_operation():
    m, v = model(), encode(["a"] * 3).v
    made = m.predict(v, torch.tensor([0, 1, 0]), torch.tensor([5, 5, 6]))
    assert made.codes.dtype == torch.int64 and made.codes.shape == (3, 1, 2) and len({tuple(c) for c in made.codes[:, 0].tolist()}) == 3
    blind = m.predict(v, None).codes
    assert (blind == blind[:1]).all()


def test_candidates_are_allowed_operations_and_silence_hides_the_goal():
    m, v, goal = model("lists"), encode(["a", "a"]).v, encode(["b", "c"]).v
    told, silent = m.message(v, goal), m.message(v, None)
    assert not torch.allclose(told[0], told[1]) and (silent == 0).all()
    kinds, numbers = m.candidates(v, told, 8)
    assert m.allowed[kinds, numbers].all()
    assert m.propose(v, told).exp().sum((1, 2)).allclose(torch.ones(2))
    # The agent that acts hears the other one only; its own state does not come back as a message.
    assert m.message(encode(["x", "y"]).v, goal).allclose(told)


@pytest.mark.parametrize("snap", [True, False])
def test_every_part_learns_and_the_targets_do_not(snap):
    m, states = model("lists", snap=snap), [encode([f"{k}{i}" for i in range(4)]) for k in range(3)]
    states = [State(s.v.requires_grad_(), s.codes, s.bits.requires_grad_(), s.logits) for s in states]
    kinds, numbers = torch.tensor([[0, 1]] * 4), torch.tensor([[3, 2]] * 4)
    parts = m.loss(states, kinds, numbers, torch.tensor([2, 1, 2, 1]), encode(list("abcd")).v)
    sum(parts.values()).backward()
    for part in (m.core.layers[0].mlp[1], m.kind, m.digits, m.choose[0], m.value.net[0], m.bus.to_lane):
        assert part.weight.grad.isfinite().all() and part.weight.grad.abs().sum() > 0
    assert all(s.v.grad is None and s.bits.grad is None for s in states)


# ---------------------------------------------------------------- the loop


class Fake:
    """Knows every task. ``good`` says whether its predictions are right; its first choice is always the wrong one."""

    def __init__(self, world, rows, good: bool):
        self.world, self.good, self.next = world, good, {}
        for t in rows:
            for a, op, b in zip(t.states, t.operations, t.states[1:]):
                self.next[self.key(encode([world.text(a)]).v[0])] = op, world.text(b)
        self.right = {self.key(encode([b]).v[0]) for _, b in self.next.values()}

    key = staticmethod(lambda v: zlib.crc32((v * 1000).round().int().numpy().tobytes()))

    def message(self, v, goal):
        return v.flatten(1)

    def candidates(self, v, message, width):
        ops = [self.next[self.key(x)][0] for x in v]
        kinds, numbers = torch.tensor([self.world.kinds.index(k) for k, _ in ops]), torch.tensor([n for _, n in ops])
        other = torch.tensor([next(i for i, k in enumerate(self.world.kinds) if i != j) for j in kinds.tolist()])
        return torch.stack([other, kinds], 1), torch.stack([torch.tensor([min(self.world.numbers[self.world.kinds[i]]) for i in other]), numbers], 1)

    def predict(self, v, kinds, numbers):
        texts = []
        for x, k, n in zip(v, kinds.tolist(), numbers.tolist()):
            op, after = self.next[self.key(x)]
            texts.append(after if self.good and op == (self.world.kinds[k], n) else "nonsense")
        return encode(texts)

    def promising(self, v, message):
        return torch.tensor([1.0 if self.key(x) in self.right else 0.0 for x in v])


def test_a_perfect_predictor_solves_everything_and_a_wrong_one_is_always_caught():
    world = WORLDS["equations"]
    rows = tasks(world, "new", 25) + tasks(world, "deep", 25)
    good, bad = Fake(world, rows, True), Fake(world, rows, False)
    steps = sum(len(t.operations) for t in rows)
    ahead = bench.play(world, encode, good, rows, "imagine", width=2)
    assert all(ahead["solved"]) and sum(ahead["runs"]) == steps == ahead["steps"] and ahead["wrong"] == 0
    assert not any(bench.play(world, encode, good, rows, "alone", width=2)["solved"])
    everything = bench.play(world, encode, bad, rows, "run all", width=2)  # judges real results, so bad predictions do not matter ...
    assert all(everything["solved"]) and sum(everything["runs"]) == 2 * steps
    assert everything["wrong"] == everything["steps"] == steps  # ... but every single one is noticed
    seen = bench.imagine(world, encode, good, rows, lambda v: [""] * len(v), bench.CORES["int64"])
    assert set(seen) == {1, 2, 3, 4, 5} and not any(map(any, seen.values()))


def test_written_operations_are_read_strictly():
    world = WORLDS["equations"]
    assert bench.written(world, "- 5; / 2") == [("-", 5), ("/", 2)]
    assert all(bench.written(world, t) is None for t in ("", "- 5;", "/ 1", "sort 0", "- 5 / 2", "- 500"))
    task = next(t for t in tasks(world, "new", 20) if len(t.operations) == 2)
    assert bench.follow(world, [task] * 3, [task.operations, task.operations[:1], None])["solved"] == [True, False, False]


def test_it_learns_tasks_by_heart():
    torch.manual_seed(0)
    world, rng, m = WORLDS["equations"], random.Random(5), model()
    rows = [draw_task(world, rng, "train") for _ in range(8)]
    bench.train("by heart", world, encode, m, bench.CORES["int64"], 250, 8, 0, fixed=rows)
    m.eval()
    assert bench.share(bench.play(world, encode, m, rows, "imagine")["solved"]) >= 0.8


def test_the_report_needs_three_clear_seeds():
    def result(alone, ahead):
        part = lambda x: {c: {"solved": x, "runs": [1] * 100, "wrong": 0, "steps": 100} for c in COLUMNS}  # noqa: E731
        return {"play": {"alone": part(alone), "imagine": part(ahead)}, "imagine": {c: {"1": [True]} for c in COLUMNS}}

    low, high = [True] * 40 + [False] * 60, [True] * 90 + [False] * 10
    for last, words in ((high, "helps"), (low, "not shown to help")):
        results = {f"equations | int64 | {s}": result(low, x) for s, x in enumerate((high, high, last))}
        text = bench.report({"args": {"seeds": 3, "n_eval": 100, "steps": 1, "batch": 1}, "results": results, "parameters": 1})
        assert words in text and "| int64 | 2 | most promising of 4 imagined results |" in text
