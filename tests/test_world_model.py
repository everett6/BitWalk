import ast
import json
import random
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_world_model as bench  # noqa: E402
import worlds  # noqa: E402
from meanings import solution  # noqa: E402
from worlds import COLUMNS, WORLDS, draw_task, tasks  # noqa: E402

from bitwalk import BitWalkWorldModel, LearnedBitWalkFSQ  # noqa: E402
from bitwalk.thinking_core import State  # noqa: E402
from bitwalk.verifiers import backend  # noqa: E402
from bitwalk.world_model import Outcome  # noqa: E402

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
    assert got == list(map(world.after, lists, ops))
    assert world.run([(1, 2), (999, 1)], [("drop", 0), ("+", 1)]) == [None, None]


@sandboxed
def test_a_broken_executor_is_noticed(monkeypatch):
    monkeypatch.setattr(worlds, "by_tensor", lambda lists, ops: [a[::-1] for a in lists])
    with pytest.raises(RuntimeError, match="disagree"):
        WORLDS["lists"].run([(3, 1, 2)], [("sort", 0)])


def every(world) -> list:
    return [(k, n) for k in world.kinds for n in world.numbers[k]]


def test_every_equation_step_keeps_the_solution():
    rng, world, seen = random.Random(1), WORLDS["equations"], set()
    solve = lambda m: sympy.solve(sympy.Eq(*map(sympy.sympify, world.text(m).split("="))))  # noqa: E731
    for _ in range(60):
        task = world.task(rng, rng.randint(1, 4))
        assert world.run(task.states[:-1], task.operations) == task.states[1:] and world.solved(task, task.states[-1])
        assert not world.solved(task, ((), task.states[-1][1] + 1))
        m = task.states[0]
        for o in rng.sample(every(world), 60) + [("expand", 0), ("factor", 0)]:
            if made := world.after(m, o):
                seen.add(o[0])
                assert world.key(made) == world.key(m) and (rng.random() > 0.1 or solve(made) == solve(m))
    assert seen == set(world.kinds)


def test_equations_expand_factor_and_refuse():
    world, m = WORLDS["equations"], ((("+", 5), ("*", 3)), 51)  # 3*(x + 5) = 51
    wide = ((("*", 3), ("+", 15)), 51)
    assert world.after(m, ("expand", 0)) == wide and world.after(wide, ("factor", 0)) == m
    assert world.after(m, ("/", 3)) == ((("+", 5),), 17) and world.after(m, ("/", 2)) is None and world.after(m, ("factor", 0)) is None
    assert world.after(wide, ("-", 3)) == ((("*", 3), ("+", 12)), 48) and world.after(wide, ("r-", 60)) == ((("*", 3), ("r-", 45)), 9)


def search(world, m, left: int) -> bool:
    edge = {m}
    for _ in range(left):
        if any(not a[0] for a in edge):
            return True
        edge = {b for a in edge for o in every(world) if (b := world.after(a, o))}
    return any(not a[0] for a in edge)


def test_what_is_reachable_agrees_with_a_full_search():
    rng, world = random.Random(3), WORLDS["equations"]
    states = [world.task(rng, rng.randint(1, 3)).states[0] for _ in range(12)]
    assert all(world.reachable(None, m, left, None) == search(world, m, left) for m in states for left in (0, 1, 2))
    lists, start = WORLDS["lists"], (3, 1, 2)
    task = worlds.Task([start, (4, 2, 3), (3, 2, 4)], [("+", 1), ("reverse", 0)], 2)
    assert lists.reachable(task, (2, 1, 3), 1, None) and lists.reachable(task, start, 2, None)  # reversing first is as good
    assert not lists.reachable(task, start, 1, None) and not lists.reachable(task, (1, 2), 2, None)


@pytest.mark.parametrize("name", WORLDS)
def test_training_never_touches_a_state_of_a_test_task(name):
    world, rng = WORLDS[name], random.Random(2)
    held = worlds.reserve(world, [t for c in COLUMNS for t in tasks(world, c, 40)])
    seen = [draw_task(world, rng, "train", held) for _ in range(1000)]
    assert not held & {world.key(s) for t in seen for s in t.states}
    assert not any(worlds.kept_out(p) for t in seen for p in world.patterns(t))
    if name == "lists":  # what training tries besides the written steps is checked against the same set
        assert all(world.hidden(k, held) for k in held)
    assert {t.budget - world.spare for t in tasks(world, "deep", 60)} == {4, 5}


def test_equations_with_the_same_solution_stay_together():
    key = WORLDS["equations"].key
    assert key(((("+", 5),), 17)) == key(((("*", 2), ("+", 10)), 34)) == key(((), 12)) == 12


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
    left = torch.tensor([2, 2])
    kinds, numbers = m.candidates(v, told, left, 8)
    assert m.allowed[kinds, numbers].all()
    assert m.propose(v, told, left).exp().sum((1, 2)).allclose(torch.ones(2))
    # The agent that acts hears the other one only; its own state does not come back as a message.
    assert m.message(encode(["x", "y"]).v, goal).allclose(told)


@pytest.mark.parametrize("snap", [True, False])
def test_every_part_learns_and_the_targets_do_not(snap):
    m, states = model("lists", snap=snap), [encode([f"{k}{i}" for i in range(4)]) for k in range(3)]
    states = [State(s.v.requires_grad_(), s.codes, s.bits.requires_grad_(), s.logits) for s in states]
    kinds, numbers = torch.tensor([[0, 1]] * 4), torch.tensor([[3, 2]] * 4)
    asked = []
    yes = torch.tensor([True, False, True, False])
    judge = lambda k, a, b: asked.append((k, a, b)) or Outcome(encode([f"{k}?{i}" for i in range(4)]), yes, yes, yes)  # noqa: E731
    parts = m.loss(states, kinds, numbers, torch.tensor([2, 1, 2, 1]), torch.tensor([2, 1, 2, 1]), judge, encode(list("abcd")).v)
    assert [k for k, *_ in asked] == [0, 1] and all(m.allowed[a, b].all() for _, a, b in asked)
    sum(parts.values()).backward()
    for part in (m.core.layers[0].mlp[1], m.kind, m.digits, m.choose[0], m.value.net[0], m.bus.to_lane, m.left):
        assert part.weight.grad.isfinite().all() and part.weight.grad.abs().sum() > 0
    assert all(s.v.grad is None and s.bits.grad is None for s in states)


def losses(outcome: Outcome) -> dict:
    """The loss of four one-step tasks whose other operation has this outcome; everything random is the same each time."""
    m = model("lists")
    torch.manual_seed(1)
    ones = torch.ones(4, dtype=torch.long)
    parts = m.loss([encode(list("abcd")), encode(list("efgh"))], ones[:, None] * 0, ones[:, None], ones, ones, lambda *_: outcome, encode(list("wxyz")).v)
    return {k: v.item() for k, v in parts.items()}


def test_nothing_about_a_held_out_state_reaches_the_loss():
    yes, none = torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)
    row = lambda i: torch.arange(4) == i  # noqa: E731
    base = Outcome(encode(list("ijkl")), yes, ~row(2), none)  # task 2's result is held out
    assert losses(base._replace(reachable=row(2))) == losses(base)
    assert losses(base._replace(state=encode(list("ij?l")))) == losses(base)
    # The same changes do matter for a result that training may use ...
    assert losses(base._replace(reachable=row(1)))["value"] != losses(base)["value"]
    assert losses(base._replace(state=encode(list("i?kl"))))["predict"] != losses(base)["predict"]
    # ... and an impossible operation is a bad choice, not a held-out one, whatever the other two answers say.
    impossible = Outcome(base.state, ~row(1), yes, none)
    assert losses(impossible) == losses(impossible._replace(permitted=~row(1))) == losses(impossible._replace(reachable=row(1)))
    assert losses(impossible)["value"] != losses(base)["value"]


def test_training_never_asks_about_a_held_out_state(monkeypatch):
    world, asked = WORLDS["lists"], []
    held = worlds.reserve(world, [t for c in COLUMNS for t in tasks(world, c, 200)])
    real = type(world).reachable
    monkeypatch.setattr(type(world), "reachable", lambda self, task, state, left, reserved: asked.append(state) or real(self, task, state, left, reserved))
    bench.train("x", world, encode, model("lists"), bench.CORES["int64"], 3, 64, 0, held)
    assert len(asked) > 50 and not any(world.hidden(a, held) for a in asked)


def test_a_way_through_a_held_out_state_does_not_count():
    world, start, middle, goal = WORLDS["lists"], (4, 3, 12), (8, 7, 16), (8, 15, 31)  # + 4, then the running sum: the only way
    task, held = worlds.Task([start, middle, goal], [("+", 4), ("sums", 0)], 2), frozenset({world.key(middle)})
    assert not any(world.hidden(s, frozenset()) for s in task.states)
    assert world.reachable(task, start, 2, None) and world.reachable(task, start, 2, frozenset())
    assert not world.reachable(task, start, 2, held) and not world.reachable(task, middle, 1, held)
    # Two ways, through (35, 5, 10) and through (1, 2): with one held out the other still counts.
    start, one, two, goal = (7, 1, 2), (35, 5, 10), (1, 2), (5, 10)
    task = worlds.Task([start, one, goal], [("*", 5), ("drop", 0)], 2)
    assert all(world.reachable(task, start, 2, frozenset({world.key(m)})) for m in (one, two))
    assert not world.reachable(task, start, 2, frozenset(map(world.key, (one, two))))


def test_training_searches_only_permitted_states(monkeypatch):
    """The label that training really uses after dropping the 9: from (4, 3, 12) the only way on is held out."""
    world, labels = WORLDS["lists"], []
    start, middle, goal = (4, 3, 12), (8, 7, 16), (8, 15, 31)
    before = (9, *start)
    held = frozenset({world.key(middle)})
    task = worlds.Task([before, goal], [("drop", 0)], 3)
    m = model("lists")
    monkeypatch.setattr(m, "candidates", lambda v, message, left, width: (torch.full((len(v), width), world.kinds.index("drop")), torch.zeros(len(v), width, dtype=torch.long)))
    monkeypatch.setattr(m, "loss", lambda states, kinds, numbers, steps, budget, run, goal, blind: labels.append(run(0, kinds[:, 0], numbers[:, 0])) or {"x": m.kind.weight.sum()})
    for reserved in (frozenset(), held):
        bench.train("x", world, encode, m, bench.CORES["int64"], 1, 1, 0, reserved, fixed=[task])
    assert [(x.valid.item(), x.permitted.item(), x.reachable.item()) for x in labels] == [(True, True, reachable) for reachable in (True, False)]
    assert world.after(before, ("drop", 0)) == start and not world.hidden(before, held)


def test_equation_labels_never_need_a_held_out_state():
    world, rng = WORLDS["equations"], random.Random(4)
    for _ in range(300):
        task = draw_task(world, rng, "train")
        for k, state in enumerate(task.states[:-1]):
            for o in rng.sample(every(world), 20):
                made, left = world.after(state, o), task.budget - k - 1
                if made and not world.hidden(made, frozenset()) and world.reachable(task, made, left, frozenset()):
                    assert len(made[0]) <= left and not any(worlds.kept_out(tuple(op for op, _ in made[0][:i])) for i in range(len(made[0]) + 1))


class Listener(BitWalkWorldModel):
    """Notes how many steps are left whenever a state is judged or continued."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.judged, self.continued = [], []

    def promising(self, v, message, left):
        self.judged.append(left.tolist())
        return super().promising(v, message, left)

    def propose(self, v, message, left):
        self.continued.append(left.tolist())
        return super().propose(v, message, left)


def listener() -> Listener:
    torch.manual_seed(0)
    return Listener(torch.randn(50, 32), bench.allowed(WORLDS["lists"]), registers=2, d=64, layers=2, hidden=64)


def test_every_successor_is_judged_with_the_steps_really_left():
    v, two = encode(["a", "b"]).v, torch.tensor([3, 1])
    m = listener()
    m.plan(v, m.message(v, None), two, two, width=2)  # the second task has a single step, so only its first level counts
    assert [x[0] for x in m.judged] == [2, 1, 0] and m.judged[0][2:] == [0, 0]
    assert [x[0] for x in m.continued] == [3, 2, 1] and m.continued[0][1] == 1
    with pytest.raises(ValueError, match="depth"):
        m.plan(v, m.message(v, None), two, two + 1)
    yes, one = torch.ones(2, dtype=torch.bool), torch.ones(2, 1, dtype=torch.long)
    m = listener()
    m.loss([encode(["a", "b"]), encode(["c", "d"])], one * 0, one, one[:, 0], two, lambda *_: Outcome(encode(["e", "f"]), yes, yes, yes))
    assert m.judged == [[2, 0], [2, 0]] and m.continued[0] == [3, 1]


@sandboxed
@pytest.mark.parametrize("mode", bench.MODES)
def test_the_last_operation_is_judged_with_zero_steps_left(mode):
    world, m = WORLDS["lists"], listener()
    rows = [worlds.Task([(3, 1, 2), (1, 2, 3)], [("sort", 0)], 1), worlds.Task([(5, 4, 6), (6, 4, 5)], [("reverse", 0)], 1)]
    result = bench.play(world, encode, m, rows, mode)
    assert m.judged and all(x == 0 for row in m.judged for x in row) and all(x == 1 for row in m.continued for x in row)
    assert result["runs"] == [4 if mode == "run all" else 1] * 2


def test_with_zero_steps_left_only_the_goal_is_good():
    equations, lists = WORLDS["equations"], WORLDS["lists"]
    assert equations.reachable(None, ((), 6), 0, None) and not equations.reachable(None, ((("*", 2),), 12), 0, None)
    task = worlds.Task([(3, 1), (1, 3)], [("sort", 0)], 1)
    assert lists.reachable(task, (1, 3), 0, None) and not lists.reachable(task, (3, 1), 0, None)


# ---------------------------------------------------------------- the loop


class Fake(BitWalkWorldModel):
    """Knows the rules of the equations. Its first choice always wastes a step; ``good`` says whether its predictions are right."""

    def __init__(self, rows, good: bool, blind_after: int = 9):
        torch.nn.Module.__init__(self)
        self.world, self.good, self.blind_after = WORLDS["equations"], good, blind_after
        self.state = {}
        for t in rows:
            for s in t.states:
                self.code(s)

    key = staticmethod(lambda v: zlib.crc32((v * 1000).round().int().numpy().tobytes()))

    def code(self, state) -> str:
        text = self.world.text(state) if state else "nonsense"
        self.state[self.key(encode([text]).v[0])] = state
        return text

    def message(self, v, goal):
        return v.flatten(1) * 0

    def candidates(self, v, message, left, width):
        out = []
        for x in v:
            m = self.state.get(self.key(x))
            op, n = m[0][-1] if m and m[0] else ("+", 1)
            out.append([("expand" if op in "*/" else "factor", 0), (self.world.undo[op], n)])
        return tuple(torch.tensor([[f(o) for o in row] for row in out]) for f in (lambda o: self.world.kinds.index(o[0]), lambda o: o[1]))

    def predict(self, v, kinds, numbers):
        made = [(m := self.state.get(self.key(x))) and self.world.after(m, (self.world.kinds[k], n)) for x, k, n in zip(v, kinds.tolist(), numbers.tolist())]
        return encode([self.code(m if self.good else None) for m in made])

    def promising(self, v, message, left):
        """Sees a mistake only when fewer than ``blind_after`` steps are left."""
        states = [self.state.get(self.key(x)) or (((),) * 9, 0) for x in v]
        return torch.tensor([9.0 if len(s[0]) <= n or n >= self.blind_after else -9.0 for s, n in zip(states, left.tolist())])


def test_a_perfect_predictor_solves_everything_and_a_wrong_one_is_always_caught(monkeypatch):
    world = WORLDS["equations"]
    monkeypatch.setattr(type(world), "spare", 0)
    rows = [t._replace(budget=len(t.states[0][0])) for c in ("new", "deep") for t in tasks(world, c, 25)]
    steps = sum(t.budget for t in rows)
    for mode in ("imagine", "plan"):
        ahead = bench.play(world, encode, Fake(rows, True), rows, mode, width=2)
        assert all(ahead["solved"]) and sum(ahead["runs"]) == steps == ahead["steps"] and ahead["wrong"] == 0
    assert not any(bench.play(world, encode, Fake(rows, True), rows, "alone", width=2)["solved"])
    everything = bench.play(world, encode, Fake(rows, False), rows, "run all", width=2)  # judges real results, so bad predictions do not matter ...
    assert all(everything["solved"]) and sum(everything["runs"]) == 2 * steps
    assert everything["wrong"] == everything["steps"] == steps  # ... but every single one is noticed
    seen = bench.imagine(world, encode, Fake(rows, True), rows, lambda v: [""] * len(v), bench.CORES["int64"])
    assert set(seen) >= {1, 2, 3, 4, 5} and not any(map(any, seen.values()))


def test_several_steps_ahead_see_what_one_step_misses(monkeypatch):
    """3*(x + 5) = 51 in two steps: expanding first looks fine until the step after it."""
    world = WORLDS["equations"]
    monkeypatch.setattr(type(world), "spare", 0)
    m = ((("+", 5), ("*", 3)), 51)
    rows = [worlds.Task([m, ((("+", 5),), 17), ((), 12)], [("/", 3), ("-", 5)], 2)]
    solved = {mode: bench.play(world, encode, Fake(rows, True, blind_after=1), rows, mode, width=2)["solved"] for mode in ("imagine", "plan")}
    assert solved == {"imagine": [False], "plan": [True]}


def test_written_operations_are_read_strictly():
    world = WORLDS["equations"]
    assert bench.written(world, "- 5; / 2") == [("-", 5), ("/", 2)]
    assert all(bench.written(world, t) is None for t in ("", "- 5;", "/ 1", "sort 0", "- 5 / 2", "expand 1", "- 500"))
    task = worlds.Task([((("*", 2), ("+", 5)), 17), ((("*", 2),), 12), ((), 6)], [("-", 5), ("/", 2)], 3)
    assert bench.follow(world, [task] * 3, [task.operations, task.operations[:1], None])["solved"] == [True, False, False]


def test_it_learns_tasks_by_heart():
    """Only that every part can learn. It says nothing about which way of choosing is better."""
    torch.manual_seed(5)
    world, rng, m = WORLDS["lists"], random.Random(5), model("lists")
    rows = [draw_task(world, rng, "train") for _ in range(8)]
    bench.train("by heart", world, encode, m, bench.CORES["int64"], 400, 8, 5, frozenset(), fixed=rows)
    m.eval()
    assert all(sum(bench.play(world, encode, m, rows, mode)["solved"]) >= 7 for mode in bench.MODES)


def test_the_report_needs_three_clear_seeds():
    def result(alone, ahead, far):
        part = lambda x: {c: {"solved": x, "runs": [1] * 100, "wrong": 0, "steps": 100} for c in COLUMNS}  # noqa: E731
        return {"play": {"alone": part(alone), "imagine": part(ahead), "plan": part(far)}, "imagine": {c: {"1": [True]} for c in COLUMNS}}

    low, high = [True] * 40 + [False] * 60, [True] * 90 + [False] * 10
    for last, words in ((high, "one step helps"), (low, "one step is not shown to help")):
        results = {f"equations | int64 | {s}": result(low, x, x) for s, x in enumerate((high, high, last))}
        text = bench.report({"args": {"seeds": 3, "n_eval": 100, "steps": 1, "batch": 1}, "results": results, "parameters": 1, "solutions": 9})
        assert "it solved 150 of the 180 tasks that the other way failed and failed 0 of the 120" in text and words in text and "instead of one is not shown to help" in text and "| int64 | 2 | most promising of 4 imagined results |" in text


@sandboxed
def test_main_keeps_every_test_state_out_of_every_training(monkeypatch, tmp_path):
    """The real ``main`` and the real ``train``; only the LLM and its codecs are stand-ins."""
    n, seeds = 150, 2
    held = {w: worlds.reserve(world, [t for c in COLUMNS for t in tasks(world, c, n)]) for w, world in WORLDS.items()}
    trainings, texts = [], []
    now = {"world": None}

    class Stub:
        lab = SimpleNamespace(embed=SimpleNamespace(weight=torch.randn(50, 32)))
        arms = {k: SimpleNamespace(registers=2) for k in ("equations", "equations free", "lists")}

        def __init__(self, *_):
            pass

        def train_lists(self, steps, batch, balance, reserved):
            trainings.append(("lists codec", "lists", reserved))
            return SimpleNamespace(state_dict=dict), []

        def train_text(self, name, steps, batch, reserved):
            trainings.append((f"{name} text", name, reserved))
            return [{"seconds": 0}]

        def encoder(self, codec):
            return lambda x: (texts.extend((now["world"], t) for t in x) if now["world"] else None) or encode(x)

        def reader(self, name, codec):
            known = [world.text(t.states[0]) for world in [WORLDS["lists"]] for t in tasks(world, "new", n)]
            return lambda v: known if len(v) == n else [""] * len(v)

        use = lambda self, name: None  # noqa: E731
        lora = dict
        load = lambda self, name, file: None  # noqa: E731
        write = lambda self, tag, soft, asked: [""] * len(asked)  # noqa: E731
        ask = lambda self, world, rows: [""] * len(rows)  # noqa: E731

    real = bench.train

    def train(key, world, encode, model, core, steps, batch, seed, reserved):
        now["world"] = key.split(" | ")[0]
        trainings.append((key, now["world"], reserved))
        try:
            return real(key, world, encode, model, core, steps, batch, seed, reserved)
        finally:
            now["world"] = None

    small = lambda *args, **kw: BitWalkWorldModel(*args, d=64, layers=1, hidden=64, **kw)  # noqa: E731
    checks = tmp_path / "checks.json"
    checks.write_text(json.dumps({"gate": {"passed": True, "registers": 2, "file": "arm1.pt"}}))
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "Setup", Stub)
    monkeypatch.setattr(bench, "BitWalkWorldModel", small)
    monkeypatch.setattr(bench, "train", train)
    argv = ["x", "--checks", str(checks), "--out", str(tmp_path / "out"), "--n_eval", str(n), "--steps", "4", "--batch", "64", "--seeds", str(seeds)]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()

    expected = {f"{w} | {c} | {s}" for w in WORLDS for c in bench.cores(w) for s in range(seeds)} | {"lists codec", "lists text", "equations text"}
    assert {name for name, *_ in trainings} == expected and len(trainings) == len(expected)
    assert all(reserved == held[w] for _, w, reserved in trainings)
    shown = {w: {WORLDS[w].key(ast.literal_eval(t)) if w == "lists" else solution(t) for v, t in texts if v == w} for w in WORLDS}
    assert len(shown["lists"]) > 300 and len(shown["equations"]) > 10
    assert not any(shown[w] & held[w] for w in WORLDS)
