import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from bitwalk.thinking_core import Contrast, BitWalkThinkingCore
from bitwalk.fsq_language import RunningNorm

VOCAB, D = 50, 32


def make(**kw):
    torch.manual_seed(0)
    table = torch.randn(VOCAB, D)
    core = BitWalkThinkingCore(table, d=32, layers=2, heads=4, words=table[:20], tokens=8, **kw)
    n, length = 3, 40
    hidden, mask = torch.randn(n, length, D), torch.ones(n, length)
    mask[1, :7] = 0
    return core, hidden, mask, core.begin(hidden, table[torch.randint(0, VOCAB, (n, length))], mask)


def test_every_thought_is_an_exact_int64():
    core, _, mask, (start, memory) = make()
    for state in core.think(start, memory, mask, 5):
        assert state.codes.dtype == torch.int64 and core.fsq.codec.decode(state.v).equal(state.codes)
        assert core.fsq.pack(core.fsq.unpack(state.codes)).equal(state.codes)


@pytest.mark.parametrize("snap,branches", [(True, 1), (True, 4), (False, 1)])
def test_gradients_reach_every_trained_part(snap, branches):
    core, _, mask, (start, memory) = make(snap=snap, branches=branches)
    state, loss, bits = core.guided(start, memory, mask, torch.randint(0, 20, (3, 4, 8)))
    assert bits.shape[0] == 3 * branches * 4
    (loss + core.decode(state.v[:, 0])[..., 0].sum()).backward()
    idle = {n for n, p in core.named_parameters() if p.grad is None or not p.grad.abs().sum()}
    assert all(n.startswith(("value.", "speaker.")) or (not snap and n.startswith("fsq.encoder")) for n in idle), idle
    assert all(p.grad is None or p.grad.isfinite().all() for p in core.parameters())


def test_step_64_is_the_same_function_as_step_4():
    core, _, mask, (start, memory) = make()
    long = core.think(start, memory, mask, 80)
    assert all(s.v.isfinite().all() for s in long)
    again = core.think(long[39], memory, mask, 40)
    assert all(a.codes.equal(b.codes) for a, b in zip(again, long[40:]))


def test_padding_and_other_paths_change_nothing():
    core, hidden, mask, (start, memory) = make(branches=4)
    other = memory.clone()
    other[1, :7] = 99
    assert core.step(start.v, memory, mask, 4).codes.equal(core.step(start.v, other, mask, 4).codes)
    four = core.step(start.v, memory, mask, 4)
    alone = core.step(four.v[:, 2:3], memory, mask)
    assert torch.allclose(core.step(four.v, memory, mask).v[:, 2:3], alone.v)


def test_the_tree_keeps_only_different_thoughts_and_obeys_the_verifier():
    core, _, mask, (start, memory) = make(branches=8)
    tree = core.think_tree(start, memory, mask, 6, width=4)
    assert tree.codes.shape == (3, 4, 6, 2)
    for codes, alive in zip(tree.codes, tree.alive):
        last = codes[alive][:, -1]
        assert alive.any() and len(last.unique(dim=0)) == len(last)
    with torch.no_grad():
        core.branch.zero_()  # all branches agree, so one path is left
    assert core.think_tree(start, memory, mask, 3).alive.sum(-1).tolist() == [1, 1, 1]
    core, _, mask, (start, memory) = make(branches=8)
    wanted = core.step(start.v, memory, mask, 8).codes[:, 5]
    best = core.think_tree(start, memory, mask, 1, verifier=lambda c: (c == wanted[:, None]).all(-1).float()).codes[:, 0, 0]
    assert best.equal(wanted)


def test_one_llm_pass_in_and_one_out():
    config = Qwen2Config(vocab_size=VOCAB, hidden_size=D, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    torch.manual_seed(0)
    lm = Qwen2ForCausalLM(config).requires_grad_(False)
    calls = []
    lm.model.register_forward_hook(lambda *_: calls.append(1))
    table, prompt = lm.get_input_embeddings().weight, torch.randint(0, VOCAB, (3, 30))
    core, mask = BitWalkThinkingCore(table, d=32, layers=2, registers=4, heads=4), torch.ones(3, 30)
    start, memory = core.begin(lm.model(prompt).last_hidden_state, table[prompt], mask)
    soft = core.decode(core.think(start, memory, mask, 64)[-1].v[:, 0])
    assert soft.shape == (3, 4, D)
    lm(inputs_embeds=soft).logits[:, -1].sum().backward()
    assert len(calls) == 2 and core.encode.start[1].weight.grad.isfinite().all()


def test_default_size_is_five_to_fifteen_million():
    size = sum(p.numel() for p in BitWalkThinkingCore(torch.randn(100, 896), words=torch.randn(60, 896)).parameters())
    assert 5e6 < size < 15e6, size


@pytest.mark.parametrize("snap", [True, False])
def test_the_speaker_teaches_every_step_and_can_take_over_the_path(snap):
    core, _, mask, (start, memory) = make(snap=snap)
    goal = torch.randint(0, 20, (3, 4, 8))
    core.guided(start, memory, mask, goal, teacher=0.5)[1].backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum() for p in core.speaker.parameters())
    # with the right thought always handed over, the last step does not depend on where the path began
    other = start._replace(v=start.v.roll(1, 0))
    ends = [[core.guided(s, memory, mask, goal, teacher=p)[0].v for s in (start, other)] for p in (1.0, 0.0)]
    assert ends[0][0].equal(ends[0][1]) and not ends[1][0].equal(ends[1][1])
    assert core.apart(core.spoken(goal[:, 0]), core.spoken(goal[:, 0])).mean() < core.apart(core.spoken(goal[:, 0]), core.spoken(goal[:, 1])).mean()


def test_a_word_sees_the_four_before_it_and_never_a_later_one():
    core, *_ = make()
    words, mask = torch.randn(1, 12, core.encode.facts[1][1].in_features), torch.ones(1, 12, dtype=torch.long)
    hidden = torch.zeros_like(words)
    core.eval()  # the running statistics must not move between two calls
    core.encode.mix.forward = lambda x, mask: x  # only the window
    memory = lambda w: core.encode(hidden, w, mask)[1][0]  # noqa: E731
    other = words.clone()
    other[0, 5] = torch.randn(words.shape[-1])
    assert (memory(words) - memory(other)).abs().sum(-1).gt(1e-5).nonzero().flatten().tolist() == [5, 6, 7, 8, 9]


def test_words_that_look_alike_become_easy_to_tell_apart():
    torch.manual_seed(0)
    digits = torch.randn(1, 64) + 0.1 * torch.randn(10, 64)
    words = torch.cat([digits, torch.randn(30, 64)])
    alike = lambda x: torch.nn.functional.cosine_similarity(x[0], x[1], dim=0)  # noqa: E731
    assert alike(digits) > 0.95 and alike(Contrast(words)(digits)) < 0.3
    assert Contrast(words)(100 * torch.randn(5, 64)).abs().max() <= 10


def test_one_or_two_bits_flip_in_the_asked_share_of_problems():
    torch.manual_seed(0)
    for snap in (True, False):
        core = BitWalkThinkingCore(torch.randn(50, 32), d=64, layers=1, heads=4, snap=snap)
        state = core.snapped(torch.randn(4000, 1, 2, 64))
        v = core.jolted(state, 0.15)
        moved = (v - state.v).flatten(1).norm(dim=-1)
        assert 0.12 < (moved > 1e-3).float().mean() < 0.18
        assert moved.max() < 0.51  # two flips; one changes a register's vector by 0.25
        if snap:
            wrong = (core.fsq.unpack(core.fsq.codec.decode(v)) != core.fsq.unpack(state.codes)).flatten(1).sum(-1)
            assert set(wrong.tolist()) == {0, 1, 2}


def test_the_normalizer_ignores_padding():
    norm = RunningNorm(4)
    x = 5 + 3 * torch.randn(8, 400, 4)
    mask = torch.ones(8, 400)
    mask[:, :200], x[:, :200] = 0, 1e6
    y = norm(x, mask)[:, 200:]
    assert y.mean().abs() < 0.01 and (y.std() - 1).abs() < 0.01
