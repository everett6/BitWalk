import random

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from bitwalk.stacked_25d import Stacked25DReasoner, macro_symbols, micro_symbols, number
from scripts.bench_25d_stacked import SIZE, STEPS, cells_of, ends, flat_legs, hops, maze


def tiny() -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    return Qwen2ForCausalLM(config).eval()


def test_the_route_is_legal_and_survives_both_planes():
    for seed in range(20):
        corridors, doors, start, goal, legs = item = maze(random.Random(seed))
        named = iter(cells_of(item))
        cell = start
        for room, moves in legs:
            assert cell // SIZE // 4 * 4 + cell % SIZE // 4 == room and 1 <= len(moves) <= 16
            for d in moves:
                here = cell // SIZE % 4 * 4 + cell % 4
                assert next(named) == here
                cell += STEPS[d][0] * SIZE + STEPS[d][1]
                there = cell // SIZE % 4 * 4 + cell % 4
                same_room = cell // SIZE // 4 * 4 + cell % SIZE // 4 == room
                assert abs(corridors[room].index(here) - corridors[room].index(there)) == 1 if same_room else doors[room][d] == here
        assert cell == goal and 36 <= sum(len(m) for _, m in legs) <= 48
        macro = macro_symbols(hops(legs), start, goal)
        assert len(macro) == 32 and macro[: number(macro[8:10]) + 1] == hops(legs)
        assert (number(macro[10:14]), number(macro[14:18])) == (start, goal)
        assert sum(flat_legs(legs), []) == sum((m for _, m in legs), [])
        small = flat_legs(legs, 2)
        assert ends(start, small)[-1] == goal and max(map(len, small)) == 2
        assert number(micro_symbols(small[-1], True, goal)[19:23]) == goal
        micro = micro_symbols(legs[0][1], True)
        assert len(micro) == 32 and micro[: number(micro[16:18]) + 1] == legs[0][1]


@pytest.mark.parametrize("flat", [False, True])
def test_the_answer_sees_only_the_thoughts(flat):
    core = tiny()
    thinker = Stacked25DReasoner(core.get_input_embeddings().weight, flat)
    micro = torch.tensor([[micro_symbols([0, 1, 2]), micro_symbols([3], True)]])
    macro = torch.tensor([macro_symbols([1], 5, 77)])
    tail = torch.tensor([[1, 2, 3]])

    def logits(prompt):
        loss, cache = thinker.learn(core, prompt, 3, macro, micro)
        loss.backward()
        return core(input_ids=tail, past_key_values=cache).logits

    a, b = torch.tensor([[7, 8, 9, 10, 11, 12]]), torch.tensor([[7, 18, 19, 20, 21, 22]])
    assert torch.equal(logits(a), logits(b))
    assert not torch.equal(logits(a), core(input_ids=tail).logits)
    assert thinker.micro.out.weight.grad.abs().sum() > 0


def test_own_thoughts_match_teacher_forcing():
    core = tiny()
    thinker = Stacked25DReasoner(core.get_input_embeddings().weight)
    prompt = torch.arange(6)[None]
    with torch.no_grad():
        macro, micro, cache = thinker.think(core, prompt, 3)
        symbols = thinker.codec.unpack_int64(micro)[None]
        _, taught = thinker.learn(core, prompt, 3, thinker.codec.unpack_int64(macro), symbols)
        tail = torch.tensor([[1, 2]])
        assert torch.allclose(*(core(input_ids=tail, past_key_values=c).logits for c in (cache, taught)), atol=1e-4)


def test_the_micro_plane_cannot_see_the_question():
    core = tiny()
    thinker = Stacked25DReasoner(core.get_input_embeddings().weight)
    macro = thinker.codec.pack_int64(torch.tensor([macro_symbols([1, 3], 5, 77)]))
    with torch.no_grad():
        a, b = (thinker.think(core, torch.tensor([[7, 8, 9, *q]]), 3, macro)[1] for q in ([1, 2, 3], [20, 21, 22]))
    assert torch.equal(a, b)
