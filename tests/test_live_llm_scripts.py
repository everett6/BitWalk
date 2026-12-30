import random

import pytest
import torch

from scripts.bench_coconut_showdown import LearnedThinker, Thinker, final_answer, notes_of, same
from scripts.bench_swarm_and_engram_llm import Swarm, signatures


def test_each_agent_hears_its_own_half_first():
    swarm, packets = Swarm(torch.randn(50, 32)), torch.randint(-(2**62), 2**62, (3, 2))
    heard = swarm.hear(packets)
    assert torch.equal(swarm.codec.decode(heard[::2]), packets) and torch.equal(swarm.codec.decode(heard[1::2]), packets.flip(1))
    swarm.shift = 1
    assert torch.equal(swarm.codec.decode(swarm.hear(packets)[::2]), packets.roll(1, 0))


def test_swapped_thoughts_come_from_another_problem():
    for int64 in (False, True):
        thinker, hidden = Thinker(torch.randn(50, 32), int64), torch.randn(3, 1, 32)
        own = thinker(hidden)
        thinker.shift = 1
        assert torch.equal(thinker(hidden)[1], own[0]) and not torch.equal(own[1], own[0])


def test_a_learned_thought_must_hold_the_step_and_the_hidden_options():
    problem = ("Facts:", "\nTom is a K. Is Tom a B or a C?", [" D", " B"], " B")
    assert notes_of(problem) == [" D B C", " B B C"] and notes_of(("x", " Is it 3?", [" 1+2=3;"], "3")) == [" 1+2=3;"]
    thinker, hidden = LearnedThinker(torch.randn(50, 32), [4, 7, 9]).train(), torch.randn(3, 1, 32)
    for _ in range(3):
        thinker(hidden)
    thinker.loss([[[4, 7], [9]], [[7]], [[4], [4], [4]]]).backward()  # shorter problems have fewer notes than thoughts
    assert thinker.bits == [] and thinker.fsq.encoder.weight.grad.abs().sum() > 0
    own = thinker.eval()(hidden)
    thinker.shift = 1
    assert thinker.bits == [] and torch.equal(thinker(hidden)[1], own[0])


def test_answers_and_made_up_signatures():
    assert same(" $1,200.", "1200") and same("18.0", "18") and not same("", "18") and same(" A", "A")
    made = signatures(random.Random(0), 200)
    assert len({n for n, _ in made}) == 200 and made == signatures(random.Random(0), 200)


@pytest.mark.parametrize("held, answer", [
    ("18", "18"), (r"\$18", "18"), (r"18 \text{ hours}", "18"), (r"18\%", "18"), (r"1,\!200", "1200"), ("18 dollars", "18"), ("x = 18", "18"), ("-3.5", "-3.5"),
    ("C", "C"), (r"\text{C}", "C"), ("1{,}080", "1080"),
])  # fmt: skip
def test_the_untrained_model_gets_credit_for_answers_with_units(held, answer):
    assert same(final_answer(rf"So \boxed{{7}}, no, \boxed{{{held}}}."), answer)


def test_other_numbers_stay_wrong():
    for held in (r"\frac{1}{2}", "18 hours 30 minutes", "5 and 6", "", "12"):
        assert not same(final_answer(rf"\boxed{{{held}}}"), "2") and not same(final_answer(rf"\boxed{{{held}}}"), "18")
    assert final_answer("The answer is 18") == ""
