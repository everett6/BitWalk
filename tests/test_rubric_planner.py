"""Rhetorical arcs, the rubric critic and the cliché repulsion."""

import torch
from transformers import Qwen2Config, Qwen2Model

from bitwalk import RoPEBitWalkCodec, RubricCritic
from bitwalk.codec import HALT
from bitwalk.rubric_planner import beats, candidates, cliches, pairwise_loss, plan_scores

CODEC = RoPEBitWalkCodec(256, 16, halt=True)


def test_beats_keep_every_word_and_leave_room_for_the_halt():
    text = " ".join(f"This is sentence number {i} of the story." for i in range(60))
    assert len(beats(text)) == 15 and " ".join(beats(text)) == text
    assert beats("Short.") == ["Short."]


def test_candidates_end_with_halt_and_are_never_too_short():
    pool = CODEC.pack_int64(torch.tensor([[0, 1, 1, 2, 3] + [3] * 11, [0, 1, 2, 0, 1, 2] + [3] * 10]))
    symbols = CODEC.unpack_int64(candidates(CODEC, pool, (200, 8), 0.3))
    first = (symbols == HALT).int().argmax(-1)
    assert (symbols[..., :4] != HALT).all()
    assert all((s[f:] == HALT).all() for s, f in zip(symbols.flatten(0, 1), first.flatten()) if (s == HALT).any())


def test_a_cliche_loses_against_an_equally_good_arc():
    cliche = cliches()[torch.tensor([15])]  # setting, then only tension, 10 beats
    other = torch.tensor([[0, 1, 2, 0, 2, 1, 0, 2, 1, 2] + [3] * 6])
    arcs = CODEC.pack_int64(torch.stack([cliche, other], 1))
    goal = CODEC.pack_int64(torch.tensor([[[2, 0, 0, 2, 0, 0, 2, 0, 0, 0] + [3] * 6]]))
    scores = plan_scores(CODEC, torch.zeros(1, 2), arcs, goal)
    assert scores[0, 1] > scores[0, 0]


def test_the_critic_learns_a_rule_and_ignores_padding():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2)  # fmt: skip
    body, critic = Qwen2Model(config).eval(), RubricCritic(config)
    ids, mask = torch.randint(50, (16, 48)), torch.arange(48).expand(16, -1) % 12 < 10
    with torch.no_grad():
        a = critic.read(body, ids, mask, 12)[0]
        b = critic.read(body, torch.where(mask, ids, 7), mask, 12)[0]
    assert torch.allclose(a, b, atol=1e-5)
    symbols = torch.randint(3, (16, 4, 16))
    reward, arcs = (symbols == 2).float().sum(-1), CODEC.encode(CODEC.pack_int64(symbols))
    optimizer = torch.optim.Adam(critic.parameters(), 3e-3)
    losses = []
    for _ in range(60):
        loss = pairwise_loss(critic(critic.read(body, ids, mask, 12, soft=True), arcs), reward)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 < losses[0] and critic.graph.gate[0].weight.grad.abs().sum() > 0
