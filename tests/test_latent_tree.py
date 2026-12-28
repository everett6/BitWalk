"""The internal tree search on a tiny random LLM."""

import pytest
import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from bitwalk import BitWalkTreeReasoner


@pytest.fixture
def lm():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, tie_word_embeddings=True,
    ))  # fmt: skip


PROMPT = torch.arange(24).view(3, 8)


def test_tree_keeps_two_different_thoughts_and_trains(lm):
    tree = BitWalkTreeReasoner(lm.model.embed_tokens.weight, ticks=3)
    t = tree.think(lm, PROMPT)
    assert t.hidden.shape == (6, 1, 32) and t.values.shape == t.paths.shape == (3, 2, 3)
    first = tree.think(lm, PROMPT, ticks=1).paths
    assert (first[:, 0] != first[:, 1]).all()  # both came from the prompt, so they must differ
    assert t.cache.get_seq_length() == 8 + 3
    t.hidden.sum().backward()
    assert tree.head.out.weight.grad.abs().sum() > 0
    assert tree.value.net[0].weight.grad is None  # the value head learns only from its own outcome loss


def test_each_beam_carries_its_own_past(lm):
    """Replaying the fed vectors of every surviving beam without a cache must give the same state."""
    tree, fed = BitWalkTreeReasoner(lm.model.embed_tokens.weight, ticks=1).eval(), []
    tree.bridge.register_forward_hook(lambda _m, _a, out: fed.append(out))
    with torch.no_grad():
        t = tree.think(lm.eval(), PROMPT)
        x = torch.cat([lm.model.embed_tokens(PROMPT).repeat_interleave(2, 0), fed[0]], 1)
        assert torch.allclose(lm.model(inputs_embeds=x).last_hidden_state[:, -1:], t.hidden, atol=1e-4)


def test_scores_and_codes_stay_with_their_own_path(lm, monkeypatch):
    """Every tick's reported score must be the score of the thought reported for that tick, and be in that beam's past."""
    torch.manual_seed(1)
    tree = BitWalkTreeReasoner(lm.model.embed_tokens.weight, ticks=4).eval()
    moves, reorder = [], DynamicCache.reorder_cache
    monkeypatch.setattr(DynamicCache, "reorder_cache", lambda c, rows: moves.append(rows) or reorder(c, rows))
    fed = []
    tree.bridge.register_forward_hook(lambda _m, args, _o: fed.append(tree.codec.decode(args[0])))
    with torch.no_grad():
        t = tree.think(lm, PROMPT)
        assert torch.allclose(tree.value(tree.codec.encode(t.paths)), t.values, atol=1e-4)
    rows = torch.arange(6)
    for tick in range(3, -1, -1):  # walk back from the final beams through the cache moves
        assert fed[tick][rows].equal(t.paths[:, :, tick].flatten())
        rows = moves[tick][rows]
    assert any(not m.equal(torch.arange(6)) for m in moves[1:])  # some beam did change place


def test_value_head_and_taboo_choose_the_thoughts(lm, monkeypatch):
    tree = BitWalkTreeReasoner(lm.model.embed_tokens.weight, ticks=1).eval()
    drawn, original = [], tree._candidates
    monkeypatch.setattr(tree, "_candidates", lambda h, k: drawn.append(original(h, k)) or drawn[-1])
    with torch.no_grad():
        t = tree.think(lm, PROMPT)
        best = tree.value(drawn[0][0]).amax(1)
    assert torch.allclose(t.values[:, 0, 0], best)


@pytest.mark.parametrize("hide", [0, 3])
def test_a_hidden_question_can_travel_only_through_the_thoughts(lm, hide):
    """With every thought forced to be the same, two questions must look the same afterwards, unless they are visible."""
    tree = BitWalkTreeReasoner(lm.model.embed_tokens.weight, ticks=2).eval()
    tree.bridge.register_forward_hook(lambda _m, _a, out: torch.full_like(out, 0.1))
    other = PROMPT.clone()
    other[:, -3:] += 20
    with torch.no_grad():
        a, b = (tree.think(lm.eval(), p, hide=hide) for p in (PROMPT, other))
        more = torch.nn.functional.pad(a.seen, (0, 1), value=1)
        after = [lm.model(input_ids=PROMPT.repeat_interleave(2, 0)[:, :1], past_key_values=t.cache, attention_mask=more) for t in (a, b)]
    same = torch.allclose(a.hidden, b.hidden, atol=1e-5), torch.allclose(*(x.last_hidden_state for x in after), atol=1e-5)
    assert same == ((True, True) if hide else (False, False))


def test_search_around_a_trained_path_keeps_that_path(lm):
    weight = lm.model.embed_tokens.weight
    path = BitWalkTreeReasoner(weight, branches=1, width=1).eval()
    tree = BitWalkTreeReasoner(weight, greedy_first=True).eval()
    tree.load_state_dict(path.state_dict())
    with torch.no_grad():
        alone = path.think(lm, PROMPT).paths[:, 0]
        for at_random in (False, True):
            both = tree.think(lm, PROMPT, pick_at_random=at_random, keep_greedy=True).paths
            assert both[:, 0].equal(alone) and (both[:, 1] != alone).any()
        tree.head.temperature = 1e-6  # no exploration left
        assert (tree.think(lm, PROMPT).paths == alone[:, None]).all()


def test_single_path_is_greedy_when_testing_and_free_vectors_have_no_code(lm):
    path = BitWalkTreeReasoner(lm.model.embed_tokens.weight, branches=1, width=1).eval()
    assert path.think(lm, PROMPT).paths.equal(path.think(lm, PROMPT).paths)
    free = BitWalkTreeReasoner(lm.model.embed_tokens.weight, branches=1, width=1, quantize=False)
    assert free.think(lm, PROMPT).paths.shape[-1] == 0
    with pytest.raises(ValueError):
        BitWalkTreeReasoner(lm.model.embed_tokens.weight, quantize=False)
