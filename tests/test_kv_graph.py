"""The key-value node graph on a tiny random LLM."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from bitwalk import KVNodeGraph
from bitwalk.kv_graph import NO_EDGE, RULE_BINDING, STATE_UPDATE, heavy_hitters


def setup(k: int = 4, **options):
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, tie_word_embeddings=True)  # fmt: skip
    return Qwen2ForCausalLM(config).eval(), KVNodeGraph(config, k, **options)


def test_keeping_every_token_equals_the_full_cache():
    lm, graph = setup(k=15)  # one chunk of 16 tokens: 15 nodes and the first token
    ids, query = torch.randint(50, (3, 16)), torch.randint(50, (3, 5))
    with torch.no_grad():
        full = lm(input_ids=torch.cat([ids, query], 1)).logits[:, -1]
        nodes, _ = graph.read(lm.model, ids, 16)
        assert torch.allclose(graph.ask(lm, nodes, query, 16), full, atol=1e-4)
        nodes, weights = graph.read(lm.model, ids, 16, soft=True)
        assert torch.allclose(graph.ask(lm, nodes, query, 16, torch.zeros_like(weights)), full, atol=1e-4)


def test_only_k_nodes_per_chunk_stay_and_all_parts_learn():
    lm, graph = setup()
    ids, query = torch.randint(50, (3, 64)), torch.randint(50, (3, 5))
    nodes, _ = graph.read(lm.model, ids, 16)
    assert nodes.shape == (3, 4 * 4 + 1, 2, 2, 2, 8)
    graph.ask(lm, nodes, query, 64).logsumexp(-1).sum().backward()
    assert graph.project.weight.grad.abs().sum() > 0
    nodes, weights = graph.read(lm.model, ids, 16, soft=True)
    graph.ask(lm, nodes, query, 64, weights)[:, 0].sum().backward()
    assert graph.gate[0].weight.grad.abs().sum() > 0


def test_a_repeated_node_is_linked_as_an_update():
    _, graph = setup()
    nodes = torch.randn(1, 13, 2, 2, 2, 8)
    nodes[0, 10] = nodes[0, 2]  # node 2 is slot 1 of chunk 0, node 10 is slot 1 of chunk 2
    edges, other = graph.link(nodes)
    symbols = graph.codec.unpack_int64(edges)[0]
    assert other[0, 10] == 2 and symbols[10].tolist() == [STATE_UPDATE, 0, 2, 0, 0, 1, 0]
    assert symbols[2, 1] == 1 and symbols[0, 0] == NO_EDGE and symbols[2, 0] == RULE_BINDING
    assert (other[0, 1:] < torch.arange(1, 13)).all()


def test_heavy_hitters_counts_attention_and_padding_has_no_vote():
    # Two heads: all three tokens look at token 1 in one, at themselves in the other.
    attention = torch.stack([torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 1, 0]]), torch.eye(3)])[None]
    assert heavy_hitters((attention,)).tolist() == [[1.0, 1.5, 0.5]]
    assert heavy_hitters((attention, attention), torch.tensor([[True, True, False]])).tolist() == [[1.0, 1.0, 0.0]]


def test_attention_keeps_other_tokens_than_the_gate():
    lm, graph = setup(edges=False)
    ids = torch.randint(50, (3, 32))
    with pytest.raises(ValueError, match="eager"):
        graph.read(lm.model, ids, 16, by_attention=True)
    lm.set_attn_implementation("eager")
    with torch.no_grad():
        everything = KVNodeGraph(lm.config, 15, edges=False).read(lm.model, ids[:, :16], 16)[0]
        out = lm.model(ids[:, :16], output_attentions=True)
        kept = {}
        for name, scores in (("gate", graph.gate(out.last_hidden_state).squeeze(-1)), ("attention", heavy_hitters(out.attentions))):
            nodes = graph.read(lm.model, ids, 16, by_attention=name == "attention")[0]
            assert nodes.shape[1] == 2 * 4 + 1  # the same budget
            scores[:, 0] = torch.inf
            best = scores.topk(5).indices.sort().values
            assert torch.allclose(nodes[:, :5], everything[torch.arange(3)[:, None], best], atol=1e-5)
            kept[name] = scores.gather(1, best)[:, 1:].sum(), heavy_hitters(out.attentions).gather(1, best)[:, 1:].sum()
        assert kept["attention"][1] > kept["gate"][1]  # its tokens hold more of the attention
        # Padding is never kept, and what it looks at does not count.
        padded = torch.cat([ids[:, :10], torch.randint(50, (3, 6))], 1)
        short = graph.read(lm.model, ids[:, :10], 16, by_attention=True)[0]
        masked = graph.read(lm.model, padded, 16, by_attention=True, mask=torch.arange(16).expand(3, -1) < 10)[0]
        assert torch.allclose(short, masked, atol=1e-5)
