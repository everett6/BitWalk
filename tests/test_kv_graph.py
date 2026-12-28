"""The key-value node graph on a tiny random LLM."""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from bitwalk import KVNodeGraph
from bitwalk.kv_graph import NO_EDGE, RULE_BINDING, STATE_UPDATE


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
