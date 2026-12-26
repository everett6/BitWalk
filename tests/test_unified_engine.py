"""Sketching with backtracking, plan planes, and the hybrid sequence on a tiny random LLM."""

import math
from types import SimpleNamespace

import pytest
import torch

from bitwalk import HybridTokenLatentRunner, SketchBridgeArchitect, ZeroBloatBitWalkHyperAdapter
from bitwalk.unified_engine import from_planes, sketch_symbols, to_planes

N = 40  # states on a line; moves are 3 = +1 and 2 = -1


def line_table():
    angle = torch.arange(N) * math.pi / N
    return torch.stack([angle.cos(), angle.sin()], 1)


def walk(a, b):
    return [3 if b > a else 2] * abs(b - a)


def replays(a, moves, b):
    return a + sum(1 if m == 3 else -1 for m in moves) == b


def test_plan_beyond_32_moves_is_verified_segment_by_segment():
    torch.manual_seed(0)
    table = line_table()
    architect = SketchBridgeArchitect(lambda a, b: walk(a, b) if abs(b - a) <= 15 else None, replays)
    segments = architect.solve(table[0], table[N - 1], table)
    assert replays(0, sum(segments, []), N - 1) and len(sum(segments, [])) > 32
    assert max(map(len, segments)) <= 15


def test_failed_segments_are_banned_and_earlier_ones_kept():
    torch.manual_seed(0)
    table, tried, verified = line_table(), [], []

    def refine(a, b):
        tried.append((a, b))
        return walk(a, b) if abs(b - a) <= 4 else None  # every first sketch is too coarse

    def verify(a, moves, b):
        verified.append((a, b))
        return b % 3 != 0 or b == N - 1  # some reachable waypoints are refused by the checker as well

    architect = SketchBridgeArchitect(refine, verify, attempts=1000)
    segments = architect.solve(table[0], table[N - 1], table)
    assert replays(0, sum(segments, []), N - 1)
    assert len(architect.anti) > 1 and any(b % 3 == 0 for _, b in verified)
    failed = [(a, b) for a, b in tried if abs(b - a) > 4 or (b % 3 == 0 and b != N - 1)]
    assert len(failed) == len(set(failed)) == len(architect.anti)  # a banned segment is never tried again
    starts = [a for a, _ in tried]
    good = {0, *(b for a, b in verified if b % 3 != 0)}
    assert set(starts) <= good  # work always resumes from the end of the last verified segment


def test_unreachable_goal_gives_up():
    table = line_table()
    assert SketchBridgeArchitect(lambda a, b: None, replays, attempts=20).solve(table[0], table[9], table) is None


@pytest.mark.parametrize("length", [0, 1, 15, 16, 48, 100])
def test_planes_round_trip(length):
    moves = torch.randint(4, (length,)).tolist()
    planes = to_planes(moves, 16)
    assert from_planes(planes) == moves and {len(p) for p in planes} == {16}
    assert len(sketch_symbols(planes[:4])) == 16


@pytest.fixture(scope="module")
def llm():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, bos_token_id=1, eos_token_id=1, tie_word_embeddings=True,
    )  # fmt: skip
    return transformers.Qwen2ForCausalLM(config).eval()


def test_hybrid_sequence_layout_and_batching(llm):
    runner = HybridTokenLatentRunner(llm, SimpleNamespace(eos_token_id=1))
    plans = [[3] * 5, [0, 1, 2] * 25]  # one plane, and six planes under two sketch tokens
    prompts, anchors = [[5, 6, 7], [8]], [[9, 10, 11], [12, 13, 14, 15]]
    x, mask, _ = runner._batch(prompts, plans, anchors)
    assert mask.sum(1).tolist() == [3 + 1 + 3 + 1, 1 + 2 + 4 + 5]
    embed = llm.get_input_embeddings().weight
    assert torch.equal(x[1, 0], embed[8]) and torch.equal(x[1, 3:7], embed[anchors[1]])
    alone = runner.generate(prompts[:1], plans[:1], anchors[:1], 5)
    assert runner.generate(prompts, plans, anchors, 5)[0] == alone[0]  # padding changes nothing


def test_runner_learns_through_the_soft_tokens_and_drives_sliders(llm):
    adapter = ZeroBloatBitWalkHyperAdapter(torch.nn.Linear(32, 32), rank=8)
    runner = HybridTokenLatentRunner(llm, SimpleNamespace(eos_token_id=1), adapters=[adapter])
    loss = runner.loss([[5, 6], [7]], [[0] * 40, [1, 2]], [[9], []], [[3, 4, 1], [2, 1]])
    loss.backward()
    assert adapter.sliders.shape == (2, 8)
    for part in (runner.sketch_bridge, runner.fine_bridge, runner.connector.down):
        assert sum(p.grad.abs().sum() for p in part.parameters()) > 0
    assert not any(p is q for p in runner.parameters() for q in llm.parameters())
