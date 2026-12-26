"""Checks the puzzle generator, the rule verifier and the search. Runs on CPU."""

import pytest
import torch

from bitwalk import RoPEBitWalkCodec
from bitwalk.grid import bfs_plan, check_path, generate, search, shortest_plans, verify
from bitwalk.rl import LatentBitWalkGRUProposer


@pytest.fixture(scope="module")
def puzzles():
    return generate(100, "cpu", torch.Generator().manual_seed(0))


def test_labels_are_valid_and_match_independent_bfs(puzzles):
    for randomise in (False, True):
        plans = shortest_plans(puzzles, randomise)
        assert verify(puzzles, plans[:, None])[0].all()
        assert all(check_path(puzzles, i, plans[i].tolist()) for i in range(100))
    assert all(len(bfs_plan(puzzles, i)) == 16 for i in range(100))  # no shorter route exists


def test_gpu_verifier_agrees_with_plain_rule_check(puzzles):
    torch.manual_seed(0)
    walks = shortest_plans(puzzles)[:, None].repeat(1, 20, 1)
    changed = torch.rand(walks.shape) < 0.05
    walks = torch.where(changed, torch.randint(0, 4, walks.shape), walks)
    solved, progress = verify(puzzles, walks)
    expected = [[check_path(puzzles, i, w.tolist()) for w in walks[i]] for i in range(100)]
    assert solved.tolist() == expected
    assert 0 < solved.float().mean() < 1
    assert torch.equal(progress == 16, solved)


def test_check_path_rejects_shortcuts(puzzles):
    plan = shortest_plans(puzzles)[0].tolist()
    assert not check_path(puzzles, 0, [])
    assert not check_path(puzzles, 0, plan[:-1])
    assert not check_path(puzzles, 0, plan + [0, 1])


def test_search_reports_solved_only_for_valid_paths(puzzles):
    torch.manual_seed(0)
    codec = RoPEBitWalkCodec(64, 16)
    policy = LatentBitWalkGRUProposer(16, 32, 256)
    paths, solved = search(puzzles, policy, codec, budget=2048, generations=8, grader_weight=0.5)
    assert torch.equal(verify(puzzles, codec.unpack_int64(paths)[:, None])[0][:, 0], solved)


def test_proposer_scores_forced_walks():
    policy = LatentBitWalkGRUProposer(16, 32)
    torch.manual_seed(0)
    symbols, logp, _ = policy(5)
    assert torch.allclose(policy(5, forced=symbols)[1], logp, atol=1e-5)
