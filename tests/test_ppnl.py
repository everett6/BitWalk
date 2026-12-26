"""Checks the PPNL scoring, padding and search on tiny hand-made worlds. Runs on CPU."""

import torch

from bitwalk import RoPEBitWalkCodec
from bitwalk.ppnl import SLOTS, pad, random_shortest, rate, reachable, score_plan, search, to_puzzles, unpad
from bitwalk.rl import LatentBitWalkGRUProposer

# start (2,0), goal (0,0), wall at (1,0): the shortest route is right up up left
OPEN = {"world": [[3, 0, 0], [1, 0, 0], [2, 0, 0]], "agent_as_a_point": "right up up left ", "solution_coordinates": []}
CLOSED = {"world": [[3, 1, 0], [1, 0, 0], [2, 0, 0]], "agent_as_a_point": "", "solution_coordinates": "Goal not reachable"}


def test_padding_round_trip():
    for moves in ([], [0], [1, 1], [0, 0, 0], [3] * (SLOTS - 1)):
        assert len(pad(moves)) == SLOTS and unpad(pad(moves)) == moves


def test_blank_plans_of_unreachable_goals_are_recognised():
    assert reachable(OPEN) and not reachable(CLOSED)


def test_scoring_follows_the_benchmark():
    assert all(score_plan(OPEN, [3, 0, 0, 2]).values())
    longer = score_plan(OPEN, [3, 3, 0, 0, 2, 2])
    assert longer["success"] and not longer["optimal"]
    assert not score_plan(OPEN, [0, 0])["feasible"]  # through the wall
    assert not score_plan(OPEN, [2, 3, 3, 0, 0, 2])["feasible"]  # off the grid
    assert not score_plan(OPEN, [3, 0, 0, 2, 3])["success"]  # must end on the goal
    assert not score_plan(OPEN, None)["success"]


def test_gpu_rules_agree_with_the_scorer_at_every_canvas_shift():
    torch.manual_seed(0)
    walks = torch.randint(0, 4, (1, 4000, SLOTS))
    expected = [
        next((n for n in range(1, SLOTS) if score_plan(OPEN, w[:n])["success"]), 999) for w in walks[0].tolist()
    ]
    assert min(expected) == 4 and 999 in expected
    for shift in ((0, 0), (2, 5)):
        p = to_puzzles([OPEN], shift)
        assert rate(p, walks)[0][0].tolist() == expected
        assert unpad(random_shortest(p)[0].tolist()) == [3, 0, 0, 2]


def test_search_solves_the_open_world_and_reports_the_closed_one():
    torch.manual_seed(0)
    policy = LatentBitWalkGRUProposer(SLOTS, 16, 256)
    found = search(to_puzzles([OPEN, CLOSED]), policy, RoPEBitWalkCodec(d=256, steps=SLOTS))
    assert score_plan(OPEN, found[0])["optimal"] and found[1] is None


def test_penalty_bans_a_route_even_with_other_moves_after_the_goal():
    torch.manual_seed(0)
    codec, policy = RoPEBitWalkCodec(d=256, steps=SLOTS), LatentBitWalkGRUProposer(SLOTS, 16, 256)
    banned = codec.pack_int64(torch.tensor([pad([3, 0, 0, 2])]))
    found = search(to_puzzles([OPEN]), policy, codec, penalty=lambda paths: 1000 * (paths == banned[:, None]))[0]
    assert found != [3, 0, 0, 2] and score_plan(OPEN, found)["success"]
