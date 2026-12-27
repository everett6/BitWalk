"""The Tower of Hanoi rules, the shortest solution and the vote of scripts/bench_long_horizon.py."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_long_horizon import ABSENT, DISKS, best_chunk, best_move, pegs, play, random_states, vote, words  # noqa: E402

from bitwalk import RoPEBitWalkCodec  # noqa: E402


def tower(*disks):
    return torch.tensor([[ABSENT] * (DISKS - len(disks)) + list(disks)])


def test_shortest_solutions_are_legal_and_have_the_known_length():
    torch.manual_seed(0)
    state = torch.cat([tower(*[0] * n) for n in (3, 5, 8)] + [random_states(40, torch.randint(1, 9, (40,)))])
    length = best_move(state)[1]
    assert length[:3].tolist() == [7, 31, 255]
    made = torch.zeros_like(length)
    while (best_move(state)[1] > 0).any():
        state, count, clean = play(state, best_chunk(state))
        assert clean.all() and (count > 0).eq(made < length).all()
        made += count
    assert made.equal(length)


def test_play_stops_at_the_first_illegal_move():
    chunk = torch.tensor([pegs("AC AC AB")])  # the second move puts the bigger disk on the smaller one
    state, count, clean = play(tower(0, 0), chunk)
    assert state.equal(tower(0, 2)) and count.item() == 1 and not clean.item()
    for bad in ("BA", "AA"):  # an empty peg, and a move to the same peg
        assert play(tower(0, 0), torch.tensor([pegs(bad)]))[1].item() == 0


def test_text_round_trip_ignores_what_is_not_a_move():
    assert words(pegs("AC AB CB")) == " AC AB CB" and words(pegs("AC then AB")) == " AC"


def test_vote_takes_the_most_common_legal_chunk():
    tries = torch.tensor([[pegs("BA"), pegs("BA"), pegs("BA"), pegs("AB"), pegs("AC"), pegs("AC")]])
    picked = vote(tower(0, 0), tries, RoPEBitWalkCodec(256, 32))
    assert words(picked[0].tolist()) == " AC"
