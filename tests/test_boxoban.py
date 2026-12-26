import torch

from bitwalk import LatentBitWalkGRUProposer, RoPEBitWalkCodec
from bitwalk.boxoban import parse, play, search

ROWS = ["#" * 10, "#@$.     #", "#  #######", "#  $.#####", "#  $.#####", "#  $.#####"] + ["#" * 10] * 4
UP, DOWN, LEFT, RIGHT = range(4)
SOLUTION = [RIGHT, LEFT, DOWN, DOWN, RIGHT, RIGHT, LEFT, DOWN, RIGHT, LEFT, DOWN, RIGHT]


def test_rules_and_score():
    levels = parse(["".join(ROWS)])
    assert levels.boxes.sum() == levels.goals.sum() == 4 and levels.player.item() == 11
    blocked = [UP] + SOLUTION + [RIGHT, LEFT]  # a wall bump first; moves after solving are ignored
    walks = torch.tensor([[blocked, [UP] * 15, [RIGHT, RIGHT] + [UP] * 13]])
    length, moved, score = play(levels, walks)
    assert length.tolist() == [[len(SOLUTION) + 1, 999, 999]]
    assert [s for s, m in zip(blocked, moved[0, 0].tolist()) if m] == SOLUTION
    assert score[0].argmax() == 0 and score[0, 2] == score[0, 1] + 1  # one box on its goal beats none

    two_boxes = parse(["".join(["#" * 10, "#@$$    .#", "#   $$...#"] + ["#" * 10] * 7)])
    assert not play(two_boxes, torch.tensor([[[RIGHT]]]))[1].any()  # two boxes in a row do not move


def test_search_returns_a_real_solution():
    torch.manual_seed(0)
    levels, codec = parse(["".join(ROWS)] * 2), RoPEBitWalkCodec()
    near = torch.tensor(SOLUTION + [UP] * 20).expand(2, 400, 32)

    def propose(_, n):
        noise = torch.rand(2, n, 32) < 0.2
        return torch.where(noise, torch.randint(4, (2, n, 32)), near[:, :n])

    for plan in search(levels, propose, codec, budget=1000):
        assert play(levels[:1], torch.tensor([[plan]]))[0].item() == len(plan)
    search(levels, propose, codec, budget=20)  # fewer walks per round than the usual 64 parents
    walls_only = search(levels, lambda _, n: torch.zeros(2, n, 32, dtype=torch.long), codec, budget=4, generations=0)
    assert walls_only == [None, None]


def test_skipped_entries_do_not_count():
    policy = LatentBitWalkGRUProposer(3, 8)
    full, short = torch.tensor([[1, 2, 0]]), torch.tensor([[1, 2, -1]])
    tail = policy(1, forced=full)[1] - policy(1, forced=short)[1]
    assert tail < 0
