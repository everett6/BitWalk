import pytest
import torch

from bitwalk.bridge import symmetric_kl
from bitwalk.steps import STEPS, normalise, split_lines, split_steps
from bitwalk.verifiers import boxed


def test_split_keeps_all_text_and_fits_a_walk():
    text = "First we add.\nThen $x=2$. So $y=3$."
    assert split_steps(text) == ["First we add.", "Then $x=2$.", "So $y=3$."]
    long = "\n".join(f"step {i}" for i in range(80))
    assert len(split_steps(long)) == STEPS and " ".join(split_steps(long)) == long.replace("\n", " ")


def test_code_groups_keep_every_line_in_order():
    code = "\n".join(f"x{i} = {i}" for i in range(70))
    assert len(split_lines(code)) == STEPS and "\n".join(split_lines(code)) == code
    assert split_lines("a\n\nb") == ["a", "b"] and split_lines("") == []


def test_boxed_takes_the_last_balanced_answer():
    assert boxed(r"\boxed{1} so \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert boxed("no answer") is None and boxed(r"\boxed{cut") is None


@pytest.mark.parametrize(
    ("a", "b"),
    [(r"\dfrac{14}{3}", r"\frac{14}{3}"), (r"\frac12", "1/2"), ("x=5", "5"), (r"\text{Evelyn}", "Evelyn")]
    + [("13,535", "13535"), ("1{,}080", "1080"), (r"90^\circ", "90"), (r"\left( 3, 4 \right)", "(3,4)"), ("0.50", ".5"), (r"\$10", "10")],
)
def test_same_answers_match(a, b):
    assert normalise(a) == normalise(b)


def test_different_answers_do_not_match():
    assert normalise("(3,4)") != normalise("(4,3)") and normalise("12") != normalise("1.2") and normalise("-5") != normalise("5")
    assert normalise("1234567.5") != normalise("1234567.9")


def test_chunked_kl_matches_the_direct_formula():
    p, q = (torch.randn(300, 50, dtype=torch.float32, requires_grad=True) for _ in range(2))
    lp, lq = p.log_softmax(-1), q.log_softmax(-1)
    direct = 0.5 * ((lp.exp() - lq.exp()) * (lp - lq)).sum(-1).mean()
    assert torch.allclose(symmetric_kl(p, q), direct)
    ours, theirs = torch.autograd.grad(symmetric_kl(p, q), (p, q)), torch.autograd.grad(direct, (p, q))
    assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(ours, theirs))
