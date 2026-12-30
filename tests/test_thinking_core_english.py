"""The English benchmark's data and the shared helpers it adds. Needs no download and no GPU."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_thinking_core_english import gsm8k, musique, same_name, same_number  # noqa: E402
from thoughts import Lab, Row, Words, said  # noqa: E402

HOPS = {
    "id": "2hop__1", "question": "Who is the spouse of the Green performer?", "answer": "Miquette Giraudy", "answer_aliases": ["Giraudy"],
    "question_decomposition": [{"question": "Green >> performer", "answer": "Steve Hillage"}, {"question": "#1 >> spouse #9", "answer": "Miquette Giraudy"}],
    "paragraphs": [{"title": f"T{i}", "paragraph_text": f"text {i}.", "is_supporting": i in (3, 17)} for i in range(20)],
}  # fmt: skip


def test_musique_keeps_the_facts_and_fills_in_earlier_answers():
    row = musique(HOPS)
    assert row.steps == ["\nGreen >> performer: Steve Hillage", "\nSteve Hillage >> spouse #9: Miquette Giraudy"]
    assert "T3: text 3." in row.facts and "T17: text 17." in row.facts and row.facts.count("text") == 6
    assert "spouse" not in row.facts and row == musique(HOPS)
    long = [{**p, "paragraph_text": "x" * 3000} for p in HOPS["paragraphs"]]
    assert musique(HOPS | {"paragraphs": long}).facts.count("T") == 2  # never without its facts, however long


def test_gsm8k_steps_are_sentences_without_calculator_marks():
    row = gsm8k({"question": "Tom has 600 pens.  He buys 2 boxes of 300! How many now?", "answer": "He buys 2*300=<<2*300=600>>600 pens.\nNow 600+600=<<600+600=1200>>1,200.\n#### 1,200"})
    assert row == Row("Tom has 600 pens. He buys 2 boxes of 300!", " How many now?", ["\nHe buys 2*300=600 pens.", "\nNow 600+600=1,200."], " 1200")


def test_answers_are_compared_fairly():
    row = musique(HOPS)
    assert same_name(" the Miquette  giraudy.", row) and same_name("Giraudy", row) and not same_name("Steve Hillage", row) and not same_name("", row)
    number = Row("", "", [], " 1200")
    assert same_number(" $1,200.", number) and same_number("1200.0", number) and not same_number("120", number) and not same_number("many", number)


class Letters:
    """One token per character."""

    eos_token_id = 0

    def __call__(self, texts, **_):
        return SimpleNamespace(input_ids=[[ord(c) % 127 for c in t] for t in texts], __getitem__=None)

    def batch_decode(self, rows, **_):
        return [r.tolist() for r in rows]


def lab(monkeypatch) -> Lab:
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    llm = Qwen2ForCausalLM(config).eval().requires_grad_(False)
    monkeypatch.setattr("thoughts.encode", lambda tok, texts: tok(texts).input_ids)
    monkeypatch.setattr("thoughts.collate", lambda ids, _, pad: _padded(ids, pad))
    out = Lab.__new__(Lab)
    out.tok, out.model, out.core, out.embed, out.eos, out.ask = Letters(), llm, llm, llm.get_input_embeddings(), 0, [65, 58]
    return out


def _padded(ids: list[list[int]], pad: int) -> tuple:
    width = max(map(len, ids))
    row = lambda x, before: [before] * (width - len(x))  # noqa: E731
    return torch.tensor([row(x, pad) + x for x in ids]), None, torch.tensor([row(x, 0) + [1] * len(x) for x in ids])


def test_steps_hold_on_to_the_last_one_and_unknown_words_are_wrong(monkeypatch):
    it = lab(monkeypatch)
    words = Words(it, [Row("", "", ["ab", "c" * 40 + "d"], "")])
    b = it.pack([Row("f", "q", ["ab"], "x"), Row("f", "q", ["ab", "ba", "z"], "x")])
    assert list(map(len, b.steps)) == [1, 3]  # what the written arm learns to write has no repeats
    rows = words.rows(b, 4)
    a, z = words.row[ord("a")], words.row[ord("b")]
    assert words.tokens == 32 and rows.shape == (2, 4, 32) and rows[0, :, :2].tolist() == [[a, z]] * 4
    assert rows[1, 2, 0] == -100 == rows[1, 3, 0] and words.rows(b, 4, unknown=-1)[1, 3, 0] == -1
    logits = torch.zeros(32, 4)
    assert said(logits, rows[1, 3]) and not said(logits, words.rows(b, 4, unknown=-1)[1, 3])
    long = words.rows(it.pack([Row("f", "q", ["c" * 40 + "d"], "x")]))[0, 0]
    assert long[-1] == words.row[ord("d")] and long[0] == words.row[ord("c")]


def test_the_answer_cannot_see_the_question_and_is_read_as_it_is_written(monkeypatch):
    it, soft, seen = lab(monkeypatch), torch.randn(2, 4, 32), []
    places = []
    it.core.model.rotary_emb.register_forward_pre_hook(lambda _, x, k: places.append(k.get("position_ids", x[-1])), with_kwargs=True)
    monkeypatch.setattr(torch, "tensor", lambda *a, _real=torch.tensor, **k: _real(*a, **{x: y for x, y in k.items() if x != "device"}))
    for questions in (("who?", "where is it now?"), ("why so?", "no")):
        b = it.pack([Row("Tom is here.", q, ["s"], "x") for q in questions])
        at = (b.mask.cumsum(-1) - 1).clamp(min=0)
        past = it.core.model(input_ids=b.ids, attention_mask=b.mask, position_ids=at, use_cache=True).past_key_values
        places.clear()
        texts, _ = it.write(b, b.hidden, soft, 3)
        first = places[0][:, -6:]  # four soft tokens and two of the fixed words
        written = torch.tensor(texts)
        tail = torch.cat([torch.tensor([it.ask] * 2), written], 1)
        labels = torch.cat([torch.full((2, 2), -100), written], 1)
        heard = []
        monkeypatch.setattr(Lab, "loss", lambda self, out, labels: heard.append(self.core.lm_head(out).argmax(-1)) or out.sum() * 0)
        places.clear()
        it.read(b, b.hidden, soft, tail, labels, past)
        assert places[0][:, :6].equal(first) and heard[0][:, 2:].equal(written)
        seen.append(written)
    assert seen[0].equal(seen[1])
