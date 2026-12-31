import shutil

import pytest
import torch

from bitwalk.engine import NativeEngine
from test_harness import agent

pytestmark = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("ninja")), reason="needs g++ and ninja")


def tied():
    """An agent whose output layer is the input embedding, as in the real model."""
    harness = agent()
    harness.lm[0].config.tie_word_embeddings = True
    harness.lm[0].tie_weights()
    return harness


def test_the_engine_computes_what_transformers_computes():
    model = tied().lm[0]
    ids = torch.randint(0, 64, (1, 40), generator=torch.Generator().manual_seed(1))
    engine = NativeEngine(model)
    with torch.no_grad():
        assert torch.allclose(engine.engine.logits(ids[0]), model(ids).logits[0], atol=1e-5)
        hidden, kv = engine.read(ids, 7)
        out = model.get_decoder()(input_ids=ids, position_ids=torch.arange(7, 47)[None], use_cache=True)
    assert torch.allclose(hidden, out.last_hidden_state, atol=1e-5)
    for i, layer in enumerate(out.past_key_values.layers):
        assert torch.allclose(kv[0, :, i, 0].transpose(0, 1), layer.keys[0], atol=1e-5)
        assert torch.allclose(kv[0, :, i, 1].transpose(0, 1), layer.values[0], atol=1e-5)


def test_the_engine_writes_the_same_replies_with_and_without_old_turns():
    python, native = tied(), tied()
    native.engine = NativeEngine(native.lm[0])
    texts = ["fix the shop", "a" * 40, "b" * 33, "c" * 50]
    talks = [[{"role": "user", "content": t} for t in texts[:n]] for n in (1, 2, 3, 4)] + [[{"role": "user", "content": "other " * 12}]]
    replies = set()
    for end in (0, None):  # None: with an end token that comes in the middle of the reply
        for talk in talks:
            expected = python.generate(talk, ["pytest", "ls"], 12)
            assert native.generate(talk, ["pytest", "ls"], 12) == expected
            replies.add(expected)
        if end == 0:
            stop = ord(python.generate(talks[2], ["pytest", "ls"], 12)[0][3]) - 32
            python.tokenizer.eos_token_id = native.tokenizer.eos_token_id = stop
    assert any(not cut for *_, cut in replies)


def test_the_engine_refuses_other_models():
    harness = agent()  # its output layer has its own weights
    with pytest.raises(ValueError, match="share"):
        NativeEngine(harness.lm[0])
