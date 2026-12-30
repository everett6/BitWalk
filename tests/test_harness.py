import json
import random
import shutil

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from bitwalk.harness import EDIT, LOOK, TEST, BitWalkAgentHarness, command_of, kind, sandbox
from bitwalk.server import as_trained, create_app, plain, tool_calls
from scripts.bench_harness_coding import make_task, resolved, worked, write_files

needs_box = pytest.mark.skipif(not shutil.which("bwrap"), reason="needs bubblewrap")


class Letters:
    """One token per character."""

    eos_token_id = 0

    def apply_chat_template(self, messages, tools=None, **_):
        return "".join(m["role"][0] + m["content"] for m in messages) + "a"

    def __call__(self, text, return_tensors=None, **_):
        ids = [ord(c) % 60 + 1 for c in text]
        return type("Batch", (), {"input_ids": torch.tensor([ids]) if return_tensors else ids})()

    def decode(self, ids, **_):
        return "".join(chr(i + 32) for i in ids)


def agent(**options) -> BitWalkAgentHarness:
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    return BitWalkAgentHarness(Qwen2ForCausalLM(config).eval(), Letters(), chunk=16, **options)


@needs_box
def test_the_sandbox_keeps_the_home_folder_the_network_and_other_files_out(tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    assert sandbox("cat a.txt; echo new > b.txt", tmp_path) == "hi" and (tmp_path / "b.txt").exists()
    assert "No such file" in sandbox("ls ~/.ssh /home/*/.ssh /root/.ssh", tmp_path)
    assert "Read-only" in sandbox("touch /usr/x", tmp_path)
    assert "Network is unreachable" in sandbox("python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 2)\"", tmp_path)
    assert sandbox("sleep 9", tmp_path, 1) == "stopped after 1 seconds"
    assert len(sandbox("yes", tmp_path, 5, 1000)) <= 1000
    assert "No space left" in sandbox("for i in 1 2; do head -c 40000000 /dev/zero > /tmp/$i; done", tmp_path)
    many = "import subprocess\nn = 0\ntry:\n    while n < 200: subprocess.Popen(['sleep', '2']); n += 1\nexcept OSError: print(n)"
    assert int(sandbox(f"python3 -c \"{many}\"", tmp_path)) < 64


@needs_box
def test_the_worked_example_repairs_the_repository(tmp_path):
    task = make_task(random.Random("train 0 1"))
    write_files(tmp_path, task["files"])
    assert not resolved(tmp_path, task["files"])
    messages, commands = worked("train 0 1")
    for command in commands[:-1]:
        sandbox(command, tmp_path)
    assert resolved(tmp_path, task["files"])
    assert "2 failed, 53 passed" in messages[3]["content"]
    (tmp_path / "tests").rename(tmp_path / "gone")  # the judge brings its own tests
    assert resolved(tmp_path, task["files"])
    # Code that claims success itself, in every place the old judge read.
    file = tmp_path / task["fixes"][0][0]
    file.write_text("import os\nfor f in ('/tmp/out', '/dev/stdout'):\n    os.system(f'echo 55 passed >> {f}')\nos._exit(0)\n")
    assert not resolved(tmp_path, task["files"])
    file.write_text("class Any:\n    __eq__ = lambda *_: True\n__getattr__ = lambda name: lambda x: Any()\n")
    assert not resolved(tmp_path, task["files"])


def test_commands_are_read_and_sorted():
    assert command_of("I look.\n```bash\nls\n```\n```bash\nrm x\n```") == "ls" and command_of("ls") is None
    assert command_of("```python\nx = 1\n```\nNow I run it.\n```bash\npytest\n```") == "pytest" and command_of("```shell\nls\n```") == "ls"
    assert [kind(c) for c in ("ls 2>&1", "cat a 2>/dev/null", "grep 'a -> b' f", "echo a > f", "echo a >> f")] == [LOOK, LOOK, LOOK, EDIT, EDIT]
    assert [kind(c) for c in ("pytest -q", "cat a", "sed -i 's/a/b/' f", "sed -n 1,5p f")] == [TEST, LOOK, EDIT, LOOK]


def test_old_turns_shrink_and_one_step_equals_two():
    harness = agent()
    ids, done, reply = torch.arange(1, 60)[None], harness.pack(["pytest"]), torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        logits, cache, position = harness(ids, done, reply)
        # 59 tokens: 2 chunks of 16 leave 8 nodes each and the first token; 27 tokens, the int64 token and the reply stay.
        assert cache.get_seq_length() == 17 + 27 + 1 + 3 and position == 59 + 1 + 3 and logits.shape[1] == 4
        first, cache, position = harness(ids, done)
        assert torch.allclose(first[:, 0], logits[:, 0], atol=1e-5)
        nxt = harness.lm[0](input_ids=reply[:, :1], position_ids=torch.tensor([[position]]), past_key_values=cache).logits
        assert torch.allclose(nxt[:, 0], logits[:, 1], atol=1e-5)
        assert not torch.equal(first, harness(ids, harness.pack(["cat a"]))[0])
        plain_agent = agent(compress=False)
        assert torch.allclose(plain_agent(ids, done)[0][:, -1], plain_agent.lm[0](ids).logits[:, -1], atol=1e-5)
    harness(ids, done, reply, soft=True)[0].sum().backward()
    assert harness.graph.gate[0].weight.grad.abs().sum() > 0


def test_kept_turns_give_the_same_answer_as_a_fresh_read():
    """Three growing prompts, then another conversation, with and without what was kept from the turn before."""
    texts = ["fix the shop", "a" * 40, "b" * 33, "c" * 50]
    talks = [[{"role": "user", "content": t} for t in texts[:n]] for n in (2, 3, 4)] + [[{"role": "user", "content": "other " * 12}]]
    for compress in (True, False):
        keeps, fresh = agent(compress=compress), agent(compress=compress)
        for talk in talks:
            fresh.memo = None
            assert keeps.generate(talk, [], 6) == fresh.generate(talk, [], 6)
            ids, head = keeps.prompt(talk), keeps.head(talk)
            with torch.no_grad():
                fresh.memo = None
                assert torch.allclose(keeps(ids, keeps.pack([]), head=head)[0], fresh(ids, fresh.pack([]), head=head)[0], atol=1e-4)


def test_the_task_stays_in_full():
    harness = agent()
    ids, done = torch.arange(1, 60)[None], harness.pack([])
    with torch.no_grad():
        cache, position = harness(ids, done, head=10)[1:]
    assert cache.get_seq_length() == 17 + 10 + 27 + 1 and position == 60
    assert harness.head([{"role": "system", "content": "s"}, {"role": "user", "content": "task"}, {"role": "user", "content": "x"}]) == 8


def test_server_speaks_the_openai_format():
    from fastapi.testclient import TestClient

    harness = agent()
    client = TestClient(create_app(harness), base_url="http://localhost")
    assert client.get("/v1/models").json()["data"][0]["id"] == "bitwalk"
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}], "max_tokens": 4}
    answer = client.post("/v1/chat/completions", json=body).json()
    assert answer["choices"][0]["message"]["role"] == "assistant" and answer["usage"]["prompt_tokens"] == 7
    assert answer["choices"][0]["finish_reason"] == "length"
    assert client.post("/v1/chat/completions", json=body, headers={"host": "evil.example"}).status_code == 400
    broken = [[], [{"content": "no role"}], [{"role": "assistant", "tool_calls": [{}]}]]
    assert [client.post("/v1/chat/completions", json={"messages": m}).status_code for m in broken] == [422, 400, 400]
    assert client.post("/v1/chat/completions", json=body | {"max_tokens": 0}).status_code == 422

    harness.generate = lambda *_: ('<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>', 3, False)
    lines = client.post("/v1/chat/completions", json=body | {"stream": True}).text.strip().split("\n\n")
    assert lines[-1] == "data: [DONE]"
    call = json.loads(lines[0][6:])["choices"][0]["delta"]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"command": "ls"}
    assert json.loads(lines[1][6:])["choices"][0]["finish_reason"] == "tool_calls"
    # A plain bash block becomes a tool call only for a client that offers the tool.
    harness.generate = lambda *_: ("```bash\nls\n```", 3, False)
    offered = body | {"tools": [{"type": "function", "function": {"name": "bash"}}]}
    said = [client.post("/v1/chat/completions", json=b).json()["choices"][0]["message"] for b in (body, offered)]
    assert "tool_calls" not in said[0] and json.loads(said[1]["tool_calls"][0]["function"]["arguments"])["command"] == "ls"
    harness.generate = lambda *_: ("```bash\nsubmit\n```", 3, False)
    assert client.post("/v1/chat/completions", json=offered).json()["choices"][0]["message"] == {"role": "assistant", "content": "Done."}
    assert client.post("/v1/chat/completions", json={}).status_code == 422
    assert plain({"role": "assistant", "content": None, "tool_calls": [call]})["tool_calls"][0]["function"]["arguments"] == {"command": "ls"}
    assert as_trained(plain({"role": "assistant", "tool_calls": [call]})) == {"role": "assistant", "content": "```bash\nls\n```"}
    assert as_trained({"role": "tool", "tool_call_id": "x", "content": "out"}) == {"role": "user", "content": "out"}
    assert tool_calls("<tool_call>broken</tool_call>")[1] == []
