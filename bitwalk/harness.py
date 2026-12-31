"""A small coding agent: the LLM writes one bash command per turn, a sandbox runs it, and old turns shrink to key-value nodes.

Only the newest 512 to 1,023 tokens stay in full. Everything older is read in 512-token chunks of which ``KVNodeGraph`` keeps
8 nodes each. What was already done (tests, look, edit) is packed as 2-bit moves into one int64 and enters as one soft token.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import DynamicCache

from .bridge import BitWalkSoftTokenBridge
from .codec import HALT, RoPEBitWalkCodec
from .kv_graph import KVNodeGraph

TEST, LOOK, EDIT = range(3)
SYSTEM = (
    "You fix a Python repository. Reply with exactly one bash command in a ```bash block. You then see its output. "
    "Run the tests with `pytest`. When all tests pass, reply with the command `submit`."
)


def sandbox(command: str, repo: Path, seconds: int = 30, limit: int = 200_000) -> str:
    """Runs bash in ``repo`` without network, without the home folder and with nothing else writable. Returns its output."""
    python = {str(Path(p).resolve()) for p in (sys.prefix, sys.base_prefix)}
    box = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr"]
    box += ["--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin"]
    box += ["--proc", "/proc", "--dev", "/dev", "--remount-ro", "/dev", "--size", "67108864", "--tmpfs", "/tmp", *(a for p in sorted(python) for a in ("--ro-bind", p, p))]
    box += ["--bind", str(repo), "/repo", "--chdir", "/repo", "--clearenv", "--setenv", "HOME", "/tmp"]
    box += ["--setenv", "PATH", f"{sys.prefix}/bin:/usr/bin", "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
    box += ["--setenv", "PYTEST_ADDOPTS", "-p no:cacheprovider"]
    # 2 GB of memory, files of at most 50 MB, 64 processes, and output cut inside the box so that it cannot fill our memory.
    script = f"ulimit -v 2000000 -f 50000 -u 64; exec 2>&1; {{ {command}\n}} | head -c {limit}"
    try:
        done = subprocess.run([*box, "bash", "-c", script], capture_output=True, timeout=seconds, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return f"stopped after {seconds} seconds"
    error = done.stderr.decode(errors="replace")
    if error.startswith("bwrap: "):
        raise RuntimeError(f"sandbox failed to start: {error.strip()}")
    return (done.stdout.decode(errors="replace") + error).strip() or "(no output)"


def command_of(reply: str) -> str | None:
    """The first bash block of a reply."""
    blocks = re.findall(r"^```(\w*)[^\n]*\n(.*?)```", reply, re.S | re.M)
    return next((code.strip() for name, code in blocks if name in ("", "bash", "sh", "shell")), None)


def kind(command: str) -> int:
    if "pytest" in command:
        return TEST
    # Not every > writes a file: 2>&1, 2>/dev/null and -> do not.
    return EDIT if re.search(r"sed -i|(?<![-=])>(?![>&]|\s*/dev/null)|\btee\b|\bpatch\b|\bgit apply\b", command) else LOOK


class BitWalkAgentHarness(nn.Module):
    """``compress=False`` is the plain agent: full key-value cache and no int64 token."""

    def __init__(self, model: nn.Module, tokenizer, k: int = 8, chunk: int = 512, compress: bool = True, d: int = 256):
        super().__init__()
        self.lm, self.tokenizer = [model], tokenizer  # in a list, so that the LLM is not a part of this module's state
        self.chunk, self.compress, self.at_random = chunk, compress, False
        self.memo: tuple | None = None  # (ids, what was kept of them) of the last turn
        self.engine = None  # a NativeEngine writes the replies of the compressed agent faster
        weight = model.get_input_embeddings().weight
        self.graph = KVNodeGraph(model.config, k, edges=False)
        self.codec = RoPEBitWalkCodec(d, 32, halt=True)
        self.bridge = BitWalkSoftTokenBridge(d, weight)
        self.to(weight.device)

    def prompt(self, messages: list[dict], tools: list[dict] | None = None) -> Tensor:
        text = self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.lm[0].device)

    def pack(self, commands: list[str]) -> Tensor:
        """What the last 31 commands did, as one int64 that ends in HALT."""
        done = [kind(c) for c in commands][-31:]
        return self.codec.pack_int64(torch.tensor([done + [HALT] * (32 - len(done))], device=self.codec.shifts.device))

    def head(self, messages: list[dict]) -> int:
        """Tokens up to the end of the task, which are never compressed: numbers in the instructions do not survive it."""
        first = next((i for i, m in enumerate(messages) if m["role"] == "user"), 0)
        return min(self.prompt(messages[: first + 1]).shape[1], self.chunk)

    def old(self, ids: Tensor, soft: bool = False) -> tuple[Tensor, Tensor | None]:
        """Nodes of finished chunks. They never change, so outside training only the new chunks are read."""
        body = self.engine or self.lm[0].get_decoder()
        if torch.is_grad_enabled():
            return self.graph.read(body, ids, self.chunk, soft, self.at_random)
        done, nodes = self.memo or (ids[:, :0], None)
        n = done.shape[1]
        if n > ids.shape[1] or not torch.equal(done, ids[:, :n]):
            n, nodes = 0, None
        if n < ids.shape[1]:
            new = self.graph.read(body, ids[:, n:], self.chunk, at_random=self.at_random, begin=n)[0]
            nodes = new if nodes is None else torch.cat([nodes, new], 1)
        self.memo = ids, nodes
        return nodes, None

    def forward(self, ids: Tensor, done: Tensor, reply: Tensor | None = None, soft: bool = False, head: int = 0) -> tuple[Tensor, DynamicCache, int]:
        """Logits for the first token after the prompt (1, L) and after each token of ``reply``; also the cache and next position."""
        model, length = self.lm[0], ids.shape[1]
        embed = model.get_input_embeddings()
        cut = max(0, length - self.chunk) // self.chunk * self.chunk if self.compress else 0
        head = min(head, cut)
        where = torch.cat([torch.arange(head), torch.arange(cut, length + self.compress + (0 if reply is None else reply.shape[1]))])
        x, cache, mask = embed(torch.cat([ids[:, :head], ids[:, cut:]], 1)), DynamicCache(), None
        if self.compress:
            x = torch.cat([x, self.bridge(self.codec.encode(done)).to(x.dtype)], 1)
        elif not torch.is_grad_enabled() and self.memo:  # the full agent keeps its cache from turn to turn
            before, cache = self.memo
            n = min(before.shape[1], length - 1)
            same = int((before[0, :n] == ids[0, :n]).long().cumprod(0).sum())
            if same < cache.get_seq_length():
                cache.crop(same - cache.get_seq_length())
            x, where = x[:, same:], where[same:]
        keep = 1
        if reply is not None:
            x, keep = torch.cat([x, embed(reply)], 1), 1 + reply.shape[1]
        if cut:
            nodes, weights = self.old(ids[:, :cut], soft)
            cache, mask = KVNodeGraph.attach(nodes, x.shape[1], weights)
        out = model(inputs_embeds=x, position_ids=where[None].to(ids.device), past_key_values=cache, attention_mask=mask, use_cache=True, logits_to_keep=keep)
        return out.logits, out.past_key_values, int(where[-1]) + 1

    def write(self, ids: Tensor, done: Tensor, head: int, most: int) -> list[int]:
        """``forward`` and the greedy loop, by the C++ engine."""
        length = ids.shape[1]
        cut = max(0, length - self.chunk) // self.chunk * self.chunk
        head = min(head, cut)
        x = self.lm[0].get_input_embeddings()(torch.cat([ids[:, :head], ids[:, cut:]], 1))
        x = torch.cat([x, self.bridge(self.codec.encode(done)).to(x.dtype)], 1)
        where = torch.cat([torch.arange(head), torch.arange(cut, length + 1)]).to(ids.device)
        return self.engine.write(x, where, self.old(ids[:, :cut])[0] if cut else None, most, self.tokenizer.eos_token_id)

    @torch.no_grad()
    def generate(self, messages: list[dict], commands: list[str] = (), max_new: int = 256, tools: list[dict] | None = None) -> tuple[str, int, bool]:
        """Greedy reply, the length of the prompt in tokens, and whether the reply was cut off at ``max_new``."""
        ids, made = self.prompt(messages, tools), []
        if self.engine and self.compress:
            made = self.write(ids, self.pack(commands), self.head(messages), max_new)
            return self.tokenizer.decode(made, skip_special_tokens=True), ids.shape[1], made[-1] != self.tokenizer.eos_token_id
        logits, cache, position = self(ids, self.pack(commands), head=self.head(messages))
        for _ in range(max_new):
            made.append(int(logits[0, -1].argmax()))
            if made[-1] == self.tokenizer.eos_token_id:
                break
            where = torch.tensor([[position]], device=ids.device)
            logits = self.lm[0](input_ids=ids.new_tensor([made[-1:]]), position_ids=where, past_key_values=cache, use_cache=True).logits
            position += 1
        if not self.compress:
            self.memo = torch.cat([ids, ids.new_tensor([made])], 1)[:, : cache.get_seq_length()], cache
        return self.tokenizer.decode(made, skip_special_tokens=True), ids.shape[1], made[-1] != self.tokenizer.eos_token_id

    def run(self, task: str, repo: Path, turns: int = 8) -> dict:
        """Works on ``repo`` until the model submits or the turns run out."""
        self.memo = None  # the weights may have changed since the last run
        messages, commands, longest = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}], [], 0
        for _ in range(turns):
            reply, length, _ = self.generate(messages, commands)
            longest = max(longest, length)
            command = command_of(reply)
            messages.append({"role": "assistant", "content": reply})
            if command == "submit":
                break
            commands.append(command or "")
            output = sandbox(command, repo) if command else "Reply with one command in a ```bash block."
            messages.append({"role": "user", "content": output})
        return {"messages": messages, "commands": commands, "tokens": longest, "submitted": command == "submit"}
