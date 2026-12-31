"""OpenAI-compatible server on localhost for stock OpenCode. It only writes replies; OpenCode runs the tools itself.

    .venv/bin/python -m bitwalk.server --checkpoint checkpoints/harness_coding/harness.pt
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .harness import SYSTEM, BitWalkAgentHarness, command_of

NAME = "bitwalk"


class ChatRequest(BaseModel):
    messages: list[dict[str, Any]] = Field(min_length=1)
    model: str = NAME
    stream: bool = False
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    tools: list[dict[str, Any]] | None = None


def plain(message: dict) -> dict:
    """Content parts to text, and tool arguments to objects, as chat templates expect."""
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(p.get("text") or "" for p in content)
    out = message | {"role": message["role"], "content": content}
    if message.get("tool_calls"):
        out["tool_calls"] = [{"type": "function", "function": f | {"arguments": arguments(f)}} for f in (c["function"] for c in message["tool_calls"])]
    return out


def arguments(function: dict) -> Any:
    try:
        return json.loads(function["arguments"])
    except (TypeError, ValueError):
        return function["arguments"]


def as_trained(message: dict) -> dict:
    """bash calls and their results in the words the checkpoint was trained on: a ```bash block, then the output from the user."""
    calls = message.get("tool_calls") or []
    if message["role"] == "tool":
        return {"role": "user", "content": message["content"]}
    if calls and calls[0]["function"]["name"] == "bash" and isinstance(calls[0]["function"]["arguments"], dict):
        return {"role": "assistant", "content": f"```bash\n{calls[0]['function']['arguments'].get('command', '')}\n```"}
    return message


def tool_calls(text: str) -> tuple[str, list[dict]]:
    """Splits a reply into its text and its well-formed <tool_call> blocks."""
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try:
            call = json.loads(block)
            function = {"name": call["name"], "arguments": json.dumps(call.get("arguments", {}))}
        except (ValueError, KeyError, TypeError):
            continue
        calls.append({"index": len(calls), "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": function})
    return (re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip() if calls else text), calls


def create_app(harness: BitWalkAgentHarness) -> FastAPI:
    app, one_at_a_time = FastAPI(title="BitWalk"), threading.Lock()
    # Another website could point its own name at this computer and read the replies.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/v1/models")
    def models() -> dict:
        return {"object": "list", "data": [{"id": NAME, "object": "model", "created": 0, "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def chat(request: ChatRequest):
        try:
            messages = [plain(m) for m in request.messages]
        except (KeyError, TypeError, AttributeError) as e:
            raise HTTPException(400, f"malformed message: {e!r}") from e
        ran = [c["function"]["arguments"] for m in messages for c in m.get("tool_calls") or []]
        commands = [str(a.get("command", "")) if isinstance(a, dict) else str(a) for a in ran]
        most = min(request.max_completion_tokens or request.max_tokens or 512, 2048)
        bash = any(t.get("function", {}).get("name") == "bash" for t in request.tools or [])
        if bash:
            # The client's own system prompt is dropped: with another one than in training, the checkpoint stops after one turn.
            messages = [{"role": "system", "content": SYSTEM}] + [as_trained(m) for m in messages if m["role"] != "system"]
        with one_at_a_time:
            text, length, cut = harness.generate(messages, commands, most, None if bash else request.tools)
        text, calls = tool_calls(text)
        # The trained checkpoint writes a ```bash block, but clients only run tool calls.
        if bash and command_of(text) == "submit":  # the checkpoint's word for "finished", not a program
            text = "Done."
        elif bash and not calls and (command := command_of(text)):
            call = {"name": "bash", "arguments": {"command": command, "description": "Run a command"}}
            text, calls = tool_calls(f"<tool_call>{json.dumps(call)}</tool_call>")
        made = len(harness.tokenizer(text).input_ids)
        message = {"role": "assistant", "content": text} | ({"tool_calls": calls} if calls else {})
        end = "tool_calls" if calls else "length" if cut else "stop"
        base = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": NAME}
        usage = {"prompt_tokens": length, "completion_tokens": made, "total_tokens": length + made}
        if not request.stream:
            choice = {"index": 0, "message": message, "finish_reason": end}
            return base | {"object": "chat.completion", "choices": [choice], "usage": usage}

        def events():
            # shortcut: the whole reply arrives as one piece; stream token by token once replies get long.
            for delta, reason in ((message, None), ({}, end)):
                choice = {"index": 0, "delta": delta, "finish_reason": reason}
                yield f"data: {json.dumps(base | {'object': 'chat.completion.chunk', 'choices': [choice], 'usage': usage if reason else None})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def load(checkpoint: str, native: bool = True) -> BitWalkAgentHarness:
    """The trained harness on the GPU. ``native`` writes replies with the C++ engine."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    state = torch.load(checkpoint, map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained(state["model_id"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(state["model_id"], dtype=torch.bfloat16, local_files_only=True).to("cuda")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"), adapter_name="harness")
    model.load_state_dict(state["lora"], strict=False)
    model.eval()
    if native:
        from .engine import NativeEngine

        model = model.merge_and_unload()
        engine = NativeEngine(model)
        del model.get_decoder().layers[:]  # the engine has its own copy
    harness = BitWalkAgentHarness(model, tokenizer)
    harness.load_state_dict(state["memory"])
    if native:
        harness.engine = engine
    return harness


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/harness_coding/harness.pt", help="made by scripts/bench_harness_coding.py")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--python", action="store_true", help="use transformers instead of the C++ engine")
    args = parser.parse_args()
    uvicorn.run(create_app(load(args.checkpoint, not args.python)), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
