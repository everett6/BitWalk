"""Builds the C++ engine and hands it the weights of a Qwen2 model. It needs g++ and ninja; the first start compiles for about a minute."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import torch
from torch import Tensor, nn


@cache
def library():
    from torch.utils.cpp_extension import load

    return load(name="bitwalk_engine", sources=[str(Path(__file__).with_name("engine.cpp"))], extra_cflags=["-O3"])


class NativeEngine:
    """The same words as ``model`` (Qwen2, LoRA already merged), with everything that happens per token in C++."""

    @torch.no_grad()
    def __init__(self, model: nn.Module):
        config, body = model.config, model.get_decoder()
        rope = getattr(config, "rope_parameters", None) or {"rope_theta": config.rope_theta}
        if config.model_type != "qwen2" or rope.get("rope_type", "default") != "default":
            raise ValueError("the C++ engine only knows Qwen2 with plain rotary positions")
        if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
            raise ValueError("the C++ engine needs the output layer to share the input embedding")
        layers = []
        for layer in body.layers:
            a, m = layer.self_attn, layer.mlp
            qkv = a.q_proj, a.k_proj, a.v_proj
            layers.append([
                torch.cat([p.weight for p in qkv]), torch.cat([p.bias for p in qkv]), a.o_proj.weight,
                torch.cat([m.gate_proj.weight, m.up_proj.weight]), m.down_proj.weight,
                layer.input_layernorm.weight, layer.post_attention_layernorm.weight,
            ])  # fmt: skip
        self.engine = library().Engine(
            model.get_input_embeddings().weight.detach(), body.norm.weight.detach(), [[w.detach() for w in layer] for layer in layers],
            config.num_attention_heads, config.num_key_value_heads, config.rms_norm_eps, rope["rope_theta"], config.max_position_embeddings,
        )  # fmt: skip

    def read(self, ids: Tensor, begin: int) -> tuple[Tensor, Tensor]:
        """(1, L) ids -> last hidden states (1, L, d) and keys and values (1, L, layers, 2, heads, head_dim)."""
        hidden, kv = self.engine.read(ids[0], begin)
        return hidden[None], kv[None]

    def write(self, x: Tensor, where: Tensor, nodes: Tensor | None, most: int, end: int) -> list[int]:
        """Greedy ids after the embeddings (1, L, d) at positions ``where`` (L), with ``end`` as the last one if it came."""
        return self.engine.write(x[0], where, None if nodes is None else nodes[0], most, end)
