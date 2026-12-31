"""Long-context memory as a small graph: a few key-value pairs per text chunk, joined by BitWalk edge codes."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from transformers import DynamicCache

from .codec import RoPEBitWalkCodec

RULE_BINDING, STATE_UPDATE, DEPENDENCY, NO_EDGE = range(4)


def heavy_hitters(attentions: tuple[Tensor, ...], mask: Tensor | None = None) -> Tensor:
    """(B, L): how much attention each token gets from all later ones, a mean over layers and heads (H2O, arXiv 2306.14048).

    H2O chooses for every head on its own; a node holds all heads of a token, so they vote together here.
    ``mask`` (B, L) takes the vote from padding.
    """
    votes = sum(a.float().mean(1) for a in attentions) / len(attentions)  # (B, asking, asked)
    return (votes if mask is None else votes * mask[..., None]).sum(1)


class KVNodeGraph(nn.Module):
    """Reads text chunk by chunk and keeps only the ``k`` key-value pairs per chunk that a learned gate scores highest.

    Chunks do not see each other. The very first token always stays as one extra node, because language models park
    unused attention there. Every node is linked to the most similar earlier node; the link is packed into an int64
    (relation, "was updated later" flag, distance in chunks, slot of the other node) and its rotary code is added to
    the node's keys and values.
    """

    def __init__(self, config, k: int = 8, edges: bool = True, d: int = 64, same: float = 0.5):
        super().__init__()
        self.k, self.edges, self.same = k, edges, same
        self.gate = nn.Sequential(nn.Linear(config.hidden_size, 64), nn.GELU(), nn.Linear(64, 1))
        self.codec = RoPEBitWalkCodec(d, 7)
        head = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.shape = config.num_hidden_layers, 2, config.num_key_value_heads, head  # 2: keys and values
        self.project = nn.Linear(d, torch.Size(self.shape).numel(), bias=False)
        nn.init.zeros_(self.project.weight)

    def read(self, body: nn.Module, ids: Tensor, chunk: int = 512, soft: bool = False, at_random: bool = False, mask: Tensor | None = None, begin: int = 0, by_attention: bool = False) -> tuple[Tensor, Tensor | None]:
        """(B, L) ids -> nodes (B, N, layers, 2, heads, head_dim) and, if ``soft``, their log weights (B, N).

        ``soft`` keeps every token but gives each chunk a total attention weight of ``k``, so the gate can learn from
        tokens it would drop. ``at_random`` is a control that ignores the gate. ``mask`` (B, L) is False
        for padding at the end of a chunk, which never becomes a node if the chunk has ``k`` real tokens. ``begin`` is
        where ``ids`` start in the full text; pass it to add chunks to nodes that were read before. ``by_attention`` scores
        tokens by the attention they get instead of the gate, which needs no training; load the model with
        ``attn_implementation="eager"`` for it, because the faster ones do not return attention.
        """
        if by_attention and (soft or at_random):
            raise ValueError("by_attention has no gate to train and is not random")
        nodes, weights = [], []
        for start in range(0, ids.shape[1], chunk):
            x = ids[:, start : start + chunk]
            position = torch.arange(begin + start, begin + start + x.shape[1], device=ids.device)[None]
            if native := getattr(body, "read", None):  # the C++ engine
                hidden, kv = native(x, begin + start)
            else:
                out = body(input_ids=x, position_ids=position, use_cache=True, output_attentions=by_attention)
                hidden = out.last_hidden_state
                kv = torch.stack([torch.stack([layer.keys, layer.values], 1) for layer in out.past_key_values.layers], 1)
                kv = kv.permute(0, 4, 1, 2, 3, 5)  # tokens first
            real = None if mask is None else mask[:, start : start + chunk]
            if by_attention:
                if not out.attentions or out.attentions[0] is None:
                    raise ValueError('by_attention needs a model with attn_implementation="eager"')
                score = heavy_hitters(out.attentions, real)
            else:
                score = self.gate(hidden.float()).squeeze(-1)
            if real is not None:
                score = score.masked_fill(~real, -torch.inf)
            if soft:
                weight = (self.k * score.softmax(-1)).clamp(1e-6, 1).log()
                weights.append(torch.cat([torch.zeros_like(weight[:, :1]), weight[:, 1:]], 1) if begin + start == 0 else weight)
                nodes.append(kv)
                continue
            score = torch.rand_like(score) if at_random else score
            if begin + start == 0:
                score = score.index_fill(1, torch.tensor([0], device=ids.device), torch.inf)
            keep = score.topk(self.k + (begin + start == 0), 1).indices.sort(1).values
            nodes.append(kv[torch.arange(len(x), device=ids.device)[:, None], keep])
        if soft:
            return torch.cat(nodes, 1), torch.cat(weights, 1)
        graph = torch.cat(nodes, 1)
        if self.edges:
            graph = graph + self.project(self.codec.encode(self.link(graph)[0])).unflatten(-1, self.shape).to(graph.dtype)
        return graph, None

    @torch.no_grad()
    def link(self, graph: Tensor) -> tuple[Tensor, Tensor]:
        """int64 edge code and index of the linked earlier node, both (B, N); the first node links to itself."""
        n = graph.shape[1]
        order = torch.arange(n, device=graph.device)
        chunk, slot = (order - 1).clamp(min=0) // self.k, (order - 1).clamp(min=0) % self.k
        v = graph[:, :, :, 1].flatten(2).float()
        v = nn.functional.normalize(v - v.mean(1, keepdim=True), dim=-1)
        likeness, other = (v @ v.mT).masked_fill(order[:, None] <= order, -torch.inf).max(-1)
        other[:, 0] = 0
        gap = chunk - chunk[other]
        relation = torch.where(gap == 0, RULE_BINDING, torch.where(likeness >= self.same, STATE_UPDATE, DEPENDENCY))
        relation[:, 0] = NO_EDGE
        updated = torch.zeros_like(relation).scatter_reduce(1, other, (relation == STATE_UPDATE).long(), "amax")
        symbols = [relation, updated, gap % 4, gap // 4 % 4, gap // 16 % 4, slot[other] % 4, slot[other] // 4]
        return self.codec.pack_int64(torch.stack(symbols, -1)), other

    @staticmethod
    def attach(graph: Tensor, q: int, weights: Tensor | None = None) -> tuple[DynamicCache, Tensor | None]:
        """The nodes as a cache, and the attention mask that ``q`` new tokens need if the nodes are weighted."""
        cache = DynamicCache()
        for i, layer in enumerate(graph.unbind(2)):
            cache.update(layer[:, :, 0].transpose(1, 2), layer[:, :, 1].transpose(1, 2), i)
        if weights is None:
            return cache, None
        own = torch.full((q, q), -torch.inf, device=graph.device).triu(1)
        return cache, torch.cat([weights[:, None].expand(-1, q, -1), own.expand(len(graph), -1, -1)], -1)[:, None].to(graph.dtype)

    @staticmethod
    def ask(model: nn.Module, graph: Tensor, query: Tensor, position: int, weights: Tensor | None = None) -> Tensor:
        """Next-token logits (B, vocabulary) after ``query``, whose first token stands at ``position`` in the full text."""
        cache, mask = KVNodeGraph.attach(graph, query.shape[1], weights)
        where = torch.arange(position, position + query.shape[1], device=query.device)[None]
        return model(input_ids=query, position_ids=where, past_key_values=cache, attention_mask=mask, logits_to_keep=1).logits[:, -1]
