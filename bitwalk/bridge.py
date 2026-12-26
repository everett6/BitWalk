"""Module 3, phase 1: turns a walk vector into one soft token that the LLM is forced to read."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .codec import RoPEBitWalkCodec


class BitWalkSoftTokenBridge(nn.Module):
    """MLP adapter whose output norm matches the LLM's mean token-embedding norm."""

    def __init__(self, d_latent: int, embedding_weight: Tensor, hidden: int = 1024):
        super().__init__()
        d_llm = embedding_weight.shape[1]
        self.mlp = nn.Sequential(nn.Linear(d_latent, hidden), nn.GELU(), nn.Linear(hidden, d_llm))
        self.register_buffer("target_norm", embedding_weight.detach().float().norm(dim=-1).mean())

    def forward(self, v: Tensor) -> Tensor:
        """(B, d_latent) -> (B, 1, d_llm) in float32."""
        return (F.normalize(self.mlp(v.float()), dim=-1) * self.target_norm).unsqueeze(1)


def splice_soft_token(embeds: Tensor, soft: Tensor, pos: int) -> Tensor:
    """Inserts soft tokens (B, n, d) into (B, L, d) before position ``pos``."""
    return torch.cat([embeds[:, :pos], soft.to(embeds.dtype), embeds[:, pos:]], 1)


def _kl_sum(logits_p: Tensor, logits_q: Tensor) -> Tensor:
    lp, lq = logits_p.float().log_softmax(-1), logits_q.float().log_softmax(-1)
    return 0.5 * ((lp.exp() - lq.exp()) * (lp - lq)).sum()


def symmetric_kl(logits_p: Tensor, logits_q: Tensor) -> Tensor:
    """Mean over rows of (KL(P||Q) + KL(Q||P)) / 2."""
    # Row chunks with recomputation: vocabulary-sized rows of long answers would not fit in 12 GB otherwise.
    pairs = zip(logits_p.split(128), logits_q.split(128))
    return sum(checkpoint(_kl_sum, p, q, use_reentrant=False) for p, q in pairs) / len(logits_p)


def corrupt_paths(paths: Tensor) -> Tensor:
    """Gives every row another row's path; a row that would keep its own path has one move changed."""
    rolled = paths.roll(1, 0)
    return torch.where(rolled == paths, paths ^ 1, rolled)


def forced_latent_alignment_step(
    llm: nn.Module,
    bridge: BitWalkSoftTokenBridge,
    codec: RoPEBitWalkCodec,
    paths: Tensor,
    input_ids: Tensor,
    labels: Tensor,
    attention_mask: Tensor | None = None,
    soft_pos: int = 0,
    lambda_kl: float = 0.1,
    kl_cap: float = 2.0,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Tensor]:
    """CE on the clean path minus ``lambda_kl * min(kl_cap, KL(clean, corrupted))``.

    ``input_ids`` must already have the clue removed, so the soft token is the only source of it.
    ``labels`` align with ``input_ids`` and use -100 for ignored positions. Steps the optimizer if given.
    """
    embeds = llm.get_input_embeddings()(input_ids)
    mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    ones, ignore = mask.new_ones(len(mask), 1), labels.new_full((len(labels), 1), -100)
    mask = torch.cat([mask[:, :soft_pos], ones, mask[:, soft_pos:]], 1)
    labels = torch.cat([labels[:, :soft_pos], ignore, labels[:, soft_pos:]], 1)

    soft = bridge(codec.encode(torch.cat([paths, corrupt_paths(paths)])))
    batch = splice_soft_token(embeds.repeat(2, 1, 1), soft, soft_pos)
    # Only the span from the first answer token on needs vocabulary-sized logits.
    span = labels.shape[1] - int((labels != -100).any(0).int().argmax()) + 1
    logits = llm(
        inputs_embeds=batch, attention_mask=mask.repeat(2, 1), use_cache=False, logits_to_keep=span
    ).logits
    clean, corrupt = logits[:, :-1].chunk(2)
    labels = labels[:, -span:]
    keep = labels[:, 1:] != -100
    clean, corrupt = clean[keep].float(), corrupt[keep].float()

    ce = F.cross_entropy(clean, labels[:, 1:][keep])
    kl = symmetric_kl(clean, corrupt)
    loss = ce - lambda_kl * kl.clamp(max=kl_cap)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for g in optimizer.param_groups for p in g["params"]]
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
    return {"loss": loss, "ce": ce.detach(), "kl": kl.detach()}
