"""BitWalk: packed 2-bit walks as a latent planning channel for language models."""

from .bridge import BitWalkSoftTokenBridge, forced_latent_alignment_step
from .codec import CODEBOOKS, RoPEBitWalkCodec, Stacked25DConnector, Step0Router
from .engram import ArtificialEngramModule
from .hypernet import RecurrentBitWalkHyperContext, ZeroBloatBitWalkHyperAdapter, build_svd_kitchen_basis
from .kv_graph import KVNodeGraph
from .latent_tree import BitWalkTreeReasoner, LatentValueHead, ThoughtQuantizerHead
from .rubric_planner import RubricCritic
from .rl import LatentBitWalkGRUProposer, ReplayGoals, evolve, grpo_rl_step
from .swarm import LatentAgentSwarm, SubtractiveMatrixGrader, SwarmRoPECodec
from .unified_engine import HybridTokenLatentRunner, SketchBridgeArchitect

__all__ = [
    "CODEBOOKS",
    "ArtificialEngramModule",
    "BitWalkSoftTokenBridge",
    "BitWalkTreeReasoner",
    "HybridTokenLatentRunner",
    "KVNodeGraph",
    "LatentAgentSwarm",
    "LatentBitWalkGRUProposer",
    "LatentValueHead",
    "RecurrentBitWalkHyperContext",
    "ReplayGoals",
    "RoPEBitWalkCodec",
    "RubricCritic",
    "SketchBridgeArchitect",
    "Stacked25DConnector",
    "Step0Router",
    "SubtractiveMatrixGrader",
    "SwarmRoPECodec",
    "ThoughtQuantizerHead",
    "ZeroBloatBitWalkHyperAdapter",
    "build_svd_kitchen_basis",
    "evolve",
    "forced_latent_alignment_step",
    "grpo_rl_step",
]
