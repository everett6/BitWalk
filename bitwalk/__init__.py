"""BitWalk: packed 2-bit walks as a latent planning channel for language models."""

from .bridge import BitWalkSoftTokenBridge, forced_latent_alignment_step
from .codec import CODEBOOKS, RoPEBitWalkCodec, Stacked25DConnector, Step0Router
from .engram import ArtificialEngramModule
from .fsq_language import LearnedBitWalkFSQ
from .harness import BitWalkAgentHarness
from .hypernet import RecurrentBitWalkHyperContext, ZeroBloatBitWalkHyperAdapter, build_svd_kitchen_basis
from .kv_graph import KVNodeGraph
from .latent_tree import BitWalkTreeReasoner, LatentValueHead, ThoughtQuantizerHead
from .rubric_planner import RubricCritic
from .rl import LatentBitWalkGRUProposer, ReplayGoals, evolve, grpo_rl_step
from .semantic_codec import SemanticCodec
from .stacked_25d import Stacked25DReasoner
from .swarm import LatentAgentSwarm, LatentSwarmOrchestrator, SubtractiveMatrixGrader, SwarmRoPECodec
from .thinking_core import BitWalkThinkingCore
from .unified_cell import CellStepOutput, DesignDCache, UnifiedBitWalkCell, UnifiedOutput, UnifiedQwenDesignD
from .unified_engine import HybridTokenLatentRunner, SketchBridgeArchitect

__all__ = [
    "CODEBOOKS",
    "ArtificialEngramModule",
    "BitWalkAgentHarness",
    "BitWalkSoftTokenBridge",
    "BitWalkThinkingCore",
    "BitWalkTreeReasoner",
    "CellStepOutput",
    "DesignDCache",
    "HybridTokenLatentRunner",
    "KVNodeGraph",
    "LatentAgentSwarm",
    "LatentBitWalkGRUProposer",
    "LatentSwarmOrchestrator",
    "LatentValueHead",
    "LearnedBitWalkFSQ",
    "RecurrentBitWalkHyperContext",
    "ReplayGoals",
    "RoPEBitWalkCodec",
    "RubricCritic",
    "SemanticCodec",
    "SketchBridgeArchitect",
    "Stacked25DConnector",
    "Stacked25DReasoner",
    "Step0Router",
    "SubtractiveMatrixGrader",
    "SwarmRoPECodec",
    "ThoughtQuantizerHead",
    "UnifiedBitWalkCell",
    "UnifiedOutput",
    "UnifiedQwenDesignD",
    "ZeroBloatBitWalkHyperAdapter",
    "build_svd_kitchen_basis",
    "evolve",
    "forced_latent_alignment_step",
    "grpo_rl_step",
]
