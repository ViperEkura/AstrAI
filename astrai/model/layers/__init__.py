"""Pure neural-network layer building blocks with zero upward dependencies."""

from astrai.model.layers.attention import (
    GDN,
    GQA,
    MLA,
    AttnFactory,
    BaseAttention,
    Conv1d,
    GDNState,
    split_kv_b_projection,
)
from astrai.model.layers.embedding import Embedding
from astrai.model.layers.ffn import (
    MLP,
    BaseFFN,
    DeepSeekMoE,
    FFNFactory,
    FFNOutput,
    RouterStats,
)
from astrai.model.layers.initialization import should_initialize, skip_parameter_init
from astrai.model.layers.linear import Linear, LinearCrossEntropyHead
from astrai.model.layers.norm import RMSNorm
from astrai.model.layers.rope import (
    ROPE_SCALING_TYPES,
    RotaryEmbedding,
    get_rotary_emb,
    ntk_base,
)
from astrai.model.layers.vision import (
    DeepStack,
    PatchEmbed,
    Projector,
    SpatialMerge,
    VisionAttention,
    VisionBlock,
    VisionMLP,
    VisionRotaryEmbedding,
    VisionTower,
    scatter_visual_embeddings,
)

__all__ = [
    "AttnFactory",
    "BaseAttention",
    "BaseFFN",
    "Conv1d",
    "DeepSeekMoE",
    "DeepStack",
    "Embedding",
    "FFNFactory",
    "FFNOutput",
    "GDN",
    "GDNState",
    "GQA",
    "Linear",
    "LinearCrossEntropyHead",
    "MLA",
    "MLP",
    "PatchEmbed",
    "Projector",
    "RMSNorm",
    "ROPE_SCALING_TYPES",
    "RotaryEmbedding",
    "RouterStats",
    "SpatialMerge",
    "VisionAttention",
    "VisionBlock",
    "VisionMLP",
    "VisionRotaryEmbedding",
    "VisionTower",
    "get_rotary_emb",
    "ntk_base",
    "scatter_visual_embeddings",
    "should_initialize",
    "skip_parameter_init",
    "split_kv_b_projection",
]
