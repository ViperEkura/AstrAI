"""Compatibility re-exports for vision-tower components.

Canonical implementations live in :mod:`astrai.model.components.vision`.
"""

from astrai.model.components.vision import (
    MLP,
    VISION_ACTIVATIONS,
    DeepStack,
    PatchEmbed,
    Projector,
    SpatialMerge,
    VisionAttention,
    VisionBlock,
    VisionFactory,
    VisionRotaryEmbedding,
    VisionTower,
    activation,
    mrope_positions,
    scatter_visual_embeddings,
)

__all__ = [
    "VISION_ACTIVATIONS",
    "DeepStack",
    "MLP",
    "PatchEmbed",
    "Projector",
    "SpatialMerge",
    "VisionAttention",
    "VisionBlock",
    "VisionFactory",
    "VisionRotaryEmbedding",
    "VisionTower",
    "activation",
    "mrope_positions",
    "scatter_visual_embeddings",
]
