"""Compatibility re-exports for MLA operators and weight absorption.

Operators live in :mod:`astrai.extension.backend.mla` and weight algebra lives
in :mod:`astrai.model.components.attention.mla`.
"""

from astrai.extension.backend.mla import mla_absorb_step, mla_attention
from astrai.model.components.attention.mla import (
    absorb_query,
    fold_output_projection,
    latent_attention,
    split_kv_b_projection,
)

__all__ = [
    "absorb_query",
    "fold_output_projection",
    "latent_attention",
    "mla_absorb_step",
    "mla_attention",
    "split_kv_b_projection",
]
