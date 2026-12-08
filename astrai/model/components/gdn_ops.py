"""Compatibility re-exports for Gated DeltaNet operators.

Canonical implementations live in :mod:`astrai.extension.backend.gdn`.
"""

from astrai.extension.backend.gdn import (
    DEFAULT_CHUNK_SIZE,
    _from_heads,
    _normalize_and_scale,
    _to_heads_fp32,
    chunk_gated_delta_rule_varlen,
    delta_rule_step,
    l2norm,
    recurrent_gated_delta_rule,
)
from astrai.extension.backend.gdn import (
    gdn_chunk as chunk_gated_delta_rule,
)
from astrai.extension.backend.gdn import (
    gdn_step as recurrent_gated_delta_rule_step,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_varlen",
    "l2norm",
    "recurrent_gated_delta_rule",
    "recurrent_gated_delta_rule_step",
]
