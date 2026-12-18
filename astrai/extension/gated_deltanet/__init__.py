"""Gated DeltaNet operators."""

from astrai.extension.gated_deltanet.chunk import (
    DEFAULT_CHUNK_SIZE,
    chunk_from_prepared,
    gdn_chunk,
    gdn_dispatcher,
    gdn_fwd,
    l2norm,
)
from astrai.extension.gated_deltanet.rule import gdn
from astrai.extension.gated_deltanet.step import (
    delta_rule_step,
    gdn_step,
    gdn_step_dispatcher,
)
from astrai.extension.gated_deltanet.varlen import (
    chunk_gated_delta_rule_varlen as gdn_chunk_varlen,
)
from astrai.extension.gated_deltanet.varlen import recurrent_gated_delta_rule

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "chunk_from_prepared",
    "delta_rule_step",
    "gdn",
    "gdn_chunk",
    "gdn_chunk_varlen",
    "gdn_dispatcher",
    "gdn_fwd",
    "gdn_step",
    "gdn_step_dispatcher",
    "l2norm",
    "recurrent_gated_delta_rule",
]
