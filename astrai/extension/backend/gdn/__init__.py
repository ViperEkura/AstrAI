"""Gated DeltaNet operator family: chunked prefill/training, varlen, and decode step."""

from astrai.extension.backend.gdn.chunk import (
    DEFAULT_CHUNK_SIZE,
    GDNDispatcher,
    GDNSpec,
    _cuda_capable,
    _cuda_chunked,
    _from_heads,
    _normalize_and_scale,
    _to_heads_fp32,
    _torch_chunked,
    chunk_from_prepared,
    gdn_chunk,
    l2norm,
)
from astrai.extension.backend.gdn.step import (
    _MAX_STEP_KEY_DIM,
    GDNStepDispatcher,
    GDNStepSpec,
    _cuda_step,
    _step_cuda_capable,
    _torch_step,
    delta_rule_step,
    gdn_step,
)
from astrai.extension.backend.gdn.varlen import (
    chunk_gated_delta_rule_varlen,
    gdn_chunk_varlen,
    recurrent_gated_delta_rule,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "GDNDispatcher",
    "GDNSpec",
    "GDNStepDispatcher",
    "GDNStepSpec",
    "chunk_from_prepared",
    "chunk_gated_delta_rule_varlen",
    "delta_rule_step",
    "gdn_chunk",
    "gdn_chunk_varlen",
    "gdn_step",
    "l2norm",
    "recurrent_gated_delta_rule",
]
