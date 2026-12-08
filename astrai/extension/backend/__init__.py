"""Backend selection, fallbacks, and execution policies."""

from astrai.extension.backend.attention import (
    AttentionDispatcher,
    AttentionSpec,
    attention,
)
from astrai.extension.backend.gdn import (
    GDNDispatcher,
    GDNSpec,
    GDNStepDispatcher,
    GDNStepSpec,
    chunk_from_prepared,
    gdn_chunk,
    gdn_chunk_varlen,
    gdn_step,
)
from astrai.extension.backend.mla import (
    MLAAbsorbDispatcher,
    MLAAbsorbSpec,
    MLADispatcher,
    MLASpec,
    mla_absorb_step,
    mla_attention,
)
from astrai.extension.backend.newton_schulz import newton_schulz, symm_out, syrk_out
from astrai.extension.backend.rotary import apply_rotary_emb
from astrai.extension.backend.swiglu import swiglu

__all__ = [
    "apply_rotary_emb",
    "newton_schulz",
    "symm_out",
    "syrk_out",
    "swiglu",
    "AttentionDispatcher",
    "AttentionSpec",
    "attention",
    "GDNDispatcher",
    "GDNSpec",
    "GDNStepDispatcher",
    "GDNStepSpec",
    "chunk_from_prepared",
    "gdn_chunk",
    "gdn_chunk_varlen",
    "gdn_step",
    "MLAAbsorbDispatcher",
    "MLAAbsorbSpec",
    "MLADispatcher",
    "MLASpec",
    "mla_absorb_step",
    "mla_attention",
]
