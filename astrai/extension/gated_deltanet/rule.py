"""Unified Python entry for the Gated DeltaNet operator."""

from __future__ import annotations

from typing import Optional, Tuple

from torch import Tensor

from astrai.extension.gated_deltanet.chunk import DEFAULT_CHUNK_SIZE, gdn_chunk
from astrai.extension.gated_deltanet.step import gdn_step
from astrai.extension.gated_deltanet.varlen import chunk_gated_delta_rule_varlen


def gdn(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    cu_seqlens=None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Run the gated delta rule over a dense batch, packed segments or one token.

    ``[B, T, H, D]`` tokens with ``[B, T, H]`` gates use the chunked operator;
    ``cu_seqlens`` selects the packed-document path (each document starts from
    a zero state).  ``[B, H, D]`` tokens with ``[B, H]`` gates are one decode
    step and require ``initial_state``; the returned state is always present for
    that form.  The state is float32 and has shape ``[B, H, K, V]`` (packed
    calls return one state per document when ``output_final_state`` is set).
    """
    if query.dim() == 4 and g.dim() == 3:
        if cu_seqlens is not None:
            if initial_state is not None:
                raise ValueError(
                    "packed Gated DeltaNet does not take initial_state; segments start from zero"
                )
            return chunk_gated_delta_rule_varlen(
                query,
                key,
                value,
                g,
                beta,
                cu_seqlens,
                chunk_size=chunk_size,
                output_final_state=output_final_state,
            )
        return gdn_chunk(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
    if query.dim() == 3 and g.dim() == 2:
        if cu_seqlens is not None or chunk_size != DEFAULT_CHUNK_SIZE:
            raise ValueError(
                "single-token Gated DeltaNet takes no cu_seqlens or chunk_size"
            )
        if initial_state is None:
            raise ValueError("single-token Gated DeltaNet requires an initial_state")
        return gdn_step(query, key, value, g, beta, initial_state)
    raise ValueError(
        "Gated DeltaNet expects [B, T, H, D] tokens with [B, T, H] gates "
        "or [B, H, D] tokens with [B, H] gates"
    )


__all__ = ["gdn"]
