"""Variable-length packed Gated DeltaNet composition and recurrent reference."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from astrai.extension.gated_deltanet.chunk import (
    DEFAULT_CHUNK_SIZE,
    _from_heads,
    _normalize_and_scale,
    _to_heads_fp32,
    gdn_chunk,
)
from astrai.extension.gated_deltanet.step import delta_rule_step


def _gdn_chunk_varlen_torch(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    cu_seqlens,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    output_final_state: bool = False,
    initial_state: Optional[Tensor] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Torch fallback for packed documents, each from its own (or zero) state.

    The fused CUDA path consumes ``cu_seqlens`` natively and never materializes
    the rectangular padded batch. This fallback keeps the same contract for
    unsupported dtypes/shapes: segments are gathered into a padded batch and
    evaluated in one chunked pass, so the cost is one call over
    ``documents x longest`` rather than one call per document. Padding is inert:
    a padded row carries a zero gate and a zero write, and its state is dropped
    with the segment.

    Args:
        query/key/value: ``[B, T, H, D]`` packed tokens.
        g/beta: ``[B, T, H]``.
        cu_seqlens: ``documents + 1`` offsets into the token axis.
        chunk_size: as :func:`chunk_gated_delta_rule`.
        output_final_state: also return ``[B, documents, H, K, V]``.
        initial_state: optional ``[B, documents, H, K, V]`` float32.

    Returns:
        ``(output [B, T, H, V], final_state or None)``.
    """
    offsets = [int(offset) for offset in cu_seqlens]
    if len(offsets) < 2:
        raise ValueError("cu_seqlens must carry at least one segment")
    if offsets[0] != 0 or offsets[-1] != query.shape[1]:
        raise ValueError("cu_seqlens must start at zero and end at the token count")
    if any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("cu_seqlens must be non-decreasing")

    batch, _, heads, key_dim = key.shape
    value_dim = value.shape[-1]
    lengths = [b - a for a, b in zip(offsets, offsets[1:])]
    documents = len(lengths)
    longest = max(lengths) if lengths else 0
    if initial_state is not None:
        expected = (batch, documents, heads, key_dim, value_dim)
        if (
            initial_state.shape != expected
            or initial_state.dtype != torch.float32
            or initial_state.device != value.device
        ):
            raise ValueError(
                "packed initial_state must be [B, documents, H, K, V] float32"
            )
    if longest == 0:
        final_state = (
            initial_state.clone()
            if initial_state is not None
            else torch.zeros(
                batch, documents, heads, key_dim, value_dim, device=value.device
            )
        )
        return torch.zeros_like(value), (final_state if output_final_state else None)

    def _padded(source: Tensor) -> Tensor:
        """``[B, T, ...]`` → ``[B, documents, longest, ...]``, zero padded."""
        shape = (batch, documents, longest, *source.shape[2:])
        padded = source.new_zeros(shape)
        for index, (start, length) in enumerate(zip(offsets, lengths)):
            if length:
                padded[:, index, :length] = source[:, start : start + length]
        return padded, shape

    padded_q, _ = _padded(query)
    padded_k, _ = _padded(key)
    padded_v, (_, _, _, _, v_width) = _padded(value)
    padded_g, _ = _padded(g)
    padded_beta, _ = _padded(beta)

    flat = lambda x: x.reshape(batch * documents, longest, *x.shape[3:])  # noqa: E731
    flat_state = (
        initial_state.reshape(batch * documents, heads, key_dim, value_dim)
        if initial_state is not None
        else None
    )
    out, state = gdn_chunk(
        flat(padded_q),
        flat(padded_k),
        flat(padded_v),
        flat(padded_g),
        flat(padded_beta),
        chunk_size=chunk_size,
        initial_state=flat_state,
        output_final_state=output_final_state,
    )
    out = out.reshape(batch, documents, longest, heads, v_width)

    output = torch.zeros_like(value)
    for index, (start, length) in enumerate(zip(offsets, lengths)):
        if length:
            output[:, start : start + length] = out[:, index, :length]
    final_state = (
        state.reshape(batch, documents, heads, key_dim, value_dim)
        if output_final_state
        else None
    )
    return output, final_state


def recurrent_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Full-sequence per-token recurrence: the reference the chunked operator and
    the decode operator are each checked against.

    Same layout and return contract as :func:`chunk_gated_delta_rule`. Normalizes
    q/k once for the whole sequence, as the FLA/HF reference does, rather than
    once per token. This is the slowest of the three operators on every device:
    it is the definition, not an implementation to ship.
    """
    dtype = query.dtype
    query, key, value = (_to_heads_fp32(x) for x in (query, key, value))
    g, beta = (_to_heads_fp32(x) for x in (g, beta))
    query, key = _normalize_and_scale(query, key)

    state = (
        torch.zeros(
            query.shape[0],
            query.shape[1],
            query.shape[-1],
            value.shape[-1],
            dtype=torch.float32,
            device=query.device,
        )
        if initial_state is None
        else initial_state.float()
    )
    outputs = []
    for index in range(query.shape[2]):
        output, state = delta_rule_step(
            query[:, :, index],
            key[:, :, index],
            value[:, :, index],
            g[:, :, index],
            beta[:, :, index],
            state,
        )
        outputs.append(output)
    stacked = torch.stack(outputs, dim=2)
    return _from_heads(stacked, dtype), (state if output_final_state else None)


def chunk_gated_delta_rule_varlen(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    cu_seqlens,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    output_final_state: bool = False,
    initial_state: Optional[Tensor] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Packed-document compatibility entry backed by the unified dispatcher."""
    from astrai.extension.gated_deltanet.rule import gdn

    return gdn(
        query,
        key,
        value,
        g,
        beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
    )


gdn_chunk_varlen = chunk_gated_delta_rule_varlen

__all__ = [
    "chunk_gated_delta_rule_varlen",
    "gdn_chunk_varlen",
    "recurrent_gated_delta_rule",
]
