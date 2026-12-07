"""Differentiable Gated DeltaNet (GDN) reference operators.

Per (batch, head) the recurrent state is ``S`` in ``R^{K x V}`` and the rule is
the delta rule with a per-head scalar decay gate:

    S_t = diag(exp(g_t)) S_(t-1) + beta_t k_t (v_t - diag(exp(g_t)) S_(t-1) k_t)^T
    o_t = q_t^T S_t

The gate acts *before* the state's prediction of the current key is computed:
decay the state, measure the prediction error against ``v_t``, then write that
error back scaled by the write gate ``beta_t``. ``q``/``k`` are L2-normalized
and ``q`` is additionally scaled by ``1/sqrt(K)``.

Three interfaces expose the same rule:

- :func:`chunk_gated_delta_rule` — O(T/chunk_size) sequential steps with
  matmuls inside each chunk. Training and prefill use this.
- :func:`recurrent_gated_delta_rule` — one step per token, the full-sequence
  reference the chunked path is validated against.
- :func:`recurrent_gated_delta_rule_step` — a single token with the caller
  holding the state. This is the decode operator; its state has a fixed shape
  independent of the number of steps taken.

Packed documents go through :func:`chunk_gated_delta_rule_varlen`, which gathers
the segments into a padded batch so no segment's state can see the token before
it.

Layout conventions (matching the rest of the attention components):

- ``chunk``/``recurrent`` take ``query``/``key``/``value`` as ``[B, T, H, D]``
  and ``g``/``beta`` as ``[B, T, H]``, and return ``[B, T, H, V]``.
- ``_step`` takes a single token with the sequence axis already removed:
  ``[B, H, D]`` and ``[B, H]``.
- The state is always ``[B, H, K, V]`` in float32, initialized to zeros.

Precision: every operator casts its inputs to float32, accumulates in float32,
and casts the output back to the input dtype. The recurrent state stays float32
regardless of the activation dtype, matching the FLA/HF reference implementations
and the kernels' requirement that state snapshots be fp32.

The chunked operator itself is an extension operator
(:func:`astrai.extension.backend.gdn.gdn_chunk`), so a call can be served by the
CUDA preparation kernel or by the float32 reference without a change here. The
recurrent operators below stay in this module: they are the definition the
chunked path is checked against, not an implementation to select between.
"""

from typing import Optional, Tuple

import torch
from torch import Tensor

from astrai.extension.backend.gdn import (
    DEFAULT_CHUNK_SIZE,
    _from_heads,
    _normalize_and_scale,
    _to_heads_fp32,
    gdn_chunk,
    l2norm,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_varlen",
    "l2norm",
    "recurrent_gated_delta_rule",
    "recurrent_gated_delta_rule_step",
]


def chunk_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Chunked (WY/UT-transform) evaluation of the delta rule.

    Each chunk of ``chunk_size`` tokens is handled with dense matmuls; only the
    per-chunk state recurrence is sequential, so the number of sequential steps
    is O(T/chunk_size) instead of O(T). This is the training/prefill operator.

    Causality comes from the lower-triangular decay mask applied to the
    intra-chunk scores, so no ``T x T`` matrix is ever materialized: the
    intra-chunk tensors are ``[B, H, T/chunk_size, chunk_size, chunk_size]``,
    linear in ``T``.

    Args:
        chunk_size: tokens per chunk. The kernels use 64; any positive divisor
            works here and must give the same result.
        initial_state: ``[B, H, K, V]`` float32 state to continue from.
        output_final_state: also return the state after the last token.

    Returns:
        ``(output [B, T, H, V], final_state [B, H, K, V] float32 or None)``.
    """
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


def chunk_gated_delta_rule_varlen(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    cu_seqlens,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    output_final_state: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Packed documents: every segment starts the recurrence from a zero state.

    A segment's state must never see the token before it, which the dense
    operator cannot express because its state carry is per batch row. The
    segments are instead gathered into a padded batch and evaluated in one
    chunked pass, so the cost is a single call over ``documents x longest``
    rather than one call per document. Padding is inert: a padded row carries a
    zero gate and a zero write, and its state is dropped with the segment.

    Args:
        query/key/value: ``[B, T, H, D]`` packed tokens.
        g/beta: ``[B, T, H]``.
        cu_seqlens: ``documents + 1`` offsets into the token axis.
        chunk_size: as :func:`chunk_gated_delta_rule`.
        output_final_state: also return ``[B, documents, H, K, V]``.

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
    if longest == 0:
        return torch.zeros_like(value), (
            torch.zeros(
                batch, documents, heads, key_dim, value_dim, device=value.device
            )
            if output_final_state
            else None
        )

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
    out, state = chunk_gated_delta_rule(
        flat(padded_q),
        flat(padded_k),
        flat(padded_v),
        flat(padded_g),
        flat(padded_beta),
        chunk_size=chunk_size,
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


def recurrent_gated_delta_rule_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One token of the delta rule: the decode operator.

    Args (single token, sequence axis absent):
        query: ``[B, H, K]``, key: ``[B, H, K]``, value: ``[B, H, V]``,
        g: ``[B, H]`` (log decay), beta: ``[B, H]`` (write gate),
        state: ``[B, H, K, V]`` float32.

    Returns:
        ``(output [B, H, V] in the input dtype, new_state [B, H, K, V] fp32)``.

    The state shape does not depend on how many steps have been taken, so decode
    memory is constant in the history length.
    """
    dtype = query.dtype
    query, key = _normalize_and_scale(query.float(), key.float())
    output, new_state = _delta_rule_update(
        query, key, value.float(), g.float(), beta.float(), state
    )
    return output.to(dtype), new_state


def _delta_rule_update(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One step shared by both recurrent operators.

    All arguments are float32 and ``query``/``key`` are already normalized and
    scaled; the caller owns that work so the full-sequence path does it once
    instead of once per token. einsum keeps the ``[B, H, K, V]`` products out of
    memory, which matters because this runs once per token.
    """
    decayed = state * g.exp().unsqueeze(-1).unsqueeze(-1)
    prediction = torch.einsum("bhkv,bhk->bhv", decayed, key)
    delta = (value - prediction) * beta.unsqueeze(-1)
    new_state = decayed + torch.einsum("bhk,bhv->bhkv", key, delta)
    return torch.einsum("bhkv,bhk->bhv", new_state, query), new_state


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
        output, state = _delta_rule_update(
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
