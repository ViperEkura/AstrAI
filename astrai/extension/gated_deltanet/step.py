"""Fused Gated DeltaNet single-token decode step dispatch (operation "gdn_step")."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from astrai.extension.gated_deltanet.chunk import _normalize_and_scale
from astrai.extension.runtime import (
    Backend,
    Dispatcher,
    is_available,
    needs_backward,
    require_op,
)

_gdn_fwd_op = require_op("gated_deltanet", "gated_deltanet_fwd")

#: Key widths the fused decode step supports; the kernel stages one column tile.
_MAX_STEP_KEY_DIM = 128


def delta_rule_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One token of the delta rule, in float32, on already-normalized inputs.

    This is the definition the chunked operator and the decode kernel are each
    checked against. The caller owns the normalization, so the full-sequence
    reference does it once for the whole sequence instead of once per token.
    Einsum keeps the ``[B, H, K, V]`` products out of memory, which is what a
    caller running one token at a time cares about.
    """
    decayed = state * g.exp().unsqueeze(-1).unsqueeze(-1)
    prediction = torch.einsum("bhkv,bhk->bhv", decayed, key)
    delta = (value - prediction) * beta.unsqueeze(-1)
    new_state = decayed + torch.einsum("bhk,bhv->bhkv", key, delta)
    return torch.einsum("bhkv,bhk->bhv", new_state, query), new_state


def _torch_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Reference decode step: normalize in torch, then run the shared update."""
    dtype = query.dtype
    query, key = _normalize_and_scale(query.float(), key.float())
    output, new_state = delta_rule_step(
        query, key, value.float(), g.float(), beta.float(), state
    )
    return output.to(dtype), new_state


def _cuda_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Kernel decode step: one launch, and the state crosses HBM once each way.

    The kernel folds the two L2 norms, the ``1/sqrt(K)`` scale and the whole
    update into a single launch, so no intermediate ``[B, H, K, V]`` tensor is
    ever materialized.
    """
    out, next_state, _, _, _ = _gdn_fwd_op(
        query,
        key,
        value,
        g,
        beta,
        1e-6,
        64,
        state,
        False,
        query.shape[-1] ** -0.5,
        2,
    )
    return out, next_state


def _step_cuda_capable(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> bool:
    tensors = (query, key, value, g, beta, state)
    if query.dim() != 3 or value.dim() != 3 or state.dim() != 4:
        return False
    key_dim = query.shape[-1]
    value_dim = value.shape[-1]
    batch_heads = query.shape[0] * query.shape[1]
    return (
        query.is_cuda
        and all(t.device == query.device for t in tensors)
        and query.dtype == key.dtype == value.dtype
        and query.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and g.dtype == torch.float32
        and beta.dtype == torch.float32
        and state.dtype == torch.float32
        and not needs_backward(*tensors)
        and key.dim() == 3
        and g.dim() == 2
        and beta.dim() == 2
        and query.shape == key.shape
        and query.shape[:2]
        == value.shape[:2]
        == g.shape
        == beta.shape
        == state.shape[:2]
        and state.shape[2] == key_dim
        and state.shape[3] == value_dim
        and batch_heads > 0
        and 1 <= key_dim <= _MAX_STEP_KEY_DIM
        and value_dim >= 1
        and state.numel() <= 2**31 - 1
        and all(t.is_contiguous() for t in tensors)
        and is_available("gated_deltanet")
    )


gdn_step_dispatcher = Dispatcher(
    "gdn_step",
    (
        Backend("cuda", _cuda_step, _step_cuda_capable),
        Backend("torch", _torch_step),
    ),
    family="gdn",
)


def gdn_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One token of the delta rule with the state carried by the caller."""
    if query.dim() != 3 or g.dim() != 2:
        raise ValueError("a decode step takes [B, H, D] tokens and [B, H] gates")
    if state.dtype != torch.float32:
        raise ValueError(f"the recurrent state must be float32, got {state.dtype}")
    selected = gdn_step_dispatcher.select(query, key, value, g, beta, state)
    return selected(query, key, value, g, beta, state)


__all__ = [
    "delta_rule_step",
    "gdn_step",
    "gdn_step_dispatcher",
]
