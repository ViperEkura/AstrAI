"""Gated DeltaNet single-token decode step.

The extension exposes the chunked forward and its backward, nothing else, so the
decode step is the float32 reference update: one token, and a recurrent state the
caller owns. It is the definition the chunked operator is checked against, which
is why it stays in the tree; a fused launcher would be a new kernel entry point
rather than another backend of this one.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from astrai.extension.gated_deltanet.chunk import _normalize_and_scale


def delta_rule_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One token of the delta rule, in float32, on already-normalized inputs.

    The caller owns the normalization, so the full-sequence reference does it once
    for the whole sequence instead of once per token. Einsum keeps the
    ``[B, H, K, V]`` products out of memory, which is what a caller running one
    token at a time cares about.
    """
    decayed = state * g.exp().unsqueeze(-1).unsqueeze(-1)
    prediction = torch.einsum("bhkv,bhk->bhv", decayed, key)
    delta = (value - prediction) * beta.unsqueeze(-1)
    new_state = decayed + torch.einsum("bhk,bhv->bhkv", key, delta)
    return torch.einsum("bhkv,bhk->bhv", new_state, query), new_state


def gdn_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One token of the delta rule: normalize, update, read out.

    Returns ``(output [B, H, V] in query's dtype, next_state [B, H, K, V] fp32)``.
    """
    if query.dim() != 3 or g.dim() != 2:
        raise ValueError("a decode step takes [B, H, D] tokens and [B, H] gates")
    if state.dtype != torch.float32:
        raise ValueError(f"the recurrent state must be float32, got {state.dtype}")

    dtype = query.dtype
    query, key = _normalize_and_scale(query.float(), key.float())
    output, next_state = delta_rule_step(
        query, key, value.float(), g.float(), beta.float(), state
    )
    return output.to(dtype), next_state


__all__ = [
    "delta_rule_step",
    "gdn_step",
]
