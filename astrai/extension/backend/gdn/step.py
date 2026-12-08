"""Fused Gated DeltaNet single-token decode step dispatch (operation "gdn_step")."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import torch
from torch import Tensor

from astrai.extension.backend.gdn.chunk import _normalize_and_scale
from astrai.extension.kernel.gdn import gdn_step as _cuda_step_kernel
from astrai.extension.runtime.loader import is_available
from astrai.extension.runtime.operation import (
    Backend,
    OpDispatcher,
    OpSpec,
    needs_backward,
)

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
    return _cuda_step_kernel(query, key, value, g, beta, state, query.shape[-1] ** -0.5)


@dataclass(frozen=True)
class GDNStepSpec(OpSpec):
    """What a candidate decode-step implementation has to accept."""

    key_dim: int
    value_dim: int
    batch_heads: int

    @property
    def operation(self) -> str:
        return "gdn_step"


def _step_cuda_capable(
    spec: GDNStepSpec,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
    **_: Any,
) -> bool:
    """Whether the fused step kernel accepts this call.

    Mirrors every ``TORCH_CHECK`` in ``csrc/gated_deltanet/gated_deltanet_step.cu``.
    """
    tensors = (query, key, value, g, beta, state)
    return (
        spec.device.type == "cuda"
        and all(t.device == spec.device for t in tensors)
        and query.dtype == key.dtype == value.dtype
        and spec.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and g.dtype == torch.float32
        and beta.dtype == torch.float32
        and state.dtype == torch.float32
        and not spec.needs_backward
        and query.dim() == 3
        and key.dim() == 3
        and value.dim() == 3
        and g.dim() == 2
        and beta.dim() == 2
        and state.dim() == 4
        and query.shape == key.shape
        and query.shape[:2]
        == value.shape[:2]
        == g.shape
        == beta.shape
        == state.shape[:2]
        and state.shape[2] == spec.key_dim
        and state.shape[3] == spec.value_dim
        and spec.batch_heads > 0
        and 1 <= spec.key_dim <= _MAX_STEP_KEY_DIM
        and spec.value_dim >= 1
        and state.numel() <= 2**31 - 1
        and all(t.is_contiguous() for t in tensors)
        and is_available("gated_deltanet")
    )


class GDNStepDispatcher(OpDispatcher[GDNStepSpec]):
    operation = "gdn_step"
    family = "gdn"
    backends = (
        Backend("cuda", _cuda_step, _step_cuda_capable),
        Backend("torch", _torch_step),
    )

    def build_spec(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        g: Tensor,
        beta: Tensor,
        state: Tensor,
    ) -> GDNStepSpec:
        return GDNStepSpec(
            device=query.device,
            dtype=query.dtype,
            phase="train" if torch.is_grad_enabled() else "infer",
            needs_backward=needs_backward(query, key, value, g, beta, state),
            key_dim=query.shape[-1],
            value_dim=value.shape[-1],
            batch_heads=query.shape[0] * query.shape[1],
        )


_gdn_step_dispatcher = GDNStepDispatcher()


def gdn_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One token of the delta rule with the state carried by the caller.

    Args:
        query/key: ``[B, H, K]`` in the caller's dtype. Both are normalized
            inside the operator, so callers pass the raw projections.
        value: ``[B, H, V]``. ``g``: ``[B, H]`` log decay, ``beta``: ``[B, H]``
            write gate.
        state: ``[B, H, K, V]`` float32. It is read, never modified: a decode
            loop feeds the returned state back in.

    Returns:
        ``(output [B, H, V] in the input dtype, new_state fp32)``.
    """
    if query.dim() != 3 or g.dim() != 2:
        raise ValueError("a decode step takes [B, H, D] tokens and [B, H] gates")
    if state.dtype != torch.float32:
        raise ValueError(f"the recurrent state must be float32, got {state.dtype}")
    selected = _gdn_step_dispatcher.dispatch(query, key, value, g, beta, state)
    return selected(query, key, value, g, beta, state)


__all__ = [
    "GDNStepDispatcher",
    "GDNStepSpec",
    "delta_rule_step",
    "gdn_step",
]
