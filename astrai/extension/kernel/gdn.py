"""Gated DeltaNet CUDA kernel wrappers over ``torch.ops.astrai``."""

from typing import Optional, Tuple

import torch

from astrai.extension.runtime.loader import require_op

_gdn_fwd_op = require_op("gated_deltanet", "gated_deltanet_fwd")
_gdn_step_op = require_op("gated_deltanet", "gated_deltanet_step")


def gdn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-6,
    chunk: int = 64,
) -> Optional[Tuple]:
    """Normalize, transpose and gate-scan in one pass."""
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.stride(1) != 1:
            raise ValueError(
                f"{name} must carry the projection layout (token axis contiguous), "
                f"got strides {tuple(tensor.stride())}"
            )
    for name, tensor in (("g", g), ("beta", beta)):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    return _gdn_fwd_op(q, k, v, g, beta, eps, chunk)


def gdn_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    scale: float,
) -> tuple:
    """One fused decode step: normalize, gate, write back, read out."""
    return _gdn_step_op(q, k, v, g, beta, state, scale)


__all__ = ["gdn_fwd", "gdn_step"]
