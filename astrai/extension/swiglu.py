"""Fused CUDA and Torch SwiGLU with autograd registered on torch.ops.astrai."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.function import once_differentiable

from astrai.extension.runtime import Backend, Dispatcher, is_available, require_op

_swiglu_op = require_op("swiglu", "swiglu")
_swiglu_backward_op = require_op("swiglu", "swiglu_backward")


def _setup_context(ctx, inputs, output) -> None:
    up, gate = inputs
    ctx.save_for_backward(up, gate)


@once_differentiable
def _backward(ctx, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
    up, gate = ctx.saved_tensors
    return _swiglu_backward_op(grad_output.contiguous(), up, gate)


if is_available("swiglu"):
    torch.library.register_autograd(
        "astrai::swiglu", _backward, setup_context=_setup_context
    )


def fused_swiglu(up: Tensor, gate: Tensor) -> Tensor:
    """Run one native CUDA kernel for the SwiGLU forward."""
    return _swiglu_op(up, gate)


def _torch_swiglu(up: Tensor, gate: Tensor) -> Tensor:
    return up * F.silu(gate)


def _cuda_supports(up: Tensor, gate: Tensor) -> bool:
    return (
        up.is_cuda
        and up.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and up.shape == gate.shape
        and up.device == gate.device
        and up.dtype == gate.dtype
        and up.is_contiguous()
        and gate.is_contiguous()
        and is_available("swiglu")
    )


swiglu_dispatcher = Dispatcher(
    "swiglu",
    (
        Backend("cuda", fused_swiglu, _cuda_supports),
        Backend("torch", _torch_swiglu),
    ),
)


def swiglu(up: Tensor, gate: Tensor) -> Tensor:
    """Apply SiLU gating through the selected forward and autograd path."""
    return swiglu_dispatcher.select(up, gate)(up, gate)


__all__ = ["fused_swiglu", "swiglu", "swiglu_dispatcher"]
