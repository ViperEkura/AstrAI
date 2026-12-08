"""Fused CUDA SwiGLU with a first-order backward registered directly on torch.ops.astrai."""

from typing import Tuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from astrai.extension.runtime.loader import is_available, require_op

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


def swiglu(up: Tensor, gate: Tensor) -> Tensor:
    """Run one native CUDA kernel for the SwiGLU forward."""
    return _swiglu_op(up, gate)


__all__ = ["swiglu"]
