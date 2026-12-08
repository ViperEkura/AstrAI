"""Fused RoPE with a first-order gradient registered directly on torch.ops.astrai."""

from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from astrai.extension.runtime.loader import is_available, require_op

_rotary_emb_op = require_op("rotary_emb", "rotary_emb")
_rotary_emb_backward_op = require_op("rotary_emb", "rotary_emb_backward")


def _setup_context(ctx, inputs, output) -> None:
    _, freqs_cis = inputs
    ctx.save_for_backward(freqs_cis)


@once_differentiable
def _backward(ctx, grad_output: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
    (freqs_cis,) = ctx.saved_tensors
    grad_x = _rotary_emb_backward_op(grad_output, freqs_cis.contiguous())
    return grad_x, None


if is_available("rotary_emb"):
    torch.library.register_autograd(
        "astrai::rotary_emb", _backward, setup_context=_setup_context
    )


def rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    if freqs_cis.requires_grad:
        raise RuntimeError("CUDA rotary does not support freqs_cis gradients")
    return _rotary_emb_op(x, freqs_cis.contiguous())


__all__ = ["rotary_emb"]
