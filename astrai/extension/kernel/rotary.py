"""Fused RoPE with a first-order gradient registered directly on torch.ops.astrai."""

from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from astrai.extension.runtime.loader import is_available


def _setup_context(ctx, inputs, output) -> None:
    _, freqs_cis = inputs
    ctx.save_for_backward(freqs_cis)


@once_differentiable
def _backward(ctx, grad_output: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
    (freqs_cis,) = ctx.saved_tensors
    grad_x = torch.ops.astrai.rotary_emb_backward(grad_output, freqs_cis.contiguous())
    return grad_x, None


if is_available("rotary_emb"):
    torch.library.register_autograd(
        "astrai::rotary_emb", _backward, setup_context=_setup_context
    )


def rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    if freqs_cis.requires_grad:
        raise RuntimeError("CUDA rotary does not support freqs_cis gradients")
    return torch.ops.astrai.rotary_emb(x, freqs_cis.contiguous())


__all__ = ["rotary_emb"]
