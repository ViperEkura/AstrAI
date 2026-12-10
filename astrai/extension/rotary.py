"""Fused CUDA and Torch rotary embeddings with autograd on torch.ops.astrai."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from astrai.extension.runtime import Backend, Dispatcher, is_available, require_op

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


def _torch_apply(x: Tensor, freqs_cis: Tensor) -> Tensor:
    cos, sin = freqs_cis[..., 0], freqs_cis[..., 1]
    dtype = x.dtype
    x_ = x.float().reshape(*x.shape[:-1], -1, 2)
    x_complex = torch.view_as_complex(x_)
    freqs_cis_complex = torch.complex(cos, sin).unsqueeze(-2)
    x_rotated = x_complex * freqs_cis_complex
    x_out = torch.view_as_real(x_rotated).flatten(-2)
    return x_out.to(dtype)


def _cuda_supports(x: Tensor, freqs_cis: Tensor) -> bool:
    head_dim = x.shape[-1] if x.ndim else 0
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() in (3, 4)
        and head_dim > 0
        and head_dim % 4 == 0
        and x.stride(-1) == 1
        and freqs_cis.device == x.device
        and freqs_cis.dtype == torch.float32
        and not freqs_cis.requires_grad
        and freqs_cis.shape == (*x.shape[:-2], head_dim // 2, 2)
        and is_available("rotary_emb")
    )


rotary_dispatcher = Dispatcher(
    "rotary",
    (
        Backend("cuda", rotary_emb, _cuda_supports),
        Backend("torch", _torch_apply),
    ),
)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    """Apply interleaved rotary embedding to ``x``."""
    return rotary_dispatcher.select(x, freqs_cis)(x, freqs_cis)


__all__ = ["apply_rotary_emb", "rotary_dispatcher", "rotary_emb"]
