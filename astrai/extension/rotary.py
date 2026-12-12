"""Fused CUDA and Torch rotary embeddings; CUDA autograd is implemented in C++/CUDA."""

from __future__ import annotations

import torch
from torch import Tensor

from astrai.extension.runtime import Backend, Dispatcher, is_available, require_op

_rotary_emb_op = require_op("rotary_emb", "rotary_emb")
_CUDA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def rotary_emb(x: Tensor, freqs_cis: Tensor, interleaved: bool = True) -> Tensor:
    """Apply CUDA rotary embedding to ``x``.

    Args:
        x: ``[tokens, heads, dim]`` or ``[batch, seq, heads, dim]`` tensor.
        freqs_cis: FP32 ``[..., dim/2, 2]`` ``[cos, sin]`` table (4D may broadcast batch=1).
        interleaved: Pair ``(2n, 2n+1)`` when True, or ``(n, n + dim/2)`` when False.
    """
    return _rotary_emb_op(x, freqs_cis, interleaved)


def _torch_apply(x: Tensor, freqs_cis: Tensor, interleaved: bool = True) -> Tensor:
    cos = freqs_cis[..., 0].unsqueeze(-2)
    sin = freqs_cis[..., 1].unsqueeze(-2)
    dtype = x.dtype
    xf = x.float()
    if interleaved:
        x0, x1 = xf[..., 0::2], xf[..., 1::2]
        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos
        return torch.stack((y0, y1), dim=-1).flatten(-2).to(dtype)
    half = xf.shape[-1] // 2
    x0, x1 = xf[..., :half], xf[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.cat((y0, y1), dim=-1).to(dtype)


def _cuda_supports(x: Tensor, freqs_cis: Tensor, interleaved: bool = True) -> bool:
    del interleaved
    if not (
        x.is_cuda
        and x.dtype in _CUDA_DTYPES
        and x.ndim in (3, 4)
        and x.stride(-1) == 1
        and freqs_cis.device == x.device
        and freqs_cis.dtype == torch.float32
        and not freqs_cis.requires_grad
        and freqs_cis.ndim == x.ndim
        and is_available("rotary_emb")
    ):
        return False
    head_dim = x.shape[-1]
    if head_dim <= 0 or head_dim % 2 != 0:
        return False
    if freqs_cis.shape[-2] != head_dim // 2 or freqs_cis.shape[-1] != 2:
        return False
    if x.ndim == 4:
        return (
            freqs_cis.shape[0] in (x.shape[0], 1) and freqs_cis.shape[1] == x.shape[1]
        )
    return freqs_cis.shape[0] == x.shape[0]


rotary_dispatcher = Dispatcher(
    "rotary",
    (
        Backend("cuda", rotary_emb, _cuda_supports),
        Backend("torch", _torch_apply),
    ),
)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor, interleaved: bool = True) -> Tensor:
    """Apply interleaved ``(2n, 2n+1)`` or half-split ``(n, n + d/2)`` RoPE to ``x``."""
    return rotary_dispatcher.select(x, freqs_cis, interleaved)(
        x, freqs_cis, interleaved
    )


__all__ = ["apply_rotary_emb", "rotary_dispatcher", "rotary_emb"]
