"""Rotary embedding dispatch (family "rotary").

The fused CUDA kernel handles BF16 forward and backward with gradients for x.
RotaryDispatcher owns this operation's capability checks.

Layout: x is [batch, seq_len, n_heads, head_dim] (bf16).
freqs_cis is [batch, seq_len, dim/2, 2] (f32) — [cos, sin] pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from astrai.extension.kernel.rotary import rotary_emb as _cuda_rotary
from astrai.extension.runtime.loader import is_available
from astrai.extension.runtime.operation import (
    Backend,
    OpDispatcher,
    OpSpec,
    needs_backward,
)


def _torch_apply(x: Tensor, freqs_cis: Tensor) -> Tensor:
    cos, sin = freqs_cis[..., 0], freqs_cis[..., 1]
    dtype = x.dtype
    x_ = x.float().reshape(*x.shape[:-1], -1, 2)
    x_complex = torch.view_as_complex(x_)
    freqs_cis_complex = torch.complex(cos, sin).unsqueeze(-2)
    x_rotated = x_complex * freqs_cis_complex
    x_out = torch.view_as_real(x_rotated).flatten(-2)
    return x_out.to(dtype)


@dataclass(frozen=True)
class RotarySpec(OpSpec):
    head_dim: int
    layout: str

    @property
    def operation(self) -> str:
        return "rotary"


def _cuda_supports(spec: RotarySpec, x: Tensor, freqs_cis: Tensor) -> bool:
    return (
        spec.device.type == "cuda"
        and spec.dtype == torch.bfloat16
        and x.dim() in (3, 4)
        and spec.head_dim > 0
        and spec.head_dim % 4 == 0
        and x.stride(-1) == 1
        and freqs_cis.device == x.device
        and freqs_cis.dtype == torch.float32
        and not freqs_cis.requires_grad
        and freqs_cis.shape == (*x.shape[:-2], spec.head_dim // 2, 2)
        and is_available("rotary_emb")
    )


class RotaryDispatcher(OpDispatcher[RotarySpec]):
    operation = "rotary"
    backends = (
        Backend("cuda", _cuda_rotary, _cuda_supports),
        Backend("torch", _torch_apply),
    )

    def build_spec(self, x: Tensor, freqs_cis: Tensor) -> RotarySpec:
        return RotarySpec(
            device=x.device,
            dtype=x.dtype,
            phase="train" if torch.is_grad_enabled() else "infer",
            needs_backward=needs_backward(x, freqs_cis),
            head_dim=x.shape[-1],
            layout="contiguous" if x.is_contiguous() else "strided",
        )


_rotary_dispatcher = RotaryDispatcher()


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    """Apply rotary embedding to x.

    Args:
        x: [batch, seq_len, n_heads, head_dim] (bf16)
        freqs_cis: [batch, seq_len, dim/2, 2] (f32)

    Returns:
        Rotated tensor of same shape and dtype as x.
    """
    return _rotary_dispatcher.dispatch(x, freqs_cis)(x, freqs_cis)


__all__ = ["RotaryDispatcher", "RotarySpec", "apply_rotary_emb"]
