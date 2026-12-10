"""Fused MLA decode-step absorption and RoPE assembly (family "mla")."""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor

from astrai.extension.rotary import apply_rotary_emb
from astrai.extension.runtime import (
    Backend,
    Dispatcher,
    is_available,
    needs_backward,
    require_op,
)

_mla_absorb_step_op = require_op("mla", "mla_absorb_step")
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_INT32_MAX = 2**31 - 1


def _cuda_absorb_kernel(
    q_nope: Tensor,
    w_uk: Tensor,
    q_rope: Tensor,
    k_rope: Tensor,
    c_kv: Tensor,
    cos_sin: Tensor,
    scale: float,
    rope_dim: int,
) -> Tuple[Tensor, Tensor]:
    return _mla_absorb_step_op(
        q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, scale, rope_dim
    )


def _torch_absorb(
    q_nope: Tensor,
    w_uk: Tensor,
    q_rope: Tensor,
    k_rope: Tensor,
    c_kv: Tensor,
    cos_sin: Tensor,
    scale: float,
) -> Tuple[Tensor, Tensor]:
    absorbed = (torch.einsum("bhd,hdk->bhk", q_nope.float(), w_uk.float()) * scale).to(
        q_nope.dtype
    )
    table = cos_sin.unsqueeze(1)
    rotated_q = apply_rotary_emb(q_rope.unsqueeze(1), table).squeeze(1)
    rotated_k = apply_rotary_emb(k_rope[:, None, None, :], table).squeeze(1).squeeze(-2)
    q_absorbed = torch.cat((absorbed, rotated_q), dim=-1)
    latent = torch.cat((c_kv, rotated_k), dim=-1).view(c_kv.size(0), 1, 1, -1)
    return q_absorbed, latent


def _cuda_absorb(
    q_nope: Tensor,
    w_uk: Tensor,
    q_rope: Tensor,
    k_rope: Tensor,
    c_kv: Tensor,
    cos_sin: Tensor,
    scale: float,
) -> Tuple[Tensor, Tensor]:
    return _cuda_absorb_kernel(
        q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, scale, q_rope.shape[-1]
    )


def _absorb_cuda_capable(
    q_nope: Tensor,
    w_uk: Tensor,
    q_rope: Tensor,
    k_rope: Tensor,
    c_kv: Tensor,
    cos_sin: Tensor,
    *,
    scale: float = 1.0,
) -> bool:
    if q_nope.ndim != 3 or w_uk.ndim != 3 or q_rope.ndim != 3:
        return False
    tensors = (q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin)
    batch, heads, nope = q_nope.shape
    lora = w_uk.shape[2]
    rope = q_rope.shape[2]
    return (
        q_nope.is_cuda
        and not needs_backward(*tensors)
        and q_nope.dtype in _SUPPORTED_DTYPES
        and math.isfinite(scale)
        and is_available("mla")
        and all(t.device == q_nope.device for t in tensors)
        and all(t.dtype == q_nope.dtype for t in (w_uk, q_rope, k_rope, c_kv))
        and cos_sin.dtype == torch.float32
        and batch > 0
        and heads >= 1
        and nope >= 1
        and lora >= 1
        and rope >= 2
        and rope % 2 == 0
        and w_uk.shape == (heads, nope, lora)
        and q_rope.shape == (batch, heads, rope)
        and k_rope.shape == (batch, rope)
        and c_kv.shape == (batch, lora)
        and cos_sin.shape == (batch, rope // 2, 2)
        and all(t.stride(-1) == 1 for t in (q_nope, q_rope, k_rope, c_kv))
        and w_uk.is_contiguous()
        and cos_sin.is_contiguous()
        and batch * heads * (lora + rope) <= _INT32_MAX
        and all(
            0 <= s <= _INT32_MAX
            for s in (
                q_nope.stride(0),
                q_nope.stride(1),
                q_rope.stride(0),
                q_rope.stride(1),
                k_rope.stride(0),
                c_kv.stride(0),
            )
        )
    )


mla_absorb_dispatcher = Dispatcher(
    "mla_absorb",
    (
        Backend("cuda", _cuda_absorb, _absorb_cuda_capable),
        Backend("torch", _torch_absorb),
    ),
    family="mla",
)


def mla_absorb_step(
    q_nope: Tensor,
    w_uk: Tensor,
    q_rope: Tensor,
    k_rope: Tensor,
    c_kv: Tensor,
    cos_sin: Tensor,
    *,
    scale: float = 1.0,
) -> Tuple[Tensor, Tensor]:
    """Fuse ``q_nope @ W_UK``, RoPE on ``q_rope/k_rope``, and latent assembly."""
    options = {"scale": scale}
    selected = mla_absorb_dispatcher.select(
        q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, **options
    )
    return selected(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, **options)


__all__ = ["mla_absorb_dispatcher", "mla_absorb_step"]
