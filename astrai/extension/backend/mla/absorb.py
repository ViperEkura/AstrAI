"""Fused MLA absorbed-decode preparation dispatch (operation "mla_absorb")."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor

from astrai.extension.backend.rotary import apply_rotary_emb
from astrai.extension.kernel.mla import mla_absorb_step as _cuda_absorb_kernel
from astrai.extension.runtime.loader import is_available
from astrai.extension.runtime.operation import (
    Backend,
    OpDispatcher,
    OpSpec,
    needs_backward,
)

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_INT32_MAX = 2**31 - 1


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


@dataclass(frozen=True)
class MLAAbsorbSpec(OpSpec):
    heads: int
    nope: int
    lora: int
    rope: int

    @property
    def operation(self) -> str:
        return "mla_absorb"


def _absorb_cuda_capable(
    spec: MLAAbsorbSpec,
    q_nope: Tensor,
    w_uk: Tensor,
    q_rope: Tensor,
    k_rope: Tensor,
    c_kv: Tensor,
    cos_sin: Tensor,
    *,
    scale: float = 1.0,
) -> bool:
    tensors = (q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin)
    batch = q_nope.size(0) if q_nope.ndim == 3 else 0
    return (
        spec.device.type == "cuda"
        and not spec.needs_backward
        and spec.dtype in _SUPPORTED_DTYPES
        and math.isfinite(scale)
        and is_available("mla")
        and all(t.device == spec.device for t in tensors)
        and all(t.dtype == spec.dtype for t in (w_uk, q_rope, k_rope, c_kv))
        and cos_sin.dtype == torch.float32
        and batch > 0
        and spec.heads >= 1
        and spec.nope >= 1
        and spec.lora >= 1
        and spec.rope >= 2
        and spec.rope % 2 == 0
        and w_uk.shape == (spec.heads, spec.nope, spec.lora)
        and q_rope.shape == (batch, spec.heads, spec.rope)
        and k_rope.shape == (batch, spec.rope)
        and c_kv.shape == (batch, spec.lora)
        and cos_sin.shape == (batch, spec.rope // 2, 2)
        and all(t.stride(-1) == 1 for t in (q_nope, q_rope, k_rope, c_kv))
        and w_uk.is_contiguous()
        and cos_sin.is_contiguous()
        and batch * spec.heads * (spec.lora + spec.rope) <= _INT32_MAX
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


class MLAAbsorbDispatcher(OpDispatcher[MLAAbsorbSpec]):
    operation = "mla_absorb"
    family = "mla"
    backends = (
        Backend("cuda", _cuda_absorb, _absorb_cuda_capable),
        Backend("torch", _torch_absorb),
    )

    def build_spec(
        self,
        q_nope: Tensor,
        w_uk: Tensor,
        q_rope: Tensor,
        k_rope: Tensor,
        c_kv: Tensor,
        cos_sin: Tensor,
        scale: float = 1.0,
    ) -> MLAAbsorbSpec:
        return MLAAbsorbSpec(
            device=q_nope.device,
            dtype=q_nope.dtype,
            phase="train" if torch.is_grad_enabled() else "infer",
            needs_backward=needs_backward(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin),
            heads=q_nope.shape[1],
            nope=q_nope.shape[2],
            lora=w_uk.shape[2],
            rope=q_rope.shape[2],
        )


_mla_absorb_dispatcher = MLAAbsorbDispatcher()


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
    selected = _mla_absorb_dispatcher.dispatch(
        q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, **options
    )
    return selected(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, **options)


__all__ = ["MLAAbsorbDispatcher", "MLAAbsorbSpec", "mla_absorb_step"]
