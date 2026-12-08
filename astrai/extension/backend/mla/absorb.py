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


def _torch_absorb(
    q_nope: Tensor,
    w_uk: Tensor,
    q_rope: Tensor,
    k_rope: Tensor,
    c_kv: Tensor,
    cos_sin: Tensor,
    scale: float,
) -> Tuple[Tensor, Tensor]:
    """Reference preparation for an absorbed decode token.

    ``q_nope @ W_UK`` per head, both rotary slices rotated, and the ``[c_kv |
    rope(k_rope)]`` row the cache stores — the three pieces the kernel fuses.
    """
    absorbed = (torch.einsum("bhd,hdk->bhk", q_nope.float(), w_uk.float()) * scale).to(
        q_nope.dtype
    )
    table = cos_sin.unsqueeze(1)  # [B, 1, rope/2, 2]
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
    """Kernel preparation: the same three pieces in one launch."""
    return _cuda_absorb_kernel(
        q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, scale, q_rope.shape[-1]
    )


@dataclass(frozen=True)
class MLAAbsorbSpec(OpSpec):
    """What a candidate absorb implementation has to accept."""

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
    """Whether the fused absorb kernel accepts this call.

    Mirrors every ``TORCH_CHECK`` in ``csrc/mla/mla_step.cu``: outer axes on
    the projection slices may stay strided while their innermost axis is dense,
    and ``w_uk`` / ``cos_sin`` must be contiguous.
    """
    tensors = (q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin)
    if (
        spec.device.type != "cuda"
        or spec.needs_backward
        or spec.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not math.isfinite(scale)
        or not is_available("mla")
    ):
        return False
    if not all(t.device == spec.device for t in tensors):
        return False
    if not (
        q_nope.dtype == w_uk.dtype == q_rope.dtype == k_rope.dtype == c_kv.dtype
        and cos_sin.dtype == torch.float32
    ):
        return False
    if not (
        q_nope.dim() == 3
        and q_rope.dim() == 3
        and w_uk.dim() == 3
        and k_rope.dim() == 2
        and c_kv.dim() == 2
        and cos_sin.dim() == 3
    ):
        return False
    batch = q_nope.size(0)
    if not (
        batch > 0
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
    ):
        return False
    if not (
        all(t.stride(-1) == 1 for t in (q_nope, q_rope, k_rope, c_kv))
        and w_uk.is_contiguous()
        and cos_sin.is_contiguous()
    ):
        return False
    int_max = 2**31 - 1
    if batch * spec.heads * (spec.lora + spec.rope) > int_max:
        return False
    strides = (
        q_nope.stride(0),
        q_nope.stride(1),
        q_rope.stride(0),
        q_rope.stride(1),
        k_rope.stride(0),
        c_kv.stride(0),
    )
    return all(0 <= s <= int_max for s in strides)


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
    """Prepare one absorbed decode token in a single operator call.

    Args:
        q_nope: ``[B, H, nope]``, the non-rotary query.
        w_uk: ``[H, nope, lora]``, the key-up half of ``kv_b_proj``.
        q_rope: ``[B, H, rope]``, the rotary half of the query.
        k_rope: ``[B, rope]``, the one rotary key every head shares.
        c_kv: ``[B, lora]``, the normalized latent.
        cos_sin: ``[B, rope/2, 2]`` fp32, the current position's table.
        scale: pre-applied to the absorbed query. The default leaves the
            attention scale to the attention call, as the reference does.

    Returns:
        ``(q_absorbed [B, H, lora + rope], latent [B, 1, 1, lora + rope])``.
    """
    options = {"scale": scale}
    selected = _mla_absorb_dispatcher.dispatch(
        q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, **options
    )
    return selected(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, **options)


__all__ = [
    "MLAAbsorbDispatcher",
    "MLAAbsorbSpec",
    "mla_absorb_step",
]
