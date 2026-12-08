"""MLA attention dispatch (operation "mla_attention", family "mla")."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.backend.attention.common import repeat_kv
from astrai.extension.backend.attention.torch import (
    _combine_mask,
    _mask_view,
    _window_is_causal_only,
    window_visibility,
)
from astrai.extension.runtime.operation import (
    Backend,
    OpDispatcher,
    OpSpec,
    needs_backward,
)

_IMPLEMENTATIONS: Tuple[str, ...] = ("torch",)


def _torch_dense(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool,
    scale: Optional[float],
    window: Optional[Tuple[int, int]],
    mask: Optional[Tensor],
) -> Tensor:
    n_rep = q.size(2) // k.size(2)
    if n_rep != 1:
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
    causal_flag = is_causal
    attn_mask: Optional[Tensor] = None
    if mask is not None or not _window_is_causal_only(
        q.size(1), k.size(1), window, is_causal
    ):
        allowed = window_visibility(q.size(1), k.size(1), window, is_causal, q.device)
        attn_mask = _combine_mask(allowed, _mask_view(mask))
        causal_flag = False
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=causal_flag and attn_mask is None,
        scale=scale,
    )
    return out.transpose(1, 2).contiguous()


def _torch_segments(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    offsets: Sequence[int],
    *,
    is_causal: bool,
    scale: Optional[float],
) -> Tensor:
    pieces = [
        _torch_dense(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            is_causal=is_causal,
            scale=scale,
            window=None,
            mask=None,
        )
        for start, end in zip(offsets, offsets[1:])
        if end > start
    ]
    if not pieces:
        return q.new_zeros(*q.shape[:-1], v.size(-1))
    return torch.cat(pieces, dim=1)


def _torch_mla(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
    scale: Optional[float] = None,
    window: Optional[Tuple[int, int]] = None,
    mask: Optional[Tensor] = None,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tensor:
    if cu_seqlens is None:
        return _torch_dense(
            q, k, v, is_causal=is_causal, scale=scale, window=window, mask=mask
        )
    return _torch_segments(
        q, k, v, [int(o) for o in cu_seqlens], is_causal=is_causal, scale=scale
    )


@dataclass(frozen=True)
class MLASpec(OpSpec):
    qk_head_dim: int
    v_head_dim: int
    q_len: int
    mode: str
    masked: bool
    windowed: bool
    is_causal: bool

    @property
    def operation(self) -> str:
        return "mla_attention"


class MLADispatcher(OpDispatcher[MLASpec]):
    operation = "mla_attention"
    family = "mla"
    backends = (Backend("torch", _torch_mla),)

    def build_spec(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        is_causal: bool = False,
        scale: Optional[float] = None,
        window: Optional[Tuple[int, int]] = None,
        mask: Optional[Tensor] = None,
        cu_seqlens: Optional[Sequence[int]] = None,
    ) -> MLASpec:
        return MLASpec(
            device=q.device,
            dtype=q.dtype,
            phase="train" if torch.is_grad_enabled() else "infer",
            needs_backward=needs_backward(q, k, v),
            qk_head_dim=q.size(-1),
            v_head_dim=v.size(-1),
            q_len=q.size(1),
            mode="ragged" if cu_seqlens is not None else "dense",
            masked=mask is not None,
            windowed=window is not None,
            is_causal=bool(is_causal),
        )


_mla_dispatcher = MLADispatcher()


def mla_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
    scale: Optional[float] = None,
    window: Optional[Tuple[int, int]] = None,
    mask: Optional[Tensor] = None,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tensor:
    """Dense or ragged attention with independent Q/K and V head widths."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("MLA attention expects [batch, seq, heads, dim] tensors")
    if q.size(0) != k.size(0) or k.size(0) != v.size(0):
        raise ValueError("MLA attention expects a shared batch axis")
    if q.size(-1) != k.size(-1):
        raise ValueError(
            f"MLA query/key widths must match, got {q.size(-1)} and {k.size(-1)}"
        )
    if k.size(2) != v.size(2) or k.size(1) != v.size(1):
        raise ValueError("MLA key and value must share heads and sequence length")
    if q.size(2) % k.size(2):
        raise ValueError("MLA query heads must be a multiple of KV heads")
    if cu_seqlens is not None:
        if window is not None or mask is not None:
            raise ValueError("ragged MLA attention takes neither window nor mask")
        offsets = [int(o) for o in cu_seqlens]
        if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != q.size(1):
            raise ValueError("cu_seqlens must start at zero and end at the token count")
        if any(a > b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("cu_seqlens must be non-decreasing")
        cu_seqlens = offsets
    options = dict(
        is_causal=is_causal,
        scale=scale,
        window=window,
        mask=mask,
        cu_seqlens=cu_seqlens,
    )
    return _mla_dispatcher.dispatch(q, k, v, **options)(q, k, v, **options)


__all__ = ["MLADispatcher", "MLASpec", "mla_attention"]
