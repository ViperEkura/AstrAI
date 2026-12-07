"""MLA attention dispatch (family "mla").

Multi-head latent attention attends with Q/K of ``qk_head_dim`` and V of
``v_head_dim``. The two widths differ by construction — DeepSeek-V3 pairs a
192-wide key with a 128-wide value — which the generic ``attention`` operator
cannot express, because it requires one width for all three. That is the whole
reason this operator exists separately, and it is also why the absorbed decode
path can attend over the latent: there V is the latent prefix, far narrower than
the reconstructed value.

The reference below is the only implementation. A fused absorbed-decode kernel
was written and measured on an RTX 5060 Ti: it reached 0.4x-1.2x of torch's
scaled dot product attention depending on cache length, because it walks the
latent twice (scores, then values) while SDPA's decode kernel has a single-pass
tuned path. It was therefore dropped rather than kept behind a flag, and the
operator routes everything to torch. The dispatcher stays because selection,
capability checks and the packed-segment contract are what the model layer and
the test suite call into: a future kernel registers as one more branch in
:meth:`MLADispatcher.select` without touching any caller.

Layout: ``[batch, seq, heads, dim]`` with a batch axis. Packed batches pass
``cu_seqlens`` and are attended segment by segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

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
from astrai.extension.backend.rotary import apply_rotary_emb
from astrai.extension.kernel.mla import mla_absorb_step as _cuda_absorb_kernel
from astrai.extension.runtime.loader import is_available
from astrai.extension.runtime.operation import (
    ExplicitSelectionError,
    OpDispatcher,
    OpSpec,
)

#: Implementations this operator can select; mirrors the branches in ``select``.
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
    """Scaled dot product attention with an independent V width."""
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
    """Per-segment dense attention; documents never see each other."""
    pieces = []
    for start, end in zip(offsets, offsets[1:]):
        if end == start:
            continue
        # Segments live on the sequence axis, so the batch axis is preserved.
        pieces.append(
            _torch_dense(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                is_causal=is_causal,
                scale=scale,
                window=None,
                mask=None,
            )
        )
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
    """Reference path: torch scaled dot product attention, dense or segmented."""
    if cu_seqlens is None:
        return _torch_dense(
            q, k, v, is_causal=is_causal, scale=scale, window=window, mask=mask
        )
    return _torch_segments(
        q,
        k,
        v,
        [int(offset) for offset in cu_seqlens],
        is_causal=is_causal,
        scale=scale,
    )


@dataclass(frozen=True)
class MLASpec(OpSpec):
    """What a candidate implementation has to accept."""

    qk_head_dim: int
    v_head_dim: int
    q_len: int
    mode: str
    masked: bool
    windowed: bool
    is_causal: bool

    @property
    def operation(self) -> str:
        return "mla"


class MLADispatcher(OpDispatcher[MLASpec]):
    @property
    def operation(self) -> str:
        return "mla"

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
            needs_backward=torch.is_grad_enabled()
            and any(t.requires_grad for t in (q, k, v)),
            qk_head_dim=q.size(-1),
            v_head_dim=v.size(-1),
            q_len=q.size(1),
            mode="ragged" if cu_seqlens is not None else "dense",
            masked=mask is not None,
            windowed=window is not None,
            is_causal=bool(is_causal),
        )

    def select(
        self,
        spec: MLASpec,
        choice: Any,
        origin: str,
        *args: Any,
        **kwargs: Any,
    ):
        if choice == "torch" or choice is _torch_mla:
            return _torch_mla
        if callable(choice):
            supports = getattr(choice, "supports_call", None)
            if supports is None or supports(spec):
                return choice
            if origin in ("explicit", "context"):
                raise ExplicitSelectionError(
                    "Explicitly-set mla implementation cannot handle this call"
                )
            return _torch_mla
        if origin in ("explicit", "context"):
            raise ValueError(
                f"Unknown mla implementation: {choice!r}; "
                f"available: {', '.join(_IMPLEMENTATIONS)}"
            )
        return _torch_mla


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
    """Dense or ragged attention with independent Q/K and V widths.

    Args:
        q: ``[batch, seq, heads, qk_head_dim]``.
        k: ``[batch, seq, kv_heads, qk_head_dim]``.
        v: ``[batch, seq, kv_heads, v_head_dim]``. ``v_head_dim`` may differ from
            ``qk_head_dim``, which is what makes the materialized MLA path and
            the absorbed latent path share this operator.
        is_causal: bottom-right causal visibility.
        scale: defaults to ``1 / sqrt(qk_head_dim)``.
        window: ``(left, right)`` in tokens, ``-1`` unbounded.
        mask: bool or additive mask broadcastable to ``[B, 1, S, S]``.
        cu_seqlens: per-segment offsets; segments are attended independently.

    Returns:
        ``[batch, seq, heads, v_head_dim]``.
    """
    # Only reject ambiguous routing options here; implementations check tensors.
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
        offsets = [int(offset) for offset in cu_seqlens]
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
    selected = _mla_dispatcher.dispatch(q, k, v, **options)
    return selected(q, k, v, **options)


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
        return "mla"


class MLAAbsorbDispatcher(OpDispatcher[MLAAbsorbSpec]):
    @property
    def operation(self) -> str:
        return "mla"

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
            needs_backward=torch.is_grad_enabled()
            and any(t.requires_grad for t in (q_nope, w_uk, q_rope, c_kv)),
            heads=q_nope.shape[1],
            nope=q_nope.shape[2],
            lora=w_uk.shape[2],
            rope=q_rope.shape[2],
        )

    def select(
        self,
        spec: MLAAbsorbSpec,
        choice: Any,
        origin: str,
        *tensors: Any,
        scale: float = 1.0,
    ):
        if choice == "torch" or choice is _torch_absorb:
            return _torch_absorb
        if choice is None or choice == "cuda" or choice is _cuda_absorb:
            if _absorb_cuda_capable(spec, *tensors):
                return _cuda_absorb
            if choice is not None and origin in ("explicit", "context"):
                raise ExplicitSelectionError(
                    "Explicitly-set mla cuda cannot handle this absorb call"
                )
            return _torch_absorb
        if callable(choice):
            supports = getattr(choice, "supports_call", None)
            if supports is None or supports(spec):
                return choice
            if origin in ("explicit", "context"):
                raise ExplicitSelectionError(
                    "Explicitly-set mla implementation cannot handle this absorb call"
                )
            return _torch_absorb
        if origin in ("explicit", "context"):
            raise ValueError(
                f"Unknown mla implementation: {choice!r}; "
                f"available: {', '.join(_IMPLEMENTATIONS)}"
            )
        return _torch_absorb


def _absorb_cuda_capable(spec: MLAAbsorbSpec, *tensors: Any) -> bool:
    """Whether the fused absorb kernel accepts this call.

    It is forward-only, covers the three activation dtypes the layer produces,
    and needs the rotary width to be a whole number of interleaved pairs. The
    outer axes stay strided: these tensors are slices of wider projections, so
    demanding contiguity would silently exclude every real call — only the
    innermost axis has to be dense.
    """
    return (
        spec.device.type == "cuda"
        and spec.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and not spec.needs_backward
        and spec.heads >= 1
        and spec.nope >= 1
        and spec.lora >= 1
        and spec.rope >= 2
        and spec.rope % 2 == 0
        and all(t.stride(-1) == 1 for t in tensors)
        and is_available("mla")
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
    "MLADispatcher",
    "MLASpec",
    "mla_absorb_step",
    "mla_attention",
]
