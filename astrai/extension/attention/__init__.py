"""Attention dispatcher and public entry point."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from astrai.extension.attention import cuda, flash, native
from astrai.extension.attention.mla import (
    FlashAttnVarlenFunc,
    FlashMLASchedMeta,
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
    flash_mla_with_kvcache,
    get_mla_metadata,
    mla_attention,
    mla_dispatcher,
    mla_kvcache_dispatcher,
    mla_varlen_dispatcher,
    mla_with_kvcache,
)
from astrai.extension.runtime import (
    Backend,
    Dispatcher,
    ExplicitSelectionError,
    needs_backward,
)


def _select_attention(
    choice,
    origin,
    q,
    k,
    v,
    mask,
    is_causal,
    scale=None,
    *,
    k_cache=None,
):
    mode = "cache" if k_cache is not None else "varlen" if q.ndim == 3 else "dense"
    need_bwd = needs_backward(q, k, v)
    name = {
        "dense": "forward",
        "varlen": "forward_varlen",
        "cache": "forward_cache",
    }[mode]

    if choice in ("torch", "torch_native"):
        return getattr(native, name)
    if choice == "cuda":
        if not need_bwd and cuda.supports(q, mask, is_causal, scale):
            return getattr(cuda, name)
    elif choice == "cuda_consistent":
        if (
            mode != "varlen"
            and (mode == "dense" or not need_bwd)
            and q.dtype == torch.bfloat16
            and cuda.supports(q, mask, is_causal, scale)
        ):
            return (
                cuda.forward_consistent
                if mode == "dense"
                else cuda.forward_cache_consistent
            )
    elif choice == "flash":
        if (
            mode != "varlen"
            and (mode == "dense" or not need_bwd)
            and flash.supports(q, mask)
        ):
            return getattr(flash, name)
    elif choice is not None and origin in ("explicit", "context"):
        raise ValueError(f"Unknown attention implementation: {choice!r}")

    if choice is not None and origin in ("explicit", "context"):
        raise ExplicitSelectionError(
            f"Explicitly-set attention implementation {choice!r} cannot handle this {mode} call"
        )

    if mode != "dense" and not need_bwd and cuda.supports(q, mask, is_causal, scale):
        return getattr(cuda, name)
    if mode == "dense" and flash.supports(q, mask):
        return flash.forward
    return getattr(native, name)


attention_dispatcher = Dispatcher(
    "attention",
    (
        Backend("cuda", cuda.forward),
        Backend("cuda_consistent", cuda.forward_consistent, auto=False),
        Backend("flash", flash.forward),
        Backend("torch", native.forward, aliases=("torch_native",)),
    ),
    select_fn=_select_attention,
)


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Optional[Tensor] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
    cu_seqlens_q: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    k_cache: Optional[Tensor] = None,
    v_cache: Optional[Tensor] = None,
    cache_seqlens: Optional[Tensor] = None,
    page_table: Optional[Tensor] = None,
    workspace: Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]] = (
        None,
        None,
        None,
    ),
) -> Tensor:
    """Attend over dense or packed inputs, optionally appending K/V to a cache."""
    if any(t is not None for t in (k_cache, v_cache, cache_seqlens, page_table)):
        if any(t is None for t in (k_cache, v_cache, cache_seqlens, page_table)):
            raise ValueError(
                "cache requires k_cache, v_cache, cache_seqlens and page_table"
            )
        if cu_seqlens_k is not None or scale is not None:
            raise ValueError(
                "cache attention does not accept cu_seqlens_k or custom scale"
            )
    else:
        if any(t is not None for t in workspace):
            raise ValueError("attention workspace requires a cache")
        if q.ndim == 4 and (cu_seqlens_q is not None or cu_seqlens_k is not None):
            raise ValueError("dense attention does not take sequence offsets")
        if q.ndim == 3:
            if cu_seqlens_q is None:
                raise ValueError("3D attention requires cu_seqlens_q without a cache")
            if mask is not None:
                raise ValueError("varlen attention does not accept an explicit mask")
    selected = attention_dispatcher.select(
        q, k, v, mask, is_causal, scale=scale, k_cache=k_cache
    )
    if k_cache is not None:
        return selected(
            q,
            k_cache,
            v_cache,
            k,
            v,
            cache_seqlens,
            page_table,
            cu_seqlens_q,
            mask,
            is_causal,
            workspace,
        )
    if q.ndim == 3:
        return selected(q, k, v, cu_seqlens_q, cu_seqlens_k, is_causal, scale)
    return selected(q, k, v, mask, is_causal, scale=scale)


__all__ = [
    "FlashAttnVarlenFunc",
    "FlashMLASchedMeta",
    "attention",
    "attention_dispatcher",
    "flash_attn_varlen_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_mla_with_kvcache",
    "get_mla_metadata",
    "mla_attention",
    "mla_dispatcher",
    "mla_kvcache_dispatcher",
    "mla_varlen_dispatcher",
    "mla_with_kvcache",
]
