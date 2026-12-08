"""Stateless adapters for the three native attention entries over ``torch.ops.astrai``."""

from typing import Optional, Tuple

import torch

from astrai.extension.runtime.loader import require_op

_attention_op = require_op("attention", "attention")
_attention_varlen_op = require_op("attention", "attention_varlen")
_attention_with_kvcache_op = require_op("attention", "attention_with_kvcache")
from torch import Tensor

ROLLOUT_KV_SPLIT_SIZE = 256


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Optional[Tensor] = None,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
    kv_split_size: int = 0,
) -> Tensor:
    return _attention_op(q, k, v, mask, scale, is_causal, kv_split_size)


def attention_varlen(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Optional[Tensor],
    is_causal: bool,
    scale: Optional[float],
) -> Tensor:
    return _attention_varlen_op(q, k, v, cu_seqlens_q, cu_seqlens_k, is_causal, scale)


def attention_with_kvcache(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    cache_seqlens: Tensor,
    page_table: Tensor,
    cu_seqlens_q: Optional[Tensor],
    mask: Optional[Tensor],
    is_causal: bool,
    *,
    workspace: Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]] = (
        None,
        None,
        None,
    ),
    kv_split_size: int = 0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> Tensor:
    return _attention_with_kvcache_op(
        q,
        k_cache,
        v_cache,
        k_new,
        v_new,
        cache_seqlens,
        page_table,
        cu_seqlens_q,
        mask,
        is_causal,
        kv_split_size,
        *workspace,
        k_scale,
        v_scale,
    )
