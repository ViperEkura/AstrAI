"""Shared attention factory and KV-cache binding helper."""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from astrai.extension.attention import attention
from astrai.extension.attention import cuda as attention_cuda
from astrai.extension.runtime import is_available
from astrai.factory import BaseFactory
from astrai.model.kv_cache import DecodeKVCache, KVCache, PrefillKVCache


def _direct_prefill_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    kv_cache: PrefillKVCache,
    layer_id: int,
    *,
    mask: Optional[Tensor],
    is_causal: bool,
) -> Optional[Tensor]:
    """Write paged K/V, then attend over the input tensors with varlen."""
    if (
        mask is not None
        or not is_causal
        or q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or kv_cache.direct_slots is None
        or kv_cache.direct_cu_seqlens is None
        or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or (q.is_cuda and q.dtype not in (torch.float16, torch.bfloat16))
    ):
        return None
    handle = kv_cache.layer(layer_id)
    if not isinstance(handle, tuple) or len(handle) != 2:
        return None
    k_cache, v_cache = handle
    if (
        k_cache.ndim != 4
        or v_cache.ndim != 4
        or k_cache.shape != v_cache.shape
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
        or k_cache.dtype != q.dtype
        or v_cache.dtype != q.dtype
        or k_cache.size(-2) != k.size(1)
        or k_cache.size(-1) != k.size(2)
        or v_cache.size(-2) != v.size(1)
        or v_cache.size(-1) != v.size(2)
        or q.size(-1) != k.size(-1)
    ):
        return None
    k_flat = k.reshape(-1, k.size(-2), k.size(-1))
    v_flat = v.reshape(-1, v.size(-2), v.size(-1))
    slots = kv_cache.direct_slots
    if slots.numel() != k_flat.size(0):
        return None
    k_flat = k_flat.contiguous()
    v_flat = v_flat.contiguous()
    if q.is_cuda and is_available("attention"):
        attention_cuda.append_kvcache(
            k_cache,
            v_cache,
            k_flat,
            v_flat,
            kv_cache.cache_seqlens,
            kv_cache.page_table,
            kv_cache.direct_cu_seqlens,
        )
    else:
        k_cache.view(-1, k_cache.size(-2), k_cache.size(-1)).index_copy_(
            0, slots, k_flat
        )
        v_cache.view(-1, v_cache.size(-2), v_cache.size(-1)).index_copy_(
            0, slots, v_flat
        )
    out = attention(
        q.reshape(-1, q.size(-2), q.size(-1)),
        k_flat,
        v_flat,
        cu_seqlens_q=kv_cache.direct_cu_seqlens,
        is_causal=True,
    )
    return out.view(q.shape)


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    kv_cache: Optional[KVCache],
    layer_id: int,
    mask: Optional[Tensor],
    is_causal: bool,
    cu_seqlens: Optional[Tensor] = None,
) -> Tensor:
    """Bind the model layer's cache metadata to the tensor-only attention call."""
    if kv_cache is None:
        if cu_seqlens is not None:
            shape = q.shape
            out = attention(
                q.reshape(-1, shape[-2], shape[-1]),
                k.reshape(-1, k.size(-2), k.size(-1)),
                v.reshape(-1, v.size(-2), v.size(-1)),
                cu_seqlens_q=cu_seqlens,
                is_causal=is_causal,
            )
            return out.view(shape)
        return attention(q, k, v, mask=mask, is_causal=is_causal)
    if isinstance(kv_cache, PrefillKVCache) and kv_cache.direct_prefill:
        direct = _direct_prefill_attention(
            q, k, v, kv_cache, layer_id, mask=mask, is_causal=is_causal
        )
        if direct is not None:
            return direct
    shape = q.shape
    k_cache, v_cache = kv_cache.layer(layer_id)
    cu_seqlens_q, workspace = None, (None, None, None)
    if isinstance(kv_cache, DecodeKVCache):
        workspace = (
            kv_cache.o_part,
            kv_cache.ml_part,
            kv_cache.output,
        )
    else:
        cu_seqlens_q = kv_cache.cu_seqlens_q
        if cu_seqlens_q is None and q.ndim == 3:
            batch = kv_cache.cache_seqlens.size(0)
            q, k, v = (t.unflatten(0, (batch, kv_cache.q_len)) for t in (q, k, v))
    out = attention(
        q,
        k,
        v,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=kv_cache.cache_seqlens,
        page_table=kv_cache.page_table,
        cu_seqlens_q=cu_seqlens_q,
        mask=mask,
        is_causal=is_causal,
        workspace=workspace,
    )
    return out.view(shape) if out.ndim != len(shape) else out


class AttnFactory(BaseFactory[nn.Module]):
    pass


__all__ = ["AttnFactory", "scaled_dot_product_attention"]
