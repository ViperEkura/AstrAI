"""Shared attention factory and KV-cache binding helper."""

from typing import Optional, Tuple

import torch.nn as nn
from torch import Tensor

from astrai.extension.attention import attention
from astrai.factory import BaseFactory
from astrai.model.kv_cache import DecodeKVCache, KVCache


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
    window: Optional[Tuple[int, int]] = None,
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
                # Forwarded, not dropped: the packed operator has no windowed
                # path yet and raises, which beats silently attending globally
                # in a model that was configured with a sliding window.
                window=window,
            )
            return out.view(shape)
        return attention(q, k, v, mask=mask, is_causal=is_causal, window=window)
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
        window=window,
    )
    return out.view(shape) if out.ndim != len(shape) else out


class AttnFactory(BaseFactory[nn.Module]):
    pass


__all__ = ["AttnFactory", "scaled_dot_product_attention"]
