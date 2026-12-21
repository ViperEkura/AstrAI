"""Shared attention factory and KV-cache binding helper."""

from abc import ABC, abstractmethod
from typing import Optional

import torch.nn as nn
from torch import Tensor

from astrai.config.model_config import TransformerConfig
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


class BaseAttention(nn.Module, ABC):
    """Abstract contract for attention layers registered in :class:`AttnFactory`."""

    @classmethod
    def rotary_dim(cls, config: TransformerConfig) -> Optional[int]:
        """Return the RoPE dimension required by this attention type, or None."""
        return None

    @classmethod
    @abstractmethod
    def from_config(cls, config: TransformerConfig, layer_id: int) -> "BaseAttention":
        """Construct one layer directly from a typed :class:`TransformerConfig`."""


class AttnFactory(BaseFactory[BaseAttention]):
    pass


__all__ = ["AttnFactory", "BaseAttention", "scaled_dot_product_attention"]
