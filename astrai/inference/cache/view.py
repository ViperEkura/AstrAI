"""Single-table per-layer cache views passed via ForwardContext."""

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple, Union

from torch import Tensor


@dataclass(frozen=True)
class LatentLayerHandle:
    """Single-layer MLA cache handle stored in :attr:`BaseKVCache.layers`."""

    storage: Any
    buffer: Tensor
    layer_id: int


@dataclass
class BaseKVCache:
    """Single-table per-layer cache facade and workspace metadata for one step."""

    layers: Tuple[Any, ...]
    page_table: Tensor
    cache_seqlens: Tensor
    req_indices: Optional[Tensor] = field(default=None, kw_only=True, repr=False)
    is_decode: bool = field(default=False, init=False)

    def layer(self, index: int) -> Any:
        handle = self.layers[index]
        if handle is None:
            raise KeyError(f"layer {index} has no cache handle attached")
        return handle


@dataclass
class PrefillKVCache(BaseKVCache):
    cu_seqlens_q: Optional[Tensor]
    q_len: Optional[int] = field(default=None, kw_only=True)
    is_decode: bool = field(default=False, init=False)


@dataclass
class DecodeKVCache(BaseKVCache):
    o_part: Tensor
    ml_part: Tensor
    output: Tensor
    is_decode: bool = field(default=True, init=False)


KVCache = Union[PrefillKVCache, DecodeKVCache]

__all__ = [
    "BaseKVCache",
    "DecodeKVCache",
    "KVCache",
    "LatentLayerHandle",
    "PrefillKVCache",
]
