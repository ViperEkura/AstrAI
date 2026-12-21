"""Pure physical BlockPool backed by polymorphic CacheSpec factories."""

from typing import Any, List, Optional, Sequence, Tuple, Type, TypeVar

import torch

from astrai.inference.cache.pages import RequestCacheState
from astrai.inference.cache.specs import CacheAllocContext, CacheLayout, PagedKVSpec
from astrai.inference.cache.storage import CacheStorage, RecurrentStateStorage

_StorageT = TypeVar("_StorageT", bound=CacheStorage)


class BlockPool:
    """Pure physical container owning cache storages, layer handles, and page table.

    Logical allocation state (slot pool, page allocator, prefix radix tree,
    recurrent snapshots) is owned exclusively by :class:`CacheManager`.
    """

    def __init__(
        self,
        layout: CacheLayout,
        *,
        max_batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        page_size: int = 1,
        n_tokens: Optional[int] = None,
        enable_prefix_cache: Optional[bool] = None,
    ):
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.layout = layout
        self.page_size = page_size
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype
        self.has_paged = layout.has_paged
        self.head_dim = layout.head_dim
        self.enable_prefix_cache = enable_prefix_cache

        self.contiguous = (n_tokens is None) if self.has_paged else True
        pages_per_req = (
            (max_seq_len + page_size - 1) // page_size if self.has_paged else 0
        )
        if not self.has_paged:
            self.n_tokens = 0
        elif self.contiguous:
            self.n_tokens = max_batch_size * pages_per_req * page_size
        else:
            self.n_tokens = n_tokens
        if self.n_tokens > torch.iinfo(torch.int32).max:
            raise ValueError("KV cache token count exceeds the int32 slot index limit")

        ctx = CacheAllocContext(
            max_batch_size=max_batch_size,
            n_tokens=self.n_tokens,
            page_size=page_size,
            device=device,
            dtype=dtype,
        )
        self.storages: Tuple[CacheStorage, ...] = tuple(
            spec.create_storage(ctx) for spec in layout.specs
        )

        handles: List[Any] = [None] * len(layout.layer_types)
        for storage in self.storages:
            for layer_id in storage.layer_ids:
                handles[layer_id] = storage.handle(layer_id)
        self.layer_handles: Tuple[Any, ...] = tuple(handles)

        self.page_table_version = 0
        self.page_table = torch.zeros(
            (max_batch_size, pages_per_req), dtype=torch.int32, device=device
        )
        if self.has_paged and self.contiguous:
            self.page_table.copy_(
                torch.arange(
                    max_batch_size * pages_per_req, dtype=torch.int32, device=device
                ).view(max_batch_size, pages_per_req)
            )

    @classmethod
    def for_kv(
        cls,
        *,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        page_size: int = 1,
        n_tokens: Optional[int] = None,
        enable_prefix_cache: Optional[bool] = None,
    ) -> "BlockPool":
        """Convenience factory for homogeneous GQA K/V pools."""
        spec = PagedKVSpec(
            layer_ids=tuple(range(n_layers)),
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
        )
        layout = CacheLayout(
            layer_types=("gqa",) * n_layers,
            specs=(spec,) if n_layers > 0 else (),
        )
        return cls(
            layout,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
            page_size=page_size,
            n_tokens=n_tokens,
            enable_prefix_cache=enable_prefix_cache,
        )

    def flush_pages(self, states: Sequence[RequestCacheState]) -> None:
        """Write newly assigned page IDs into the device page table."""
        dirty = [s for s in states if s._flushed < len(s.pages)]
        if not dirty:
            return
        if len(dirty) == 1:
            state = dirty[0]
            values = torch.tensor(
                state.pages[state._flushed :],
                dtype=torch.int32,
                device=self.page_table.device,
            )
            indices = (state.req_idx, slice(state._flushed, len(state.pages)))
        else:
            updates = [
                (s.req_idx, col, s.pages[col])
                for s in dirty
                for col in range(s._flushed, len(s.pages))
            ]
            rows, columns, values = torch.tensor(
                updates, device=self.page_table.device, dtype=torch.int32
            ).unbind(1)
            indices = (rows, columns)
        self.page_table[indices] = values
        self.page_table_version += 1
        for state in dirty:
            state._flushed = len(state.pages)

    def storages_of(self, storage_type: Type[_StorageT]) -> Tuple[_StorageT, ...]:
        """Return all storages matching *storage_type*."""
        return tuple(s for s in self.storages if isinstance(s, storage_type))

    @property
    def has_recurrent(self) -> bool:
        return bool(self.storages_of(RecurrentStateStorage))

    @property
    def prefix_cache_enabled(self) -> bool:
        if not self.has_paged or self.contiguous or self.page_size <= 1:
            return False
        return True if self.enable_prefix_cache is None else self.enable_prefix_cache
