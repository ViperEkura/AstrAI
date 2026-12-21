"""Logical cache facade coordinating SlotPool, PagedPageManager, and RecurrentStateManager."""

from typing import Dict, List, Optional, Sequence, Tuple

from astrai.inference.cache.managers import (
    CacheController,
    PagedPageManager,
    RecurrentStateManager,
)
from astrai.inference.cache.pages import (
    Allocator,
    RadixCache,
    RecurrentSnapshotPool,
    RequestCacheState,
    SlotPool,
)
from astrai.inference.cache.pool import BlockPool
from astrai.inference.cache.storage import RecurrentStateStorage
from astrai.inference.core.request import Request


class CacheManager:
    """Own all logical cache allocation state for a physical :class:`BlockPool`."""

    def __init__(self, pool: BlockPool):
        self._pool = pool
        self._max_seq_len = pool.max_seq_len
        self._page_size = pool.page_size
        self._slots = SlotPool(pool.max_batch_size)
        self._states: Dict[str, RequestCacheState] = {}

        rec_storages = pool.storages_of(RecurrentStateStorage)
        self._recurrent: Optional[RecurrentStateManager] = None
        if rec_storages:
            snapshots: Optional[RecurrentSnapshotPool] = None
            if pool.prefix_cache_enabled:
                n_pages = pool.n_tokens // pool.page_size
                max_snaps = max(1, min(n_pages, max(pool.max_batch_size * 4, 16)))
                snapshots = RecurrentSnapshotPool(rec_storages, max_snaps)
            self._recurrent = RecurrentStateManager(
                rec_storages, page_size=pool.page_size, snapshots=snapshots
            )

        self._paged: Optional[PagedPageManager] = None
        if pool.has_paged:
            n_pages = pool.n_tokens // pool.page_size if not pool.contiguous else 0
            on_evict = (
                self._recurrent.discard_snapshots
                if (
                    self._recurrent is not None
                    and self._recurrent.snapshots is not None
                )
                else None
            )
            self._paged = PagedPageManager(
                n_pages=n_pages,
                page_size=pool.page_size,
                paged=not pool.contiguous,
                enable_prefix=pool.prefix_cache_enabled,
                on_evict=on_evict,
            )
        self._controllers: Tuple[CacheController, ...] = tuple(
            c for c in (self._paged, self._recurrent) if c is not None
        )

    @property
    def pool(self) -> BlockPool:
        return self._pool

    @property
    def allocator(self) -> Optional[Allocator]:
        return self._paged.allocator if self._paged is not None else None

    @property
    def prefix(self) -> Optional[RadixCache]:
        return self._paged.prefix if self._paged is not None else None

    @property
    def snapshots(self) -> Optional[RecurrentSnapshotPool]:
        return self._recurrent.snapshots if self._recurrent is not None else None

    @property
    def prefix_cache_enabled(self) -> bool:
        return self.prefix is not None

    @property
    def request_count(self) -> int:
        """Number of requests currently holding cache state."""
        return len(self._states)

    def alloc(
        self, requests: Sequence[Request], ends: Optional[Sequence[int]] = None
    ) -> List[bool]:
        """Reserve up to each exclusive token end, in input order."""
        if ends is not None and len(ends) != len(requests):
            raise ValueError("one allocation end is required per request")
        results: List[bool] = []
        dirty: List[RequestCacheState] = []
        for i, request in enumerate(requests):
            key = request.request_id
            end = len(request.prompt_ids) if ends is None else ends[i]
            state = self._states.get(key)
            if state is not None and state.owner != request.identity:
                results.append(False)
                continue
            if end < 0 or end > self._max_seq_len:
                results.append(False)
                continue
            if state is not None and end <= state.length:
                results.append(True)
                continue
            if state is None:
                slots = self._slots.alloc(1)
                if slots is None:
                    results.append(False)
                    continue
                slot = slots[0]
                pages: List[int] = []
                published = 0
                matched_page: Optional[int] = None
                if self._paged is not None:
                    lookup_limit = (
                        self._recurrent.clamp_lookup_end(end)
                        if self._recurrent is not None
                        else None
                    )
                    page_filter = (
                        self._recurrent.has_snapshot
                        if (
                            self._recurrent is not None
                            and self._recurrent.snapshots is not None
                        )
                        else None
                    )
                    prepared = self._paged.prepare(
                        request.prompt_ids,
                        end,
                        lookup_limit=lookup_limit,
                        page_filter=page_filter,
                    )
                    if prepared is None:
                        self._slots.free([slot])
                        results.append(False)
                        continue
                    pages, published = prepared
                    if published > 0:
                        matched_page = pages[published - 1]
                if self._recurrent is not None:
                    self._recurrent.restore_or_reset(slot, matched_page)
                state = RequestCacheState(
                    req_idx=slot,
                    owner=request.identity,
                    pages=pages,
                    published=published,
                )
                self._states[key] = state
                request.cache_slot = slot
                request.cached_tokens = published * self._page_size
            else:
                if self._paged is not None and not self._paged.extend(state, end):
                    results.append(False)
                    continue
            state.length = end
            dirty.append(state)
            results.append(True)
        if dirty and self._paged is not None and self._paged.allocator is not None:
            self._pool.flush_pages(dirty)
        return results

    def commit(self, requests: Sequence[Request], ends: Sequence[int]) -> None:
        """Commit completed token watermarks into prefix cache and snapshots."""
        if len(requests) != len(ends) or any(end < 0 for end in ends):
            raise ValueError("one nonnegative commit end is required per request")
        if self._paged is None:
            return
        for request, end in zip(requests, ends):
            state = self._states.get(request.request_id)
            if state is None or state.owner != request.identity:
                continue
            clamped = min(
                end,
                state.length,
                len(request.prompt_ids) + len(request.output_ids),
            )
            on_page_committed = None
            if (
                self._recurrent is not None
                and self._recurrent.snapshots is not None
                and request.num_computed_tokens <= clamped
            ):
                on_page_committed = self._recurrent.save_snapshot
            tokens = (
                request.prompt_ids + request.output_ids
                if request.output_ids
                else request.prompt_ids
            )
            self._paged.commit(
                state, tokens, clamped, on_page_committed=on_page_committed
            )

    def free(self, requests: Sequence[Request]) -> None:
        """Release retired request slots, pages, and recurrent state."""
        retired: List[RequestCacheState] = []
        for request in requests:
            state = self._states.get(request.request_id)
            if state is None or state.owner != request.identity:
                continue
            del self._states[request.request_id]
            retired.append(state)
            request.cache_slot = -1
            request.cached_tokens = 0
        if not retired:
            return
        if self._recurrent is not None:
            self._recurrent.reset([state.req_idx for state in retired])
        if self._paged is not None:
            self._paged.free(retired)
        self._slots.free([state.req_idx for state in retired])

    def constrain_prefill(self, request: Request, start: int, count: int) -> int:
        """Align a prefill chunk to page boundaries when recurrent snapshots are active."""
        if self._recurrent is None:
            return count
        return self._recurrent.constrain_prefill(len(request.prompt_ids), start, count)

    def clear_prefix_cache(self) -> int:
        """Drop reusable prefix entries once all active requests are released."""
        if self._states:
            raise RuntimeError("Cannot invalidate KV cache while requests are active")
        cleared = self._paged.clear() if self._paged is not None else 0
        if self._recurrent is not None:
            self._recurrent.clear_snapshots()
        return cleared

    def can_ever_fit(self, n_tokens: int) -> bool:
        """Whether a request of ``n_tokens`` could ever be admitted."""
        if n_tokens > self._max_seq_len:
            return False
        return self._paged is None or self._paged.can_ever_fit(n_tokens)
