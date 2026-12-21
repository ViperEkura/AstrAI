"""Explicit logical cache managers composed inside :class:`CacheManager`."""

from typing import Callable, List, Optional, Protocol, Sequence, Tuple

from astrai.inference.cache.pages import (
    Allocator,
    RadixCache,
    RecurrentSnapshotPool,
    RequestCacheState,
)
from astrai.inference.cache.storage import RecurrentStateStorage


class CacheController(Protocol):
    """Lifecycle hook implemented by each logical cache subsystem."""

    def on_evict(self, page_idxs: Sequence[int]) -> None: ...
    def clamp_lookup_end(self, end: int) -> int: ...
    def constrain_prefill(self, prompt_len: int, start: int, count: int) -> int: ...


class PagedPageManager:
    """Owns logical page allocation and optional RadixCache prefix indexing."""

    def __init__(
        self,
        *,
        n_pages: int,
        page_size: int,
        paged: bool,
        enable_prefix: bool,
        on_evict: Optional[Callable[[Sequence[int]], None]] = None,
    ):
        self._page_size = page_size
        self.allocator: Optional[Allocator] = Allocator(n_pages) if paged else None
        self.prefix: Optional[RadixCache] = (
            RadixCache(page_size) if (paged and enable_prefix) else None
        )
        self._on_evict = on_evict

        if self.allocator is not None and self.prefix is not None:

            def _evict(idx: int) -> List[int]:
                revoked = self.prefix.evict(idx)
                if revoked and self._on_evict is not None:
                    self._on_evict(revoked)
                return revoked

            self.allocator.on_evict = _evict

    def _needed_pages(self, current_pages: int, end: int) -> int:
        return (end + self._page_size - 1) // self._page_size - current_pages

    def prepare(
        self,
        prompt_ids: Sequence[int],
        end: int,
        *,
        lookup_limit: Optional[int] = None,
        page_filter: Optional[Callable[[int], bool]] = None,
    ) -> Optional[Tuple[List[int], int]]:
        """Match prefix pages and allocate any missing pages for a new request.

        Returns ``(pages, published_count)`` or ``None`` when out of pages.
        """
        pages: List[int] = []
        published = 0
        if self.prefix is not None and self.allocator is not None:
            limit = min(end, len(prompt_ids))
            if lookup_limit is not None:
                limit = min(limit, lookup_limit)
            tokens = (
                list(prompt_ids[:limit])
                if limit < len(prompt_ids)
                else list(prompt_ids)
            )
            matched = self.prefix.lookup(tokens)
            if page_filter is not None and matched:
                depth = len(matched)
                while depth > 0 and not page_filter(matched[depth - 1]):
                    depth -= 1
                matched = matched[:depth]
            pages = matched
            for page in pages:
                self.allocator.inc_ref(page)
            published = len(pages)

        if self.allocator is not None:
            needed = self._needed_pages(len(pages), end)
            if needed > 0:
                extra = self.allocator.alloc_many(needed)
                if extra is None:
                    self.allocator.free_many(
                        pages, self.prefix.has_page if self.prefix else None
                    )
                    return None
                pages.extend(extra)
        return pages, published

    def extend(self, state: RequestCacheState, end: int) -> bool:
        if self.allocator is None:
            return True
        needed = self._needed_pages(len(state.pages), end)
        if needed <= 0:
            return True
        extra = self.allocator.alloc_many(needed)
        if extra is None:
            return False
        state.pages.extend(extra)
        return True

    def commit(
        self,
        state: RequestCacheState,
        token_ids: Sequence[int],
        end: int,
        *,
        on_page_committed: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        if self.prefix is None or self.allocator is None:
            return
        full_pages = min(end // self._page_size, len(state.pages))
        if full_pages <= state.published:
            return
        tokens = list(token_ids)
        for page_pos in range(state.published, full_pages):
            page_idx = state.pages[page_pos]
            evicted = self.prefix.record(page_idx, tokens, page_pos)
            if evicted:
                self.allocator.discard_cached(evicted)
                if self._on_evict is not None:
                    self._on_evict(evicted)
            if on_page_committed is not None:
                on_page_committed(page_idx, state.req_idx)
        state.published = full_pages

    def free(self, states: Sequence[RequestCacheState]) -> None:
        if self.allocator is None:
            return
        pages = [page for state in states for page in state.pages]
        if pages:
            self.allocator.free_many(
                pages, self.prefix.has_page if self.prefix else None
            )

    def can_ever_fit(self, n_tokens: int) -> bool:
        if self.allocator is None:
            return True
        return self.allocator.can_ever_satisfy(
            (n_tokens + self._page_size - 1) // self._page_size
        )

    def on_evict(self, page_idxs: Sequence[int]) -> None:
        return None

    def clamp_lookup_end(self, end: int) -> int:
        return end

    def constrain_prefill(self, prompt_len: int, start: int, count: int) -> int:
        return count

    def clear(self) -> int:
        if self.prefix is None or self.allocator is None:
            return 0
        return self.allocator.clear_cached()


class RecurrentStateManager:
    """Owns recurrent slot reset and optional page-aligned snapshot prefix reuse."""

    def __init__(
        self,
        storages: Sequence[RecurrentStateStorage],
        *,
        page_size: int = 1,
        snapshots: Optional[RecurrentSnapshotPool] = None,
    ):
        self._storages: Tuple[RecurrentStateStorage, ...] = tuple(storages)
        self._page_size = page_size
        self.snapshots: Optional[RecurrentSnapshotPool] = snapshots

    def reset(self, slots: Sequence[int]) -> None:
        if not slots:
            return
        for storage in self._storages:
            storage.reset_slots(slots)

    def clamp_lookup_end(self, end: int) -> int:
        # Leave at least the final prompt token uncached so prefill starts
        # strictly at cached_tokens without double-stepping recurrent state.
        return max(0, end - 1) if self.snapshots is not None else end

    def has_snapshot(self, page_idx: int) -> bool:
        return self.snapshots is not None and self.snapshots.has(page_idx)

    def restore_or_reset(self, req_slot: int, matched_page: Optional[int]) -> None:
        restored = (
            self.snapshots is not None
            and matched_page is not None
            and self.snapshots.restore(matched_page, req_slot, self._storages)
        )
        if not restored:
            self.reset([req_slot])

    def save_snapshot(self, page_idx: int, req_slot: int) -> None:
        if self.snapshots is not None:
            self.snapshots.save(page_idx, req_slot, self._storages)

    def on_evict(self, page_idxs: Sequence[int]) -> None:
        self.discard_snapshots(page_idxs)

    def discard_snapshots(self, page_idxs: Sequence[int]) -> int:
        if self.snapshots is None:
            return 0
        return self.snapshots.discard(page_idxs)

    def clear_snapshots(self) -> int:
        if self.snapshots is None:
            return 0
        return self.snapshots.clear()

    def constrain_prefill(self, prompt_len: int, start: int, count: int) -> int:
        if self.snapshots is None:
            return count
        boundary = ((prompt_len - 1) // self._page_size) * self._page_size
        if start < boundary and start + count > boundary:
            return boundary - start
        return count
