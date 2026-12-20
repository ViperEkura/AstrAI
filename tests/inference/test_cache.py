"""Tests for KV-cache page allocator, radix prefix cache, and prefix reuse."""

import random

import pytest
import torch

from astrai.inference.cache import Allocator, RadixCache
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.request import Request
from astrai.model.kv_cache import KVStorage
from tests.support.cache import (
    appended_slots,
    assert_allocator_cache_consistent,
    assert_prefix_reachable,
    bind_cache,
    make_cache_workspace,
    make_paged_pool,
    make_paged_pool_ps64,
    physical_slots,
)
from tests.support.cache import kv_device as kv_device


def test_allocator_alloc_free_cycle():
    alloc = Allocator(4)
    a = alloc.alloc()
    b = alloc.alloc()
    assert a != b
    alloc.free(a)
    alloc.free(b)
    c = alloc.alloc()
    assert c in (a, b)


def test_allocator_alloc_when_full():
    alloc = Allocator(2)
    alloc.alloc()
    alloc.alloc()
    assert alloc.alloc() == -1


def test_prefix_cache_lookup_returns_hits():
    token_ids = list(range(256))
    prefix = RadixCache(64)
    pages = [0, 1, 2, 3]
    for i, p in enumerate(pages):
        prefix.record(p, token_ids, i)
    hits = prefix.lookup(token_ids)
    assert hits == pages


def test_prefix_cache_lookup_stops_at_first_miss():
    token_ids = list(range(256))
    prefix = RadixCache(64)
    prefix.record(0, token_ids, 0)
    prefix.record(1, [99] * 64, 1)
    hits = prefix.lookup(token_ids)
    assert len(hits) == 1
    assert hits[0] == 0


def test_prefix_cache_on_evict_clears_mappings():
    prefix = RadixCache(64)
    assert not prefix.has_page(0)
    prefix.record(0, list(range(64)), 0)
    assert prefix.has_page(0)
    prefix.evict(0)
    assert not prefix.has_page(0)


def test_prefix_cache_does_not_reuse_page_without_parent_prefix():
    prefix = RadixCache(2)
    prefix.record(0, [1, 2, 3, 4], 0)
    prefix.record(1, [1, 2, 3, 4, 5, 6], 1)
    prefix.record(2, [9, 10, 5, 6], 0)
    prefix.record(3, [9, 10, 5, 6, 7, 8], 1)
    assert prefix.lookup([1, 2, 3, 4, 5, 6]) == [0, 1]
    assert prefix.lookup([9, 10, 5, 6, 7, 8]) == [2, 3]


def test_prefix_cache_shares_branch_prefix():
    prefix = RadixCache(2)
    prefix.record(0, [1, 2, 3, 4], 0)
    prefix.record(1, [1, 2, 3, 4], 1)
    prefix.record(2, [1, 2, 7, 8], 1)
    assert prefix.lookup([1, 2, 3, 4]) == [0, 1]
    assert prefix.lookup([1, 2, 7, 8]) == [0, 2]
    prefix.evict(1)
    assert prefix.lookup([1, 2, 3, 4]) == [0]
    assert prefix.lookup([1, 2, 7, 8]) == [0, 2]


def test_prefix_cache_does_not_record_partial_page():
    prefix = RadixCache(4)
    prefix.record(0, [1, 2, 3, 4, 5, 6], 0)
    prefix.record(1, [1, 2, 3, 4, 5, 6], 1)
    assert prefix.lookup([1, 2, 3, 4, 5, 6]) == [0]

    prefix.record(1, [1, 2, 3, 4, 5, 6, 7, 8], 1)
    assert prefix.lookup([1, 2, 3, 4, 5, 6, 7, 8]) == [0, 1]


def test_prefix_cache_repeated_record_preserves_descendants_and_branches():
    prefix = RadixCache(2)
    prompt = [1, 2, 3, 4, 5, 6]
    for i in range(3):
        prefix.record(i, prompt, i)
    branch = [1, 2, 7, 8]
    prefix.record(3, branch, 1)
    original_nodes = dict(prefix._page_to_node)

    for _ in range(3):
        for i in range(3):
            assert prefix.record(i, prompt, i) == []
        assert prefix.lookup(prompt) == [0, 1, 2]
        assert prefix.lookup(branch) == [0, 3]
        assert prefix._page_to_node == original_nodes
        assert_prefix_reachable(prefix)


@pytest.mark.parametrize("victim, revoked", [(0, {0, 1, 2, 3}), (1, {1, 2})])
def test_prefix_cache_ancestor_eviction_revokes_only_its_subtree(victim, revoked):
    prefix = RadixCache(2)
    prompt = [1, 2, 3, 4, 5, 6]
    for i in range(3):
        prefix.record(i, prompt, i)
    prefix.record(3, [1, 2, 7, 8], 1)
    prefix.record(4, [9, 10], 0)

    assert set(prefix.evict(victim)) == revoked
    assert prefix.evict(victim) == []
    assert prefix.lookup(prompt) == ([] if victim == 0 else [0])
    assert prefix.lookup([1, 2, 7, 8]) == ([] if victim == 0 else [0, 3])
    assert prefix.lookup([9, 10]) == [4]
    for page in range(5):
        assert prefix.has_page(page) == (page not in revoked)
    assert_prefix_reachable(prefix)


def test_prefix_cache_relocating_physical_page_revokes_old_descendants():
    prefix = RadixCache(2)
    prompt = [1, 2, 3, 4, 5, 6]
    for i in range(3):
        prefix.record(i, prompt, i)

    assert set(prefix.record(0, [9, 10], 0)) == {1, 2}
    assert prefix.lookup(prompt) == []
    assert prefix.lookup([9, 10]) == [0]
    assert not prefix.has_page(1)
    assert not prefix.has_page(2)
    assert_prefix_reachable(prefix)


def test_prefix_cache_replacing_same_prefix_preserves_descendants():
    prefix = RadixCache(2)
    prompt = [1, 2, 3, 4, 5, 6]
    for i in range(3):
        prefix.record(i, prompt, i)

    assert prefix.record(3, prompt, 0) == [0]
    assert prefix.lookup(prompt) == [3, 1, 2]
    assert not prefix.has_page(0)
    assert_prefix_reachable(prefix)
    assert set(prefix.evict(3)) == {1, 2, 3}
    assert not prefix._page_to_node


def test_prefix_cache_does_not_index_unreachable_descendant():
    prefix = RadixCache(2)
    prompt = [1, 2, 3, 4]
    assert prefix.record(1, prompt, 1) == []
    assert not prefix.has_page(1)
    prefix.record(0, prompt, 0)
    assert prefix.lookup(prompt) == [0]
    prefix.record(1, prompt, 1)
    assert prefix.lookup(prompt) == [0, 1]
    assert_prefix_reachable(prefix)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("hold_descendant", [False, True])
def test_allocator_ancestor_eviction_reclaims_only_unreferenced_pages(
    batched, hold_descendant
):
    alloc = Allocator(4)
    prefix = RadixCache(2)
    alloc.on_evict = prefix.evict
    assert alloc.alloc_many(4) == [0, 1, 2, 3]
    prompt = [1, 2, 3, 4, 5, 6]
    for i in range(3):
        prefix.record(i, prompt, i)
    prefix.record(3, [9, 10], 0)
    released = [0, 2, 3] if hold_descendant else [0, 1, 2, 3]
    alloc.free_many(released, keep_cached_for=prefix.has_page)
    assert_allocator_cache_consistent(alloc, prefix)

    taken = alloc.alloc_many(2) if batched else [alloc.alloc()]
    reclaimable = {0, 2} if hold_descendant else {0, 1, 2}
    assert len(taken) == (2 if batched else 1)
    assert len(set(taken)) == len(taken)
    assert set(taken).issubset(reclaimable)
    assert prefix.lookup(prompt) == []
    assert prefix.lookup([9, 10]) == [3]
    assert list(alloc._lru) == [3]
    if hold_descendant:
        assert alloc.ref_count(1) == 1
        assert 1 not in alloc.free_pages
        alloc.free(1, keep_cached=prefix.has_page(1))
    assert_allocator_cache_consistent(alloc, prefix)
    assert alloc.clear_cached() == 1
    alloc.free_many(taken)
    assert alloc.free_pages == frozenset(range(4))
    assert_allocator_cache_consistent(alloc, prefix)


def test_allocator_failed_bulk_allocation_does_not_revoke_prefixes():
    alloc = Allocator(2)
    prefix = RadixCache(2)
    alloc.on_evict = prefix.evict
    assert alloc.alloc_many(2) == [0, 1]
    prefix.record(0, [1, 2], 0)
    alloc.free(0, keep_cached=True)

    assert alloc.alloc_many(2) is None
    assert prefix.lookup([1, 2]) == [0]
    assert_allocator_cache_consistent(alloc, prefix)


def test_allocator_alloc_many_matches_free_set_exactly():
    """Bulk allocation must yield exactly the pages the free set held.

    The word-window harvest once re-issued already-harvested pages (stale
    mask read across windows) and once left cleared pages marked free
    (mixed absolute/shifted bit coordinates); this randomized
    reference-model check pins the mask == free-set invariant.
    """
    rng = random.Random(7)
    alloc = Allocator(300)
    free = set(range(300))
    held = []
    for _ in range(400):
        if free and rng.random() < 0.55:
            n = rng.randint(1, 25)
            got = alloc.alloc_many(n)
            if got is None:
                assert len(free) < n
                continue
            assert len(got) == n
            assert len(set(got)) == n
            for p in got:
                assert p in free
                free.remove(p)
            held.append(got)
        elif held:
            g = held.pop(rng.randrange(len(held)))
            alloc.free_many(g)
            free.update(g)
        assert alloc.free_pages == free


def test_allocator_alloc_many_fragmentation_roundtrip():
    alloc = Allocator(10000)
    first = alloc.alloc_many(100)
    alloc.free_many(first[0::2])
    assert sorted(alloc.alloc_many(50)) == sorted(first[0::2])


def test_page_pool_prefix_hit_populates_request_mapping():
    pool = make_paged_pool_ps64(page_size=2, max_seq_len=8, n_tokens=16)
    task_cache = CacheManager(pool)
    prompt = [11, 12, 13, 14]

    req_first = Request("first", prompt)
    assert task_cache.alloc([req_first])[0]
    task_cache.commit([req_first], [len(prompt)])
    task_cache.free([req_first])

    req_second = Request("second", prompt)
    assert task_cache.alloc([req_second])[0]
    second_state = task_cache._states["second"]
    expected = [
        page * pool.page_size + offset
        for page in second_state.pages
        for offset in range(pool.page_size)
    ]

    assert req_second.cached_tokens == len(prompt)
    assert (
        physical_slots(
            pool.page_table[second_state.req_idx],
            pool.page_size,
            0,
            len(prompt),
        ).tolist()
        == expected
    )


def test_task_cache_invalidation_drops_cross_version_prefix_hits():
    pool = make_paged_pool_ps64(page_size=2, max_seq_len=8, n_tokens=16)
    task_cache = CacheManager(pool)
    prompt = [11, 12, 13, 14]

    req_first = Request("first", prompt)
    assert task_cache.alloc([req_first])[0]
    task_cache.commit([req_first], [len(prompt)])
    task_cache.free([req_first])
    req_cached = Request("cached", prompt)
    assert task_cache.alloc([req_cached])[0]
    assert req_cached.cached_tokens == len(prompt)

    with pytest.raises(RuntimeError, match="while requests are active"):
        task_cache.clear_prefix_cache()

    task_cache.free([req_cached])
    assert task_cache.clear_prefix_cache() == 2
    req_after_update = Request("after_update", prompt)
    assert task_cache.alloc([req_after_update])[0]
    assert req_after_update.cached_tokens == 0


def test_publish_prefix_requires_explicit_materialized_end():
    pool = make_paged_pool(page_size=4)
    task_cache = CacheManager(pool)
    prompt = list(range(8))
    req_writer = Request("writer", prompt)
    assert task_cache.alloc([req_writer])[0]

    with pytest.raises(TypeError, match="ends"):
        task_cache.commit([req_writer])
    assert task_cache.prefix.lookup(prompt) == []


@pytest.mark.parametrize("allocated, ids_len, end", [(8, 6, 8), (4, 8, 8)])
def test_publish_prefix_is_bounded_by_token_ids_and_allocated_pages(
    allocated, ids_len, end
):
    pool = make_paged_pool(page_size=4)
    task_cache = CacheManager(pool)
    req_writer = Request("writer", list(range(allocated)))
    assert task_cache.alloc([req_writer])[0]
    req_writer.prompt_ids = list(range(ids_len))
    task_cache.commit([req_writer], [end])
    assert task_cache.prefix.lookup(list(range(8))) == [
        task_cache._states["writer"].pages[0]
    ]


def test_commit_rejects_negative_end():
    pool = make_paged_pool(page_size=4)
    task_cache = CacheManager(pool)
    prompt = list(range(8))
    req_writer = Request("writer", prompt)
    assert task_cache.alloc([req_writer])[0]
    with pytest.raises(ValueError, match="nonnegative"):
        task_cache.commit([req_writer], [-1])
    assert task_cache.prefix.lookup(prompt) == []


def test_chunked_prefix_only_reuses_fully_written_kv(kv_device):
    pool = make_paged_pool(page_size=4, max_seq_len=16, n_tokens=64, device=kv_device)
    task_cache = CacheManager(pool)
    ws = make_cache_workspace(pool)
    prompt = list(range(8))
    req_writer = Request("writer", prompt)
    assert task_cache.alloc([req_writer])[0]
    writer = task_cache._states["writer"]
    kv_storage = pool.storages_of(KVStorage)[0]
    kv_storage.k_buffer.fill_(float("nan"))
    kv_storage.v_buffer.fill_(float("nan"))
    expected_k = torch.arange(64, dtype=pool.dtype, device=kv_device).reshape(8, 2, 4)
    expected_v = expected_k + 1000

    for start, end in [(0, 2), (2, 4), (4, 6), (6, 8)]:
        kv = bind_cache(task_cache, ws, [req_writer], start_pos=start, seq_ends=[end])
        assert appended_slots(kv).numel() == end - start
        kv.layer(0)[0].flatten(0, 1)[appended_slots(kv)] = expected_k[start:end]
        kv.layer(0)[1].flatten(0, 1)[appended_slots(kv)] = expected_v[start:end]
        task_cache.commit([req_writer], [end])

        req_reader = Request("reader", prompt)
        assert task_cache.alloc([req_reader])[0]
        reader = task_cache._states["reader"]
        n_cached = end // pool.page_size * pool.page_size
        n_pages = n_cached // pool.page_size
        assert req_reader.cached_tokens == n_cached
        assert reader.pages[:n_pages] == writer.pages[:n_pages]
        assert set(reader.pages[n_pages:]).isdisjoint(writer.pages[n_pages:])
        cached_slots = physical_slots(
            pool.page_table[reader.req_idx], pool.page_size, 0, n_cached
        )
        torch.testing.assert_close(
            kv.layer(0)[0].flatten(0, 1)[cached_slots], expected_k[:n_cached]
        )
        torch.testing.assert_close(
            kv.layer(0)[1].flatten(0, 1)[cached_slots], expected_v[:n_cached]
        )
        unwritten = physical_slots(
            pool.page_table[writer.req_idx], pool.page_size, end, len(prompt)
        )
        assert torch.isnan(kv.layer(0)[0].flatten(0, 1)[unwritten]).all().item()
        assert torch.isnan(kv.layer(0)[1].flatten(0, 1)[unwritten]).all().item()
        task_cache.free([req_reader])
        assert_allocator_cache_consistent(task_cache.allocator, task_cache.prefix)

    task_cache.free([req_writer])
    assert task_cache.clear_prefix_cache() == 2
    assert_allocator_cache_consistent(task_cache.allocator, task_cache.prefix)


@pytest.mark.parametrize("release_first", [False, True])
def test_prefix_replacement_keeps_allocator_identity_consistent(release_first):
    pool = make_paged_pool(page_size=4, max_seq_len=16, n_tokens=32)
    task_cache = CacheManager(pool)
    prompt = list(range(8))
    # Both prefills reserve private pages before either publishes its KV.
    req_first = Request("first", prompt)
    assert task_cache.alloc([req_first])[0]
    req_second = Request("second", prompt)
    assert task_cache.alloc([req_second])[0]
    first_pages = list(task_cache._states["first"].pages)
    second_pages = list(task_cache._states["second"].pages)
    task_cache.commit([req_first], [8])
    if release_first:
        task_cache.free([req_first])

    # Replacing the first page leaves the already-materialized descendant
    # reusable, but drops the old first page's cached allocator identity.
    task_cache.commit([req_second], [4])
    prefix = task_cache.prefix
    alloc = task_cache.allocator
    assert prefix.lookup(prompt) == [second_pages[0], first_pages[1]]
    assert not prefix.has_page(first_pages[0])
    assert alloc.ref_count(first_pages[0]) == (0 if release_first else 1)
    assert_allocator_cache_consistent(alloc, prefix)

    task_cache.commit([req_second], [8])
    assert prefix.lookup(prompt) == second_pages
    assert all(not prefix.has_page(page) for page in first_pages)
    task_cache.free([req_first])
    assert set(first_pages).issubset(alloc.free_pages)
    task_cache.free([req_second])
    assert_allocator_cache_consistent(alloc, prefix)
    req_reader = Request("reader", prompt)
    assert task_cache.alloc([req_reader])[0]
    assert req_reader.cached_tokens == len(prompt)
    assert task_cache._states["reader"].pages == second_pages
    assert_allocator_cache_consistent(alloc, prefix)


def test_batched_commit_and_free_preserve_prefix_and_slot_ownership():
    pool = make_paged_pool(page_size=2, max_seq_len=12, n_tokens=16)
    cache = CacheManager(pool)
    a = Request("a", [1, 2, 3, 4])
    b = Request("b", [5, 6, 7, 8])
    assert cache.alloc([a, b]) == [True, True]
    cache.commit([a, b], [3, 4])
    cache.commit([a, b], [2, 4])
    assert len(cache.prefix.lookup(a.prompt_ids)) == 1
    assert len(cache.prefix.lookup(b.prompt_ids)) == 2
    cache.free([a, b])
    replacement = Request("a", a.prompt_ids)
    assert cache.alloc([replacement]) == [True]
    assert replacement.cached_tokens == 2
    cache.commit([a], [4])
    cache.free([a, b])
    assert cache.request_count == 1
    assert len(cache.prefix.lookup(a.prompt_ids)) == 1
    cache.free([replacement])
    assert cache.request_count == 0
