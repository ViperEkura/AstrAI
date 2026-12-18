import pytest
import torch

from astrai.inference.cache import BlockPool
from astrai.inference.cache.workspace import InferenceWorkspace
from astrai.inference.core.cache_manager import CacheManager


def make_cache_workspace(pool: BlockPool) -> InferenceWorkspace:
    """Workspace sized to the pool."""
    return InferenceWorkspace(
        pool.max_batch_size,
        max_q_heads=2,
        head_dim=4,
        device=pool.device,
        dtype=pool.dtype,
    )


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def kv_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def assert_prefix_reachable(prefix):
    reachable = {}
    pending = list(prefix._root.children.values())
    while pending:
        node = pending.pop()
        assert node.page_idx is not None
        assert node.parent.children[node.tokens] is node
        assert node.page_idx not in reachable
        reachable[node.page_idx] = node
        pending.extend(node.children.values())
    assert prefix._page_to_node == reachable


def assert_allocator_cache_consistent(alloc, prefix):
    assert_prefix_reachable(prefix)
    free_pages = alloc.free_pages
    assert len(free_pages) == len(alloc._free)
    for page in range(alloc._n_pages):
        cached = prefix.has_page(page)
        free = page in free_pages
        assert free == (alloc._refs[page] == 0 and not cached)
        assert (page in alloc._lru) == (alloc._refs[page] == 0 and cached)


def make_contiguous_pool(**kwargs):
    defaults = dict(
        n_layers=2,
        n_kv_heads=4,
        head_dim=8,
        max_batch_size=4,
        max_seq_len=64,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    defaults.update(kwargs)
    return BlockPool(**defaults)


def make_paged_pool(**kwargs):
    defaults = dict(
        n_layers=1,
        n_kv_heads=2,
        head_dim=4,
        max_batch_size=4,
        max_seq_len=64,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=1,
        n_tokens=128,
    )
    defaults.update(kwargs)
    return BlockPool(**defaults)


def make_paged_pool_ps64(**kwargs):
    return make_paged_pool(
        **{"max_seq_len": 256, "page_size": 64, "n_tokens": 512, **kwargs}
    )


def physical_slots(row, page_size, start, end):
    positions = torch.arange(start, end, device=row.device, dtype=torch.int32)
    return row[positions // page_size] * page_size + positions % page_size


def appended_slots(cache):
    size = cache.k_buffer.size(2)
    lengths = (
        cache.cu_seqlens_q.diff().tolist()
        if getattr(cache, "cu_seqlens_q", None) is not None
        else [getattr(cache, "q_len", 1)] * cache.page_table.size(0)
    )
    return torch.cat(
        [
            physical_slots(row, size, past, past + length)
            for row, past, length in zip(
                cache.page_table, cache.cache_seqlens.tolist(), lengths
            )
        ]
    )


def bind_cache(
    manager, workspace, requests, *, start_pos=None, seq_ends=None, positions=None
):
    """Build the execution snapshot a scheduler would pass to the workspace."""
    lengths = [manager._states[r.request_id].length for r in requests]
    if start_pos is None:
        if positions is None:
            positions = [length - 1 for length in lengths]
        entries = [r.execution("decode", pos, 1) for r, pos in zip(requests, positions)]
    else:
        entries = [
            r.execution("prefill", start_pos, end - start_pos)
            for r, end in zip(requests, lengths if seq_ends is None else seq_ends)
        ]
    return workspace.bind(manager.pool, entries)


def make_pool_for_layout(
    layout,
    *,
    max_batch_size: int = 4,
    max_seq_len: int = 32,
    device=None,
    dtype=torch.float32,
    page_size: int = 4,
    n_tokens: int = 64,
):
    """Build a BlockPool from a CacheLayout returned by cache_layout_from_config."""
    return BlockPool(
        n_layers=layout.n_kv_layers,
        n_kv_heads=layout.n_kv_heads,
        head_dim=layout.head_dim,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        device=torch.device("cpu") if device is None else device,
        dtype=dtype,
        page_size=page_size,
        n_tokens=n_tokens,
        kv_layer_indices=layout.kv_layer_indices,
        latent_spec=layout.latent_spec,
        latent_layer_indices=layout.latent_layer_indices,
        recurrent_spec=layout.recurrent_spec,
        recurrent_layer_indices=layout.recurrent_layer_indices,
    )


def make_cache_and_workspace(
    config,
    max_batch_size: int = 1,
    *,
    device=None,
    dtype=torch.float32,
):
    """Build contiguous (pool, CacheManager, InferenceWorkspace) for a ModelConfig."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    bb = config.backbone
    head_dim = bb.hidden_size // bb.attention.num_heads
    pool = BlockPool(
        n_layers=bb.num_hidden_layers,
        n_kv_heads=bb.attention.num_kv_heads,
        head_dim=head_dim,
        max_batch_size=max_batch_size,
        max_seq_len=bb.max_position_embeddings,
        device=dev,
        dtype=dtype,
    )
    workspace = InferenceWorkspace(
        max_batch_size, bb.attention.num_heads, head_dim, dev, dtype
    )
    return pool, CacheManager(pool), workspace
