"""Multi-cache and stateful inference tests for GQA, MLA, GDN, and hybrid models."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import pytest
import torch

from astrai.config.model_config import (
    AttentionConfig,
    GDNConfig,
    GQAConfig,
    MLAConfig,
    ModelConfig,
)
from astrai.inference.cache import BlockPool
from astrai.inference.cache.workspace import InferenceWorkspace
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import Request
from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.types import EngineConfig, RequestSpec, SamplingParams
from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.model.kv_cache import (
    CacheAllocContext,
    CacheLayout,
    CacheSpec,
    CacheStorage,
    KVStorage,
    LatentLayerHandle,
    LatentSpec,
    LatentStorage,
    PagedKVSpec,
    RecurrentSpec,
    RecurrentStateStorage,
    cache_layout_from_config,
)
from tests.support.cache import assert_allocator_cache_consistent, make_pool_for_layout
from tests.support.capabilities import skip_no_cuda


class _DummyTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text, add_special_tokens: bool = True):
        if isinstance(text, list):
            return [[int(x) for x in item.split()] for item in text]
        return [int(x) for x in text.split()]

    def decode(self, ids, skip_special_tokens: bool = True):
        if ids and isinstance(ids[0], list):
            return [" ".join(str(i) for i in row) for row in ids]
        return " ".join(str(i) for i in ids)


def _hybrid_model_config(
    layers: Sequence[str],
    *,
    scale: int = 1,
    num_kv_heads: int = 2,
    gqa_head_dim: Optional[int] = 8,
    gqa_rotary_dim: Optional[int] = None,
    qk_norm: bool = False,
    output_gate: bool = False,
    mla_dims: Tuple[int, int, int, int] = (12, 8, 4, 6),
) -> ModelConfig:
    kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim = mla_dims
    return ModelConfig(
        vocab_size=64,
        hidden_size=32 * scale,
        num_hidden_layers=len(layers),
        intermediate_size=64 * scale,
        max_position_embeddings=64,
        attention=AttentionConfig(
            default_type=layers[0],
            layers=list(layers),
            num_heads=4,
            num_kv_heads=num_kv_heads,
            qk_norm=qk_norm,
            output_gate=output_gate,
            gqa=GQAConfig(head_dim=gqa_head_dim, rotary_dim=gqa_rotary_dim),
            mla=MLAConfig(
                kv_lora_rank=kv_lora_rank,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
            ),
            gdn=GDNConfig(
                num_key_heads=2,
                num_value_heads=4,
                key_head_dim=8 * scale,
                value_head_dim=8 * scale,
                conv_kernel_size=4,
            ),
        ),
    )


def _gqa_gdn_config(scale: int = 1) -> ModelConfig:
    return _hybrid_model_config(
        ("gdn", "gqa", "gdn", "gqa"),
        scale=scale,
        gqa_head_dim=16 * scale,  # intentionally != hidden_size // num_heads
        gqa_rotary_dim=8 * scale,
        qk_norm=True,
        output_gate=True,
    )


def _pure_gdn_config() -> ModelConfig:
    return _hybrid_model_config(("gdn", "gdn"), num_kv_heads=4)


def _mla_gdn_config() -> ModelConfig:
    return _hybrid_model_config(("gdn", "mla", "gdn", "mla"))


def _greedy_stateless(
    model: AutoRegressiveLM, prompt_ids: Sequence[int], steps: int
) -> list[int]:
    ids = list(prompt_ids)
    generated = []
    with torch.no_grad():
        for _ in range(steps):
            logits = model(torch.tensor([ids], dtype=torch.long))["logits"][0, -1]
            nxt = int(logits.argmax().item())
            generated.append(nxt)
            ids.append(nxt)
    return generated


def test_hybrid_cache_layout_uses_polymorphic_specs():
    cfg = _gqa_gdn_config()
    layout = cache_layout_from_config(cfg)
    assert layout.has_paged
    assert layout.head_dim == 16
    kv_spec = layout.specs_of(PagedKVSpec)[0]
    rec_spec = layout.specs_of(RecurrentSpec)[0]
    assert kv_spec.layer_ids == (1, 3)
    assert rec_spec.layer_ids == (0, 2)

    pool = make_pool_for_layout(layout, n_tokens=32)
    kv_storage = pool.storages_of(KVStorage)[0]
    assert kv_storage.k_buffer.shape[0] == 2
    assert kv_storage.k_buffer.shape[-1] == 16
    assert pool.storages_of(RecurrentStateStorage)
    assert len(pool.layer_handles) == 4


def test_cache_layout_compacts_kv_latent_and_recurrent_independently():
    pure_mla = cache_layout_from_config(_hybrid_model_config(("mla", "mla")))
    assert not pure_mla.specs_of(PagedKVSpec)
    assert not pure_mla.specs_of(RecurrentSpec)
    mla_spec = pure_mla.specs_of(LatentSpec)[0]
    assert mla_spec.layer_ids == (0, 1)
    assert mla_spec.latent_dim == 16

    pure_gdn = cache_layout_from_config(_hybrid_model_config(("gdn", "gdn")))
    assert not pure_gdn.has_paged
    assert pure_gdn.specs_of(RecurrentSpec)[0].layer_ids == (0, 1)

    hybrid = cache_layout_from_config(
        _hybrid_model_config(("gqa", "mla", "gdn", "mla"))
    )
    assert hybrid.specs_of(PagedKVSpec)[0].layer_ids == (0,)
    assert hybrid.specs_of(LatentSpec)[0].layer_ids == (1, 3)
    assert hybrid.specs_of(RecurrentSpec)[0].layer_ids == (2,)


def test_block_pool_allocates_only_latent_storage_for_pure_mla():
    cfg = _hybrid_model_config(("mla", "mla"))
    layout = cache_layout_from_config(cfg)
    pool = make_pool_for_layout(layout)
    assert not pool.storages_of(KVStorage)
    assert not pool.storages_of(RecurrentStateStorage)
    lat = pool.storages_of(LatentStorage)[0]
    assert lat.buffer.shape == (2, 16, 4, 1, 16)
    assert pool.prefix_cache_enabled


def test_block_pool_flat_dispatch_table_for_three_way_hybrid():
    cfg = _hybrid_model_config(("gqa", "mla", "gdn", "mla"))
    layout = cache_layout_from_config(cfg)
    pool = make_pool_for_layout(layout, max_batch_size=2, max_seq_len=32, n_tokens=64)
    assert len(pool.layer_handles) == 4
    assert isinstance(pool.layer_handles[0], tuple)  # GQA (k, v)
    assert isinstance(pool.layer_handles[1], LatentLayerHandle)
    assert isinstance(pool.layer_handles[2], tuple)  # GDN (conv, rec)
    assert isinstance(pool.layer_handles[3], LatentLayerHandle)


def test_custom_cache_spec_plugs_into_pool_and_manager_without_modification():
    class _DummyStorage(CacheStorage):
        is_paged = False

        def __init__(self, layer_ids, max_batch_size):
            super().__init__(layer_ids)
            self.data = torch.zeros(max_batch_size, 4)

        def layer(self, layer_id):
            return self.data

    class _DummySpec(CacheSpec):
        is_paged = False

        def __init__(self, layer_ids):
            self.layer_ids = layer_ids

        def create_storage(self, ctx: CacheAllocContext):
            return _DummyStorage(self.layer_ids, ctx.max_batch_size)

    layout = CacheLayout(layer_types=("dummy",), specs=(_DummySpec((0,)),))
    assert not layout.has_paged
    pool = BlockPool(
        layout,
        max_batch_size=2,
        max_seq_len=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert isinstance(pool.storages[0], _DummyStorage)
    mgr = CacheManager(pool)
    ws = InferenceWorkspace(
        max_batch_size=2,
        max_q_heads=1,
        head_dim=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    req = Request("custom", [1, 2, 3])
    assert mgr.alloc([req]) == [True]
    bound = ws.bind(pool, [req.execution("prefill", 0, 3)])
    assert bound.layer(0) is pool.storages[0].data
    mgr.free([req])


def test_pure_gdn_decouples_from_paged_kv_quota():
    cfg = _pure_gdn_config()
    layout = cache_layout_from_config(cfg)
    assert not layout.has_paged
    pool = make_pool_for_layout(
        layout, max_batch_size=3, max_seq_len=64, page_size=4, n_tokens=8
    )
    assert not pool.has_paged
    assert not hasattr(pool, "allocator")
    assert not hasattr(pool, "prefix")
    assert not pool.storages_of(KVStorage)
    assert pool.page_table.shape == (3, 0)
    assert len(pool.layer_handles) == 2

    mgr = CacheManager(pool)
    assert mgr.allocator is None
    assert mgr.prefix is None
    assert mgr.can_ever_fit(48)
    assert not mgr.can_ever_fit(65)
    reqs = [Request(f"r{i}", list(range(3, 51))) for i in range(3)]
    assert mgr.alloc(reqs) == [True, True, True]
    ws = InferenceWorkspace(
        max_batch_size=3,
        max_q_heads=cfg.backbone.attention.num_heads,
        head_dim=layout.head_dim,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    bound = ws.bind(pool, [r.execution("prefill", 0, 8) for r in reqs])
    assert bound.page_table.shape == (3, 0)
    assert bound.layer(0)[0].shape[0] == 3
    mgr.free(reqs)


@pytest.mark.parametrize("cfg_fn", [_gqa_gdn_config, _pure_gdn_config])
def test_stateful_chunked_prefill_and_decode_matches_dense_forward(cfg_fn):
    torch.manual_seed(7)
    cfg = cfg_fn()
    model = AutoRegressiveLM(cfg).eval()
    layout = cache_layout_from_config(cfg)

    pool = make_pool_for_layout(layout, max_batch_size=2)
    mgr = CacheManager(pool)
    ws = InferenceWorkspace(
        max_batch_size=2,
        max_q_heads=cfg.backbone.attention.num_heads,
        head_dim=layout.head_dim,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    tokens_a = [5, 11, 19, 23, 7, 3, 14, 29, 41]
    tokens_b = [9, 2, 17, 31, 44, 12]
    req_a = Request("a", tokens_a)
    req_b = Request("b", tokens_b)

    with torch.no_grad():
        ref_a = model(torch.tensor([tokens_a]))["logits"][0]
        ref_b = model(torch.tensor([tokens_b]))["logits"][0]

        assert mgr.alloc([req_a, req_b], [4, 6]) == [True, True]
        entries = [req_a.execution("prefill", 0, 4), req_b.execution("prefill", 0, 6)]
        packed_ids = torch.tensor(tokens_a[:4] + tokens_b, dtype=torch.long)
        packed_pos = torch.tensor(list(range(4)) + list(range(6)), dtype=torch.long)
        logits_1 = model(
            packed_ids, position_ids=packed_pos, kv_cache=ws.bind(pool, entries)
        )["logits"]
        torch.testing.assert_close(logits_1[:4], ref_a[:4], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(logits_1[4:], ref_b, rtol=1e-4, atol=1e-4)

        assert mgr.alloc([req_a], [7]) == [True]
        entries_2 = [req_a.execution("prefill", 4, 3)]
        logits_2 = model(
            torch.tensor(tokens_a[4:7], dtype=torch.long),
            position_ids=torch.tensor([4, 5, 6], dtype=torch.long),
            kv_cache=ws.bind(pool, entries_2),
        )["logits"]
        torch.testing.assert_close(logits_2, ref_a[4:7], rtol=1e-4, atol=1e-4)

        assert mgr.alloc([req_a, req_b], [8, 7]) == [True, True]
        dec_entries = [req_a.execution("decode", 7, 1), req_b.execution("decode", 6, 1)]
        dec_logits = model(
            torch.tensor([tokens_a[7], 15], dtype=torch.long),
            position_ids=torch.tensor([7, 6], dtype=torch.long),
            kv_cache=ws.bind(pool, dec_entries),
        )["logits"]
        torch.testing.assert_close(dec_logits[0], ref_a[7], rtol=1e-4, atol=1e-4)

        # Free req_a and force exact slot reuse; verify zero state leakage.
        freed_slot = req_a.cache_slot
        mgr.free([req_a])
        req_c = Request("c", tokens_a[:5])
        assert mgr.alloc([req_c], [5]) == [True]
        assert req_c.cache_slot == freed_slot
        logits_c = model(
            torch.tensor(tokens_a[:5], dtype=torch.long),
            position_ids=torch.arange(5, dtype=torch.long),
            kv_cache=ws.bind(pool, [req_c.execution("prefill", 0, 5)]),
        )["logits"]
        torch.testing.assert_close(logits_c, ref_a[:5], rtol=1e-4, atol=1e-4)
        mgr.free([req_b, req_c])


@pytest.mark.parametrize(
    ("seed", "scale", "device", "dtype", "enable_cuda_graph"),
    [
        pytest.param(11, 1, "cpu", torch.float32, False, id="cpu"),
        pytest.param(
            13,
            2,
            "cuda",
            torch.bfloat16,
            False,
            marks=[pytest.mark.cuda, skip_no_cuda],
            id="cuda-eager",
        ),
        pytest.param(
            13,
            2,
            "cuda",
            torch.bfloat16,
            True,
            marks=[pytest.mark.cuda, skip_no_cuda],
            id="cuda-graph",
        ),
    ],
)
def test_inference_engine_greedy_generate_matches_stateless_hybrid(
    seed, scale, device, dtype, enable_cuda_graph
):
    torch.manual_seed(seed)
    model = (
        AutoRegressiveLM(_gqa_gdn_config(scale)).to(device=device, dtype=dtype).eval()
    )
    tokenizer = _DummyTokenizer()
    core = EngineLoop(
        model=model,
        config=EngineConfig(
            max_batch_size=2,
            max_seq_len=32,
            device=device,
            dtype=dtype,
            enable_cuda_graph=enable_cuda_graph,
        ),
    )
    engine = InferenceEngine(model, tokenizer, core=core)

    prompts = [[5, 12, 19, 7, 25], [9, 3, 18, 22]]
    max_new = 6
    expected = []
    with torch.no_grad():
        for prompt in prompts:
            ids = torch.tensor([prompt], dtype=torch.long, device=device)
            tokens = []
            for _ in range(max_new):
                nxt = int(model(ids)["logits"][0, -1].argmax())
                tokens.append(nxt)
                if nxt == tokenizer.eos_token_id:
                    break
                ids = torch.cat(
                    [ids, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1
                )
            expected.append("".join(str(t) for t in tokens))

    outputs = engine.generate(
        [" ".join(str(x) for x in p) for p in prompts],
        sampling=SamplingParams(temperature=0.0),
        max_tokens=max_new,
    )
    engine.shutdown()
    assert outputs == expected


@pytest.mark.parametrize("kv_tokens", [None, 64])
def test_pure_mla_engine_matches_stateless_and_prefix_cache(kv_tokens):
    torch.manual_seed(7)
    cfg = _hybrid_model_config(("mla", "mla"))
    model = AutoRegressiveLM(cfg).eval()

    prompt_a = [3, 11, 22, 5, 17, 9, 14]
    prompt_b = [3, 11, 22, 5, 29, 41]  # shares 4-token prefix (1 full page)
    steps = 6

    expected_a = _greedy_stateless(model, prompt_a, steps)
    expected_b = _greedy_stateless(model, prompt_b, steps)

    core = EngineLoop(
        model=model,
        config=EngineConfig(
            max_batch_size=4,
            max_seq_len=32,
            device=torch.device("cpu"),
            dtype=torch.float32,
            page_size=4,
            kv_tokens=kv_tokens,
            enable_cuda_graph=False,
        ),
    )
    try:
        res_a = core.run(
            [
                RequestSpec(
                    prompt_a,
                    max_tokens=steps,
                    sampling=SamplingParams(temperature=0.0),
                    request_id="mla-a",
                )
            ]
        )[0]
        # Second request exercises radix prefix cache hit when kv_tokens is finite.
        res_b = core.run(
            [
                RequestSpec(
                    prompt_b,
                    max_tokens=steps,
                    sampling=SamplingParams(temperature=0.0),
                    request_id="mla-b",
                )
            ]
        )[0]
    finally:
        core.stop()

    assert res_a.token_ids == expected_a
    assert res_b.token_ids == expected_b


def test_three_way_hybrid_gqa_mla_gdn_matches_stateless_batched():
    torch.manual_seed(19)
    cfg = _hybrid_model_config(("gqa", "mla", "gdn", "mla"))
    model = AutoRegressiveLM(cfg).eval()

    prompts = [[2, 8, 15, 23, 31], [4, 12, 20, 28, 36, 44, 52]]
    steps = 5
    expected = [_greedy_stateless(model, p, steps) for p in prompts]

    core = EngineLoop(
        model=model,
        config=EngineConfig(
            max_batch_size=4,
            max_seq_len=32,
            device=torch.device("cpu"),
            dtype=torch.float32,
            page_size=4,
            kv_tokens=64,
            enable_cuda_graph=False,
        ),
    )
    try:
        pool = core.scheduler._cache
        assert pool.storages_of(LatentStorage)
        assert pool.storages_of(RecurrentStateStorage)
        results = core.run(
            [
                RequestSpec(
                    p,
                    max_tokens=steps,
                    sampling=SamplingParams(temperature=0.0),
                    request_id=f"hyb-{i}",
                )
                for i, p in enumerate(prompts)
            ]
        )
    finally:
        core.stop()

    assert [r.token_ids for r in results] == expected


@pytest.mark.parametrize("cfg_fn", [_gqa_gdn_config, _mla_gdn_config])
def test_hybrid_gdn_prefix_cache_hits_and_matches_stateless(cfg_fn):
    torch.manual_seed(11)
    cfg = cfg_fn()
    model = AutoRegressiveLM(cfg).eval()
    layout = cache_layout_from_config(cfg)
    disabled = BlockPool(
        layout,
        max_batch_size=2,
        max_seq_len=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=4,
        n_tokens=32,
        enable_prefix_cache=False,
    )
    disabled_mgr = CacheManager(disabled)
    assert disabled_mgr.prefix is None
    assert disabled_mgr.snapshots is None

    loop = EngineLoop(
        model,
        config=EngineConfig(
            max_batch_size=2,
            max_seq_len=64,
            device="cpu",
            dtype=torch.float32,
            page_size=4,
            kv_tokens=64,
            enable_cuda_graph=False,
            enable_overlap=False,
        ),
    )
    mgr = loop.scheduler.kv_manager
    assert mgr.prefix is not None and mgr.snapshots is not None

    shared = [5, 11, 19, 23, 7, 3, 14, 29]  # 8 tokens = 2 exact pages
    p1 = shared + [41, 12]
    p2 = shared + [55, 6, 17]
    p3 = list(shared)
    greedy = SamplingParams(temperature=0.0)

    r1 = loop.run([RequestSpec(p1, max_tokens=5, sampling=greedy, request_id="r1")])[0]
    assert r1.token_ids == _greedy_stateless(model, p1, 5)
    assert mgr.snapshots.count >= 1

    seen_hits = {}
    orig_alloc = mgr.alloc

    def _spy_alloc(reqs, ends=None):
        res = orig_alloc(reqs, ends)
        for r in reqs:
            if r.request_id not in seen_hits:
                seen_hits[r.request_id] = r.cached_tokens
        return res

    mgr.alloc = _spy_alloc
    r2, r3 = loop.run(
        [
            RequestSpec(p2, max_tokens=5, sampling=greedy, request_id="r2"),
            RequestSpec(p3, max_tokens=5, sampling=greedy, request_id="r3"),
        ]
    )
    assert seen_hits["r2"] == 8
    assert seen_hits["r3"] <= 4
    assert r2.token_ids == _greedy_stateless(model, p2, 5)
    assert r3.token_ids == _greedy_stateless(model, p3, 5)
    assert_allocator_cache_consistent(mgr.allocator, mgr.prefix)
    mgr.clear_prefix_cache()
    assert mgr.snapshots.count == 0
    assert_allocator_cache_consistent(mgr.allocator, mgr.prefix)


def test_hybrid_gdn_snapshot_pool_evicts_cleanly_under_page_pressure():
    torch.manual_seed(13)
    model = AutoRegressiveLM(_gqa_gdn_config()).eval()
    loop = EngineLoop(
        model,
        config=EngineConfig(
            max_batch_size=1,
            max_seq_len=32,
            device="cpu",
            dtype=torch.float32,
            page_size=4,
            kv_tokens=12,
            enable_cuda_graph=False,
            enable_overlap=False,
        ),
    )
    mgr = loop.scheduler.kv_manager
    prompts = [
        [2, 3, 4, 5, 6, 7, 8, 9, 10],
        [20, 21, 22, 23, 24, 25, 26, 27, 28],
        [30, 31, 32, 33, 34, 35, 36, 37, 38],
    ]
    greedy = SamplingParams(temperature=0.0)
    for idx, prompt in enumerate(prompts):
        res = loop.run(
            [RequestSpec(prompt, max_tokens=2, sampling=greedy, request_id=f"ev{idx}")]
        )[0]
        assert res.token_ids == _greedy_stateless(model, prompt, 2)
        assert_allocator_cache_consistent(mgr.allocator, mgr.prefix)
        assert mgr.snapshots.count <= mgr.allocator._n_pages


@pytest.mark.cuda
@skip_no_cuda
@pytest.mark.parametrize(
    "layers",
    [
        ("mla", "mla"),
        ("gqa", "mla"),
        ("mla", "gdn"),
        ("gqa", "mla", "gdn", "mla"),
    ],
)
def test_mla_and_hybrid_cuda_graph_decode_matches_eager(layers):
    torch.manual_seed(23)
    cfg = _hybrid_model_config(
        layers,
        scale=2,
        gqa_head_dim=64,
        mla_dims=(64, 32, 32, 32),
    )
    model = AutoRegressiveLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    prompts = [[2, 8, 15, 23, 31, 40], [4, 12, 20, 28, 36, 44, 52]]
    steps = 6
    greedy = SamplingParams(temperature=0.0)

    def _run(enable_graph: bool):
        core = EngineLoop(
            model=model,
            config=EngineConfig(
                max_batch_size=4,
                max_seq_len=64,
                device=torch.device("cuda"),
                dtype=torch.bfloat16,
                page_size=4,
                kv_tokens=128,
                enable_cuda_graph=enable_graph,
                enable_overlap=False,
            ),
        )
        try:
            assert core.model_runner.cuda_graph_enabled is enable_graph
            results = core.run(
                [
                    RequestSpec(
                        p, max_tokens=steps, sampling=greedy, request_id=f"g{i}"
                    )
                    for i, p in enumerate(prompts)
                ]
            )
            return [r.token_ids for r in results]
        finally:
            core.stop()

    assert _run(True) == _run(False)
