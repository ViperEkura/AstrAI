"""End-to-end stateful inference tests for hybrid GQA+GDN and pure GDN models."""

import pytest
import torch

from astrai.config import ModelConfig
from astrai.inference.cache import (
    BlockPool,
    KVStorage,
    PagedKVSpec,
    RecurrentSpec,
    RecurrentStateStorage,
    cache_layout_from_config,
)
from astrai.inference.cache.workspace import InferenceWorkspace
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import Request
from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.types import EngineConfig, RequestSpec, SamplingParams
from astrai.model.architectures.autoregressive_lm import AutoRegressiveLM
from astrai.model.forward_context import use_forward_cache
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


def _gdn_base(scale: int = 1) -> dict:
    return dict(
        vocab_size=64,
        hidden_size=32 * scale,
        intermediate_size=64 * scale,
        num_attention_heads=4,
        gdn_num_key_heads=2,
        gdn_num_value_heads=4,
        gdn_key_head_dim=8 * scale,
        gdn_value_head_dim=8 * scale,
        gdn_conv_kernel_size=4,
        max_position_embeddings=64,
    )


def _hybrid_config(scale: int = 1):
    return ModelConfig(
        **_gdn_base(scale),
        num_hidden_layers=4,
        num_key_value_heads=2,
        head_dim=16 * scale,  # intentionally != hidden_size // num_attention_heads
        rotary_dim=8 * scale,
        use_qk_norm=True,
        use_gated_attention=True,
        layer_types=["gdn", "gqa", "gdn", "gqa"],
    )


def _pure_gdn_config():
    return ModelConfig(
        **_gdn_base(), num_hidden_layers=2, num_key_value_heads=4, attn_type="gdn"
    )


def test_hybrid_cache_layout_uses_polymorphic_specs():
    cfg = _hybrid_config()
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


@pytest.mark.parametrize("cfg_fn", [_hybrid_config, _pure_gdn_config])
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
        with use_forward_cache(ws.bind(pool, entries)):
            logits_1 = model(packed_ids, position_ids=packed_pos)["logits"]
        torch.testing.assert_close(logits_1[:4], ref_a[:4], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(logits_1[4:], ref_b, rtol=1e-4, atol=1e-4)

        assert mgr.alloc([req_a], [7]) == [True]
        entries_2 = [req_a.execution("prefill", 4, 3)]
        with use_forward_cache(ws.bind(pool, entries_2)):
            logits_2 = model(
                torch.tensor(tokens_a[4:7], dtype=torch.long),
                position_ids=torch.tensor([4, 5, 6], dtype=torch.long),
            )["logits"]
        torch.testing.assert_close(logits_2, ref_a[4:7], rtol=1e-4, atol=1e-4)

        assert mgr.alloc([req_a, req_b], [8, 7]) == [True, True]
        dec_entries = [req_a.execution("decode", 7, 1), req_b.execution("decode", 6, 1)]
        with use_forward_cache(ws.bind(pool, dec_entries)):
            dec_logits = model(
                torch.tensor([tokens_a[7], 15], dtype=torch.long),
                position_ids=torch.tensor([7, 6], dtype=torch.long),
            )["logits"]
        torch.testing.assert_close(dec_logits[0], ref_a[7], rtol=1e-4, atol=1e-4)

        # Free req_a and force exact slot reuse; verify zero state leakage.
        freed_slot = req_a.cache_slot
        mgr.free([req_a])
        req_c = Request("c", tokens_a[:5])
        assert mgr.alloc([req_c], [5]) == [True]
        assert req_c.cache_slot == freed_slot
        with use_forward_cache(ws.bind(pool, [req_c.execution("prefill", 0, 5)])):
            logits_c = model(
                torch.tensor(tokens_a[:5], dtype=torch.long),
                position_ids=torch.arange(5, dtype=torch.long),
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
        AutoRegressiveLM(_hybrid_config(scale)).to(device=device, dtype=dtype).eval()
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


def _mla_gdn_hybrid_config():
    return ModelConfig(
        **_gdn_base(),
        num_hidden_layers=4,
        num_key_value_heads=2,
        kv_lora_rank=12,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        mla_v_head_dim=6,
        layer_types=["gdn", "mla", "gdn", "mla"],
    )


def _greedy_stateless(model, prompt_ids, steps):
    ids = list(prompt_ids)
    out = []
    with torch.no_grad():
        for _ in range(steps):
            logits = model(torch.tensor([ids], dtype=torch.long))["logits"][0, -1]
            nxt = int(logits.argmax().item())
            out.append(nxt)
            ids.append(nxt)
    return out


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


@pytest.mark.parametrize("cfg_fn", [_hybrid_config, _mla_gdn_hybrid_config])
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
    model = AutoRegressiveLM(_hybrid_config()).eval()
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
