"""Multi-cache inference tests: GQA (KV) + MLA (Latent) + GDN (Recurrent)."""

from __future__ import annotations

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
from astrai.inference.types import EngineConfig, RequestSpec, SamplingParams
from astrai.model.architectures.autoregressive_lm import AutoRegressiveLM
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
from tests.support.cache import make_pool_for_layout
from tests.support.capabilities import skip_no_cuda


def _mla_config(layers=("mla", "mla")) -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=len(layers),
        intermediate_size=64,
        max_position_embeddings=64,
        attention=AttentionConfig(
            default_type=layers[0],
            layers=list(layers),
            num_heads=4,
            num_kv_heads=2,
            gqa=GQAConfig(head_dim=8),
            mla=MLAConfig(
                kv_lora_rank=12, qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=6
            ),
            gdn=GDNConfig(
                num_key_heads=2,
                num_value_heads=4,
                key_head_dim=8,
                value_head_dim=8,
                conv_kernel_size=4,
            ),
        ),
    )


def _greedy_stateless(
    model: AutoRegressiveLM, prompt_ids: list[int], steps: int
) -> list[int]:
    ids = list(prompt_ids)
    generated = []
    with torch.no_grad():
        for _ in range(steps):
            inp = torch.tensor([ids], dtype=torch.long)
            logits = model(inp)["logits"][0, -1]
            nxt = int(logits.argmax().item())
            generated.append(nxt)
            ids.append(nxt)
    return generated


def test_cache_layout_compacts_kv_latent_and_recurrent_independently():
    pure_mla = cache_layout_from_config(_mla_config(("mla", "mla")))
    assert not pure_mla.specs_of(PagedKVSpec)
    assert not pure_mla.specs_of(RecurrentSpec)
    mla_spec = pure_mla.specs_of(LatentSpec)[0]
    assert mla_spec.layer_ids == (0, 1)
    assert mla_spec.latent_dim == 16

    pure_gdn = cache_layout_from_config(_mla_config(("gdn", "gdn")))
    assert not pure_gdn.has_paged
    assert pure_gdn.specs_of(RecurrentSpec)[0].layer_ids == (0, 1)

    hybrid = cache_layout_from_config(_mla_config(("gqa", "mla", "gdn", "mla")))
    assert hybrid.specs_of(PagedKVSpec)[0].layer_ids == (0,)
    assert hybrid.specs_of(LatentSpec)[0].layer_ids == (1, 3)
    assert hybrid.specs_of(RecurrentSpec)[0].layer_ids == (2,)


def test_block_pool_allocates_only_latent_storage_for_pure_mla():
    cfg = _mla_config(("mla", "mla"))
    layout = cache_layout_from_config(cfg)
    pool = make_pool_for_layout(layout)
    assert not pool.storages_of(KVStorage)
    assert not pool.storages_of(RecurrentStateStorage)
    lat = pool.storages_of(LatentStorage)[0]
    assert lat.buffer.shape == (2, 16, 4, 1, 16)
    assert pool.prefix_cache_enabled


@pytest.mark.parametrize("kv_tokens", [None, 64])
def test_pure_mla_engine_matches_stateless_and_prefix_cache(kv_tokens):
    torch.manual_seed(7)
    cfg = _mla_config(("mla", "mla"))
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
    cfg = _mla_config(("gqa", "mla", "gdn", "mla"))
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


def test_block_pool_flat_dispatch_table_for_three_way_hybrid():
    cfg = _mla_config(("gqa", "mla", "gdn", "mla"))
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


def _cuda_mla_hybrid_config(layers) -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=len(layers),
        intermediate_size=128,
        max_position_embeddings=64,
        attention=AttentionConfig(
            default_type=layers[0],
            layers=list(layers),
            num_heads=4,
            num_kv_heads=2,
            qk_norm=False,
            gqa=GQAConfig(head_dim=64),
            mla=MLAConfig(
                kv_lora_rank=64,
                qk_nope_head_dim=32,
                qk_rope_head_dim=32,
                v_head_dim=32,
            ),
            gdn=GDNConfig(
                num_key_heads=2,
                num_value_heads=4,
                key_head_dim=16,
                value_head_dim=16,
                conv_kernel_size=4,
            ),
        ),
    )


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
    cfg = _cuda_mla_hybrid_config(layers)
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
