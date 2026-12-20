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
from astrai.inference.core.loop import EngineLoop
from astrai.inference.types import EngineConfig, RequestSpec, SamplingParams
from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.model.kv_cache import (
    KVStorage,
    LatentSpec,
    LatentStorage,
    PagedKVSpec,
    RecurrentSpec,
    RecurrentStateStorage,
    cache_layout_from_config,
)
from tests.support.cache import make_pool_for_layout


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
