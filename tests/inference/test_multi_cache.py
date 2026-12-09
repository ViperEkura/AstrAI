"""Multi-cache inference tests: GQA (KV) + MLA (Latent) + GDN (Recurrent)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from astrai.config.model_config import (
    AttentionConfig,
    AutoRegressiveLMConfig,
    GDNConfig,
    GQAConfig,
    MLAConfig,
)
from astrai.inference.cache.pool import BlockPool
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import Request
from astrai.inference.types import SamplingParams
from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.model.kv_cache import cache_layout_from_config


def _mla_config(layers=("mla", "mla")) -> AutoRegressiveLMConfig:
    return AutoRegressiveLMConfig(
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
                kv_lora_rank=12,
                qk_nope_head_dim=8,
                qk_rope_head_dim=4,
                v_head_dim=6,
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
    assert pure_mla.n_kv_layers == 0
    assert pure_mla.has_latent and pure_mla.latent_spec.n_layers == 2
    assert pure_mla.latent_spec.latent_dim == 16
    assert pure_mla.latent_layer_indices is None
    assert not pure_mla.has_recurrent

    pure_gdn = cache_layout_from_config(_mla_config(("gdn", "gdn")))
    assert pure_gdn.n_kv_layers == 0
    assert not pure_gdn.has_latent
    assert pure_gdn.has_recurrent and pure_gdn.recurrent_spec.n_layers == 2

    hybrid = cache_layout_from_config(_mla_config(("gqa", "mla", "gdn", "mla")))
    assert hybrid.n_kv_layers == 1
    assert hybrid.kv_layer_indices == (0, None, None, None)
    assert hybrid.latent_spec.n_layers == 2
    assert hybrid.latent_layer_indices == (None, 0, None, 1)
    assert hybrid.recurrent_spec.n_layers == 1
    assert hybrid.recurrent_layer_indices == (None, None, 0, None)


def test_block_pool_allocates_zero_kv_bytes_for_pure_mla_and_enables_prefix_cache():
    cfg = _mla_config(("mla", "mla"))
    layout = cache_layout_from_config(cfg)
    pool = BlockPool(
        n_layers=layout.n_kv_layers,
        n_kv_heads=layout.n_kv_heads,
        head_dim=layout.head_dim,
        max_batch_size=4,
        max_seq_len=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=4,
        n_tokens=64,
        kv_layer_indices=layout.kv_layer_indices,
        latent_spec=layout.latent_spec,
        latent_layer_indices=layout.latent_layer_indices,
        recurrent_spec=layout.recurrent_spec,
        recurrent_layer_indices=layout.recurrent_layer_indices,
    )
    assert pool._storage.k_buffer.numel() == 0
    assert pool.latent is not None
    assert pool.latent.buffer.shape == (2, 16, 4, 1, 16)
    assert pool.recurrent is None
    assert pool.prefix is not None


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
        tokenizer=SimpleNamespace(eos_token_id=0),
        max_batch_size=4,
        max_seq_len=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=4,
        kv_tokens=kv_tokens,
        enable_cuda_graph=False,
    )
    try:
        req_a = Request(
            request_id="mla-a",
            prompt_ids=prompt_a,
            max_tokens=steps,
            sampling=SamplingParams(temperature=0.0),
        )
        core.execute_requests([req_a])
        # Second request exercises radix prefix cache hit when kv_tokens is finite.
        req_b = Request(
            request_id="mla-b",
            prompt_ids=prompt_b,
            max_tokens=steps,
            sampling=SamplingParams(temperature=0.0),
        )
        core.execute_requests([req_b])
    finally:
        core.stop()

    assert req_a.output_ids == expected_a
    assert req_b.output_ids == expected_b


def test_three_way_hybrid_gqa_mla_gdn_matches_stateless_batched():
    torch.manual_seed(19)
    cfg = _mla_config(("gqa", "mla", "gdn", "mla"))
    model = AutoRegressiveLM(cfg).eval()

    prompts = [
        [2, 8, 15, 23, 31],
        [4, 12, 20, 28, 36, 44, 52],
    ]
    steps = 5
    expected = [_greedy_stateless(model, p, steps) for p in prompts]

    core = EngineLoop(
        model=model,
        tokenizer=SimpleNamespace(eos_token_id=0),
        max_batch_size=4,
        max_seq_len=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=4,
        kv_tokens=64,
        enable_cuda_graph=False,
    )
    try:
        pool = core.scheduler._cache
        assert pool.latent is not None
        assert pool.recurrent is not None
        assert pool.prefix is None  # disabled by recurrent layer
        reqs = [
            Request(
                request_id=f"hyb-{i}",
                prompt_ids=p,
                max_tokens=steps,
                sampling=SamplingParams(temperature=0.0),
            )
            for i, p in enumerate(prompts)
        ]
        core.execute_requests(reqs)
    finally:
        core.stop()

    assert [r.output_ids for r in reqs] == expected
