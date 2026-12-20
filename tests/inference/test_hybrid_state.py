"""End-to-end stateful inference tests for hybrid GQA+GDN and pure GDN models."""

import pytest
import torch

from astrai.config import ModelConfig
from astrai.inference.cache.workspace import InferenceWorkspace
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import Request
from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.types import EngineConfig, SamplingParams
from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.model.kv_cache import (
    KVStorage,
    PagedKVSpec,
    RecurrentSpec,
    RecurrentStateStorage,
    cache_layout_from_config,
)
from tests.support.cache import make_pool_for_layout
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
