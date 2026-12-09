"""End-to-end stateful inference tests for hybrid GQA+GDN and pure GDN models."""

import pytest
import torch

from astrai.config import AutoRegressiveLMConfig
from astrai.inference.cache import BlockPool
from astrai.inference.cache.workspace import InferenceWorkspace
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import Request
from astrai.inference.engine.engine import InferenceEngine
from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.model.kv_cache import cache_layout_from_config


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


def _hybrid_config():
    return AutoRegressiveLMConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,  # intentionally != hidden_size // num_attention_heads (8)
        rotary_dim=8,
        use_qk_norm=True,
        use_gated_attention=True,
        layer_types=["gdn", "gqa", "gdn", "gqa"],
        gdn_num_key_heads=2,
        gdn_num_value_heads=4,
        gdn_key_head_dim=8,
        gdn_value_head_dim=8,
        gdn_conv_kernel_size=4,
        max_position_embeddings=64,
    )


def _pure_gdn_config():
    return AutoRegressiveLMConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        attn_type="gdn",
        gdn_num_key_heads=2,
        gdn_num_value_heads=4,
        gdn_key_head_dim=8,
        gdn_value_head_dim=8,
        gdn_conv_kernel_size=4,
        max_position_embeddings=64,
    )


def test_hybrid_cache_layout_compacts_kv_and_disables_prefix_cache():
    cfg = _hybrid_config()
    layout = cache_layout_from_config(cfg)
    assert layout.n_kv_layers == 2
    assert layout.kv_layer_indices == (None, 0, None, 1)
    assert layout.head_dim == 16
    assert layout.has_recurrent
    assert layout.recurrent_spec.n_layers == 2
    assert layout.recurrent_layer_indices == (0, None, 1, None)

    pool = BlockPool(
        n_layers=layout.n_kv_layers,
        n_kv_heads=layout.n_kv_heads,
        head_dim=layout.head_dim,
        max_batch_size=4,
        max_seq_len=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=4,
        n_tokens=32,
        kv_layer_indices=layout.kv_layer_indices,
        recurrent_spec=layout.recurrent_spec,
        recurrent_layer_indices=layout.recurrent_layer_indices,
    )
    assert pool._storage.k_buffer.shape[0] == 2
    assert pool._storage.k_buffer.shape[-1] == 16
    assert pool.prefix is None
    assert pool.recurrent is not None


@pytest.mark.parametrize("cfg_fn", [_hybrid_config, _pure_gdn_config])
def test_stateful_chunked_prefill_and_decode_matches_dense_forward(cfg_fn):
    torch.manual_seed(7)
    cfg = cfg_fn()
    model = AutoRegressiveLM(cfg).eval()
    layout = cache_layout_from_config(cfg)

    pool = BlockPool(
        n_layers=layout.n_kv_layers,
        n_kv_heads=layout.n_kv_heads,
        head_dim=layout.head_dim,
        max_batch_size=2,
        max_seq_len=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=4,
        n_tokens=64,
        kv_layer_indices=layout.kv_layer_indices,
        recurrent_spec=layout.recurrent_spec,
        recurrent_layer_indices=layout.recurrent_layer_indices,
    )
    mgr = CacheManager(pool)
    ws = InferenceWorkspace(
        max_batch_size=2,
        max_q_heads=cfg.num_attention_heads,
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
        entries = [
            req_a.execution("prefill", 0, 4),
            req_b.execution("prefill", 0, 6),
        ]
        packed_ids = torch.tensor(tokens_a[:4] + tokens_b, dtype=torch.long)
        packed_pos = torch.tensor(list(range(4)) + list(range(6)), dtype=torch.long)
        logits_1 = model(
            packed_ids,
            position_ids=packed_pos,
            kv_cache=ws.bind(pool, entries),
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
        dec_entries = [
            req_a.execution("decode", 7, 1),
            req_b.execution("decode", 6, 1),
        ]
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


def test_inference_engine_greedy_generate_matches_stateless_hybrid():
    torch.manual_seed(11)
    cfg = _hybrid_config()
    model = AutoRegressiveLM(cfg).eval()
    tokenizer = _DummyTokenizer()
    core = EngineLoop(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=2,
        max_seq_len=32,
        device="cpu",
        dtype=torch.float32,
        enable_cuda_graph=False,
    )
    engine = InferenceEngine(model, tokenizer, core=core)

    prompts = [[5, 12, 19, 7, 25], [9, 3, 18, 22]]
    max_new = 6
    expected = []
    with torch.no_grad():
        for prompt in prompts:
            ids = torch.tensor([prompt], dtype=torch.long)
            tokens = []
            for _ in range(max_new):
                nxt = int(model(ids)["logits"][0, -1].argmax())
                tokens.append(nxt)
                if nxt == tokenizer.eos_token_id:
                    break
                ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            expected.append("".join(str(t) for t in tokens))

    outputs = engine.generate(
        [" ".join(str(x) for x in p) for p in prompts],
        max_new_tokens=max_new,
        temperature=0.0,
    )
    engine.shutdown()
    assert outputs == expected


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("enable_cuda_graph", [False, True])
def test_inference_engine_hybrid_cuda_matches_stateless(enable_cuda_graph):
    torch.manual_seed(13)
    cfg = AutoRegressiveLMConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rotary_dim=16,
        use_qk_norm=True,
        use_gated_attention=True,
        layer_types=["gdn", "gqa", "gdn", "gqa"],
        gdn_num_key_heads=2,
        gdn_num_value_heads=4,
        gdn_key_head_dim=16,
        gdn_value_head_dim=16,
        gdn_conv_kernel_size=4,
        max_position_embeddings=64,
    )
    model = AutoRegressiveLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    tokenizer = _DummyTokenizer()
    core = EngineLoop(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=2,
        max_seq_len=32,
        device="cuda",
        dtype=torch.bfloat16,
        enable_cuda_graph=enable_cuda_graph,
    )
    engine = InferenceEngine(model, tokenizer, core=core)

    prompts = [[5, 12, 19, 7, 25], [9, 3, 18, 22]]
    max_new = 6
    expected = []
    with torch.no_grad():
        for prompt in prompts:
            ids = torch.tensor([prompt], dtype=torch.long, device="cuda")
            tokens = []
            for _ in range(max_new):
                nxt = int(model(ids)["logits"][0, -1].argmax())
                tokens.append(nxt)
                if nxt == tokenizer.eos_token_id:
                    break
                ids = torch.cat(
                    [ids, torch.tensor([[nxt]], dtype=torch.long, device="cuda")], dim=1
                )
            expected.append("".join(str(t) for t in tokens))

    outputs = engine.generate(
        [" ".join(str(x) for x in p) for p in prompts],
        max_new_tokens=max_new,
        temperature=0.0,
    )
    engine.shutdown()
    assert outputs == expected
