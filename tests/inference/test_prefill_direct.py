"""Direct input-K/V prefill path for GQA paged cache."""

from types import SimpleNamespace

import pytest
import torch

from astrai.config.model_config import ModelConfig
from astrai.inference.cache import BlockPool
from astrai.inference.cache.workspace import InferenceWorkspace
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.request import Request
from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.model.kv_cache import (
    CacheLayout,
    KVStorage,
    PagedKVSpec,
    cache_layout_from_config,
)
from tests.support.capabilities import skip_no_cuda


def _config() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        max_position_embeddings=64,
        num_hidden_layers=2,
        rms_norm_eps=1e-5,
        attn_type="gqa",
        ffn_type="mlp",
    )


def _snapshot(pool: BlockPool):
    return tuple(
        (storage.k_buffer.clone(), storage.v_buffer.clone())
        for storage in pool.storages_of(KVStorage)
    )


def _clear(pool: BlockPool):
    for storage in pool.storages_of(KVStorage):
        storage.k_buffer.zero_()
        storage.v_buffer.zero_()


def _run_case(device, dtype):
    torch.manual_seed(17)
    cfg = _config()
    model = AutoRegressiveLM(cfg).to(device=device, dtype=dtype).eval()
    layout = cache_layout_from_config(cfg)
    pool = BlockPool(
        layout,
        max_batch_size=2,
        max_seq_len=32,
        device=torch.device(device),
        dtype=dtype,
        page_size=4,
        n_tokens=64,
    )
    manager = CacheManager(pool)
    tokens_a = [5, 11, 19, 23, 7, 3, 14, 29, 41]
    tokens_b = [9, 2, 17, 31, 44]
    req_a = Request("a", tokens_a)
    req_b = Request("b", tokens_b)
    assert manager.alloc([req_a, req_b]) == [True, True]

    # Non-contiguous physical pages with a shared-looking layout gap.
    pages_a = [9, 2, 13]
    pages_b = [5, 14]
    for request, pages in ((req_a, pages_a), (req_b, pages_b)):
        row = pool.page_table[request.cache_slot]
        row.zero_()
        row[: len(pages)] = torch.tensor(pages, dtype=torch.int32, device=device)
    pool.page_table_version += 1

    ws = InferenceWorkspace(
        max_batch_size=2,
        max_q_heads=4,
        head_dim=32,
        device=torch.device(device),
        dtype=dtype,
    )
    first_entries = [
        req_a.execution("prefill", 0, 7),
        req_b.execution("prefill", 0, 5),
    ]
    first_ids = torch.tensor(tokens_a[:7] + tokens_b, dtype=torch.long, device=device)
    first_pos = torch.tensor(
        list(range(7)) + list(range(5)), dtype=torch.long, device=device
    )

    bound = ws.bind(pool, first_entries, direct_prefill=True)
    assert bound.direct_prefill
    assert bound.direct_cu_seqlens.tolist() == [0, 7, 12]
    expected_slots = torch.tensor(
        [
            page * 4 + pos % 4
            for page, pos in [
                (pages_a[0], 0),
                (pages_a[0], 1),
                (pages_a[0], 2),
                (pages_a[0], 3),
                (pages_a[1], 4),
                (pages_a[1], 5),
                (pages_a[1], 6),
                (pages_b[0], 0),
                (pages_b[0], 1),
                (pages_b[0], 2),
                (pages_b[0], 3),
                (pages_b[1], 4),
            ]
        ],
        dtype=torch.long,
        device=device,
    )
    torch.testing.assert_close(bound.direct_slots, expected_slots)

    def run(first_direct):
        _clear(pool)
        with torch.no_grad():
            logits = model(
                first_ids,
                position_ids=first_pos,
                kv_cache=ws.bind(pool, first_entries, direct_prefill=first_direct),
            )["logits"]
            cache = _snapshot(pool)

            cont_entries = [req_a.execution("prefill", 7, 2)]
            cont_logits = model(
                torch.tensor(tokens_a[7:9], dtype=torch.long, device=device),
                position_ids=torch.tensor([7, 8], dtype=torch.long, device=device),
                kv_cache=ws.bind(pool, cont_entries),
            )["logits"]

            dec_entries = [req_a.execution("decode", 9, 1)]
            dec_logits = model(
                torch.tensor([15], dtype=torch.long, device=device),
                position_ids=torch.tensor([9], dtype=torch.long, device=device),
                kv_cache=ws.bind(pool, dec_entries),
            )["logits"]
        return logits, cache, cont_logits, dec_logits

    direct = run(True)
    paged = run(False)
    tol = 0.02 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(direct[0].float(), paged[0].float(), rtol=tol, atol=tol)
    for (dk, dv), (pk, pv) in zip(direct[1], paged[1]):
        torch.testing.assert_close(dk, pk, rtol=0, atol=0)
        torch.testing.assert_close(dv, pv, rtol=0, atol=0)
    torch.testing.assert_close(direct[2].float(), paged[2].float(), rtol=tol, atol=tol)
    torch.testing.assert_close(direct[3].float(), paged[3].float(), rtol=tol, atol=tol)
    manager.free([req_a, req_b])


def test_direct_prefill_matches_paged_cpu():
    _run_case("cpu", torch.float32)


@pytest.mark.cuda
@skip_no_cuda
def test_direct_prefill_matches_paged_cuda(monkeypatch):
    from astrai.extension.attention import cuda as attention_cuda

    calls = []
    original = attention_cuda.append_kvcache

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(attention_cuda, "append_kvcache", counted)
    _run_case("cuda", torch.bfloat16)
    # Both GQA layers in the direct run write through the native append op.
    assert len(calls) == 2


def test_can_direct_prefill_requires_all_requests_at_zero(monkeypatch):
    from astrai.inference.worker import model_runner as mr

    monkeypatch.setattr(mr, "is_available", lambda _name: True)
    runner = SimpleNamespace(
        device="cuda",
        dtype=torch.bfloat16,
        _layout=CacheLayout(
            layer_types=("gqa",),
            specs=(PagedKVSpec(layer_ids=(0,), n_kv_heads=2, head_dim=64),),
        ),
    )
    entry = lambda pos, phase="prefill": SimpleNamespace(phase=phase, position=pos)

    assert mr.GPUModelRunner._can_direct_prefill(runner, [entry(0), entry(0)])
    # Continuation chunk, prefix hit (position > 0), and mixed-history batches.
    assert not mr.GPUModelRunner._can_direct_prefill(runner, [entry(0), entry(4)])
    assert not mr.GPUModelRunner._can_direct_prefill(runner, [entry(4)])
    assert not mr.GPUModelRunner._can_direct_prefill(
        runner, [entry(0), entry(0, "decode")]
    )
    assert not mr.GPUModelRunner._can_direct_prefill(runner, [])


def test_bind_disables_direct_prefill_for_nonzero_positions():
    torch.manual_seed(19)
    cfg = _config()
    layout = cache_layout_from_config(cfg)
    pool = BlockPool(
        layout,
        max_batch_size=2,
        max_seq_len=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=4,
        n_tokens=64,
    )
    manager = CacheManager(pool)
    req_a = Request("a", [5, 11, 19, 23, 7])
    req_b = Request("b", [9, 2, 17, 31])
    assert manager.alloc([req_a, req_b]) == [True, True]
    ws = InferenceWorkspace(
        max_batch_size=2,
        max_q_heads=4,
        head_dim=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    entries = [
        req_a.execution("prefill", 0, 3),
        req_b.execution("prefill", 2, 2),
    ]
    bound = ws.bind(pool, entries, direct_prefill=True)
    assert not bound.direct_prefill
    assert bound.direct_cu_seqlens is None
    assert bound.direct_slots is None
    manager.free([req_a, req_b])


@pytest.mark.cuda
@skip_no_cuda
def test_engine_generate_matches_between_direct_and_paged(monkeypatch):
    from astrai.inference.core.loop import EngineLoop
    from astrai.inference.engine.engine import InferenceEngine
    from astrai.inference.types import EngineConfig, SamplingParams
    from astrai.inference.worker import model_runner as mr

    class Tok:
        eos_token_id = 1
        pad_token_id = 0

        def encode(self, text, add_special_tokens=True):
            if isinstance(text, list):
                return [[int(x) for x in item.split()] for item in text]
            return [int(x) for x in text.split()]

        def decode(self, ids, skip_special_tokens=True):
            if ids and isinstance(ids[0], list):
                return [" ".join(str(i) for i in row) for row in ids]
            return " ".join(str(i) for i in ids)

    torch.manual_seed(23)
    model = AutoRegressiveLM(_config()).to(device="cuda", dtype=torch.bfloat16).eval()
    prompts = [
        " ".join(
            str(x)
            for x in [
                5,
                11,
                19,
                23,
                7,
                3,
                14,
                29,
                41,
                2,
                8,
                17,
                31,
                44,
                9,
                12,
                21,
                27,
                33,
                38,
            ]
        ),
        " ".join(str(x) for x in [9, 2, 17, 31, 44, 5, 11, 19, 23, 7, 3, 14, 29]),
    ]
    sampling = SamplingParams(temperature=0.0)
    orig = mr.GPUModelRunner._can_direct_prefill
    seen = []

    def tracked(self, requests):
        result = orig(self, requests)
        seen.append(result)
        return result

    def generate():
        core = EngineLoop(
            model=model,
            config=EngineConfig(
                max_batch_size=2,
                max_seq_len=64,
                device="cuda",
                dtype=torch.bfloat16,
                enable_cuda_graph=False,
                enable_overlap=False,
                token_budget=8,
            ),
        )
        engine = InferenceEngine(model, Tok(), core=core)
        try:
            return engine.generate(prompts, sampling=sampling, max_tokens=4)
        finally:
            engine.shutdown()

    monkeypatch.setattr(mr.GPUModelRunner, "_can_direct_prefill", lambda self, r: False)
    paged = generate()
    monkeypatch.setattr(mr.GPUModelRunner, "_can_direct_prefill", tracked)
    direct = generate()
    assert seen and any(seen) and not all(seen)
    assert direct == paged
