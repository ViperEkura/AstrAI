"""CUDA attention verification: paged KV cache, Torch parity, graph replay, and FP8 KV."""

import pytest
import torch

from astrai.extension import attention, op_backend
from astrai.extension.attention import native as torch_attention
from astrai.extension.attention.cuda import attention_with_kvcache
from astrai.extension.runtime import is_available
from astrai.inference.cache import BlockPool
from astrai.inference.cache.workspace import InferenceWorkspace
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import Request
from astrai.inference.worker.graph import CUDAGraphRunner
from tests.support.cache import appended_slots, bind_cache
from tests.support.capabilities import requires_kernel, skip_no_cuda
from tests.support.kernels import cosine_similarity
from tests.support.models import D
from tests.support.tokenizers import FakeTokenizer

skip_no_attn = requires_kernel("attention")


@pytest.mark.cuda
@pytest.mark.parametrize("regular", [False, True])
@pytest.mark.parametrize("page_size", [1, 16])
@pytest.mark.parametrize("mixed", [False, True])
@torch.inference_mode()
def test_torch_paged_decode_batches_shuffled_and_mixed_histories(
    monkeypatch, page_size, mixed, regular
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(43)
    device, dtype = "cuda", torch.bfloat16
    lengths = [5, 19, 32, 0] if mixed else [20, 20, 20, 20]
    batch = len(lengths)
    max_blocks = (max(lengths) + page_size) // page_size
    cols = max_blocks + 2
    num_pages = batch * cols + 4
    kc = torch.full(
        (num_pages, page_size, 2, 32), float("nan"), device=device, dtype=dtype
    )
    vc = torch.full_like(kc, float("nan"))
    # Share page 0 as a read-only prefix between rows 1 and 2; shuffle all remaining pages.
    free = iter(torch.randperm(num_pages - 1).add(1).tolist())
    rows = []
    for i, n in enumerate(lengths):
        need = (n + page_size) // page_size
        row = []
        for j in range(need):
            if page_size == 16 and i in (1, 2) and j == 0:
                row.append(0)
            else:
                row.append(next(free))
        # Include both negative and positive out-of-range sentinels in inactive tail columns.
        tail = [-1, num_pages + 5] * ((cols - need + 1) // 2)
        row.extend(tail[: cols - need])
        rows.append(row)
    pages = torch.tensor(rows, device=device, dtype=torch.int32)
    flat_k, flat_v = kc.flatten(0, 1), vc.flatten(0, 1)
    # Initialize shared prefix page 0 once, then every row's live history slots.
    if page_size == 16:
        kc[0].copy_(torch.randn(page_size, 2, 32, device=device, dtype=dtype))
        vc[0].copy_(torch.randn(page_size, 2, 32, device=device, dtype=dtype))
    for i, n in enumerate(lengths):
        for pos in range(n):
            b_idx = pos // page_size
            if page_size == 16 and i in (1, 2) and b_idx == 0:
                continue
            slot = int(pages[i, b_idx]) * page_size + (pos % page_size)
            flat_k[slot].copy_(torch.randn(2, 32, device=device, dtype=dtype))
            flat_v[slot].copy_(torch.randn(2, 32, device=device, dtype=dtype))

    q, k, v = [torch.randn(batch, h, 32, device=device, dtype=dtype) for h in (6, 2, 2)]
    qin, kin, vin = tuple(t.unsqueeze(1) for t in (q, k, v)) if regular else (q, k, v)
    past = torch.tensor(lengths, device=device, dtype=torch.int32)
    expected_k, expected_v = kc.clone(), vc.clone()
    ref_out = []
    # Force the ordered reference loop so reference and batched paths stay independent.
    with monkeypatch.context() as mp, op_backend(attention="torch"):
        mp.setattr(torch_attention, "_MAX_BATCHED_PAGED_BYTES", -1)
        for i in range(batch):
            ref_out.append(
                attention(
                    qin[i : i + 1],
                    kin[i : i + 1],
                    vin[i : i + 1],
                    k_cache=expected_k,
                    v_cache=expected_v,
                    cache_seqlens=past[i : i + 1],
                    page_table=pages[i : i + 1],
                    is_causal=True,
                )
            )
    paged_hits = []
    orig_paged = torch_attention._try_batched_paged_decode

    def spy_paged(*args, **kwargs):
        res = orig_paged(*args, **kwargs)
        paged_hits.append(res is not None)
        return res

    monkeypatch.setattr(torch_attention, "_try_batched_paged_decode", spy_paged)
    with op_backend(attention="torch"):
        actual = attention(
            qin,
            kin,
            vin,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=past,
            page_table=pages,
            is_causal=True,
        )
    assert paged_hits == [True]
    assert actual.shape == qin.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.float(), torch.cat(ref_out).float(), rtol=0.025, atol=0.025
    )
    assert torch.equal(kc.view(torch.int16), expected_k.view(torch.int16))
    assert torch.equal(vc.view(torch.int16), expected_v.view(torch.int16))


@pytest.mark.cuda
@torch.inference_mode()
def test_torch_paged_decode_batches_empty_histories(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(7)
    kc = torch.full((4, 16, 2, 32), float("nan"), device="cuda", dtype=torch.bfloat16)
    vc = torch.full_like(kc, float("nan"))
    q, k, v = [
        torch.randn(3, h, 32, device="cuda", dtype=torch.bfloat16) for h in (6, 2, 2)
    ]
    past = torch.zeros(3, device="cuda", dtype=torch.int32)
    pages = torch.tensor([[2], [0], [3]], device="cuda", dtype=torch.int32)
    expected_k, expected_v = kc.clone(), vc.clone()
    with op_backend(attention="torch"):
        ref = torch.cat(
            [
                attention(
                    q[i : i + 1],
                    k[i : i + 1],
                    v[i : i + 1],
                    k_cache=expected_k,
                    v_cache=expected_v,
                    cache_seqlens=past[i : i + 1],
                    page_table=pages[i : i + 1],
                    is_causal=True,
                )
                for i in range(3)
            ]
        )
        paged_hits = []
        orig_paged = torch_attention._try_batched_paged_decode

        def spy_paged(*args, **kwargs):
            res = orig_paged(*args, **kwargs)
            paged_hits.append(res is not None)
            return res

        monkeypatch.setattr(torch_attention, "_try_batched_paged_decode", spy_paged)
        actual = attention(
            q,
            k,
            v,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=past,
            page_table=pages,
            is_causal=True,
        )
    assert paged_hits == [True]
    torch.testing.assert_close(actual.float(), ref.float(), rtol=0.015, atol=0.015)
    assert torch.equal(kc.view(torch.int16), expected_k.view(torch.int16))
    assert torch.equal(vc.view(torch.int16), expected_v.view(torch.int16))


@pytest.mark.cuda
@torch.inference_mode()
def test_torch_paged_decode_preserves_order_on_shared_write_page():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    # Case 1: row 1 overwrites row 0's history at slot 0.
    kc = torch.zeros(3, 1, 1, 1, device="cuda", dtype=torch.bfloat16)
    vc = torch.tensor([2.0, 0.0, 6.0], device="cuda", dtype=torch.bfloat16).view_as(kc)
    q = k = torch.zeros(2, 1, 1, device="cuda", dtype=torch.bfloat16)
    v = torch.tensor([4.0, 10.0], device="cuda", dtype=torch.bfloat16).view_as(q)
    with op_backend(attention="torch"):
        out = attention(
            q,
            k,
            v,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=torch.tensor([1, 1], device="cuda", dtype=torch.int32),
            page_table=torch.tensor([[0, 1], [2, 0]], device="cuda", dtype=torch.int32),
        )
    torch.testing.assert_close(
        out.flatten().float(), torch.tensor([3.0, 8.0], device="cuda")
    )
    torch.testing.assert_close(
        vc.flatten().float(), torch.tensor([10.0, 4.0, 6.0], device="cuda")
    )

    # Case 2: both rows append into the same physical page at consecutive slots.
    kc2 = torch.zeros(1, 2, 1, 1, device="cuda", dtype=torch.bfloat16)
    vc2 = torch.zeros_like(kc2)
    q2 = k2 = torch.zeros(2, 1, 1, device="cuda", dtype=torch.bfloat16)
    v2 = torch.tensor([4.0, 10.0], device="cuda", dtype=torch.bfloat16).view_as(q2)
    with op_backend(attention="torch"):
        out2 = attention(
            q2,
            k2,
            v2,
            k_cache=kc2,
            v_cache=vc2,
            cache_seqlens=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            page_table=torch.tensor([[0], [0]], device="cuda", dtype=torch.int32),
        )
    torch.testing.assert_close(
        out2.flatten().float(), torch.tensor([4.0, 7.0], device="cuda")
    )
    torch.testing.assert_close(
        vc2.flatten().float(), torch.tensor([4.0, 10.0], device="cuda")
    )

    # Case 3: row 0 reads page 0 while row 1 appends to page 0 at another slot.
    kc3 = torch.zeros(2, 2, 1, 1, device="cuda", dtype=torch.bfloat16)
    vc3 = torch.tensor(
        [[2.0, 0.0], [0.0, 0.0]], device="cuda", dtype=torch.bfloat16
    ).view_as(kc3)
    q3 = k3 = torch.zeros(2, 1, 1, device="cuda", dtype=torch.bfloat16)
    v3 = torch.tensor([4.0, 10.0], device="cuda", dtype=torch.bfloat16).view_as(q3)
    with op_backend(attention="torch"):
        out3 = attention(
            q3,
            k3,
            v3,
            k_cache=kc3,
            v_cache=vc3,
            cache_seqlens=torch.tensor([2, 1], device="cuda", dtype=torch.int32),
            page_table=torch.tensor(
                [[0, 1], [0, -1]], device="cuda", dtype=torch.int32
            ),
        )
    torch.testing.assert_close(
        out3.flatten().float(), torch.tensor([2.0, 6.0], device="cuda")
    )
    torch.testing.assert_close(
        vc3.flatten().float(), torch.tensor([2.0, 10.0, 4.0, 0.0], device="cuda")
    )


@pytest.mark.cuda
@pytest.mark.parametrize("reason", ["budget", "padding", "alias"])
@torch.inference_mode()
def test_torch_paged_decode_cuda_fallbacks_preserve_results(monkeypatch, reason):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(19)
    device, dtype = "cuda", torch.bfloat16
    if reason == "padding":
        # max_len=600, total_live=602, batch*max_len=1200 < 4*602+512? Use batch=8.
        lengths = [600] + [0] * 7
        page_size = 16
    else:
        lengths = [4, 5]
        page_size = 4
    batch = len(lengths)
    max_blocks = (max(lengths) + page_size) // page_size
    num_pages = batch * max_blocks + 2
    kc = torch.randn(num_pages, page_size, 1, 16, device=device, dtype=dtype)
    vc = kc if reason == "alias" else torch.randn_like(kc)
    perm = torch.randperm(num_pages, device=device, dtype=torch.int32)
    pages = perm[: batch * max_blocks].reshape(batch, max_blocks).contiguous()
    past = torch.tensor(lengths, device=device, dtype=torch.int32)
    q = torch.randn(batch, 2, 16, device=device, dtype=dtype)
    k = torch.randn(batch, 1, 16, device=device, dtype=dtype)
    v = torch.randn(batch, 1, 16, device=device, dtype=dtype)
    ek = kc.clone()
    ev = ek if reason == "alias" else vc.clone()

    with op_backend(attention="torch"):
        if reason == "budget":
            monkeypatch.setattr(torch_attention, "_MAX_BATCHED_PAGED_BYTES", 896)
        ref = torch.cat(
            [
                attention(
                    q[i : i + 1],
                    k[i : i + 1],
                    v[i : i + 1],
                    k_cache=ek,
                    v_cache=ev,
                    cache_seqlens=past[i : i + 1],
                    page_table=pages[i : i + 1],
                    is_causal=True,
                )
                for i in range(batch)
            ]
        )
        paged_hits = []
        orig_paged = torch_attention._try_batched_paged_decode

        def spy_paged(*args, **kwargs):
            res = orig_paged(*args, **kwargs)
            paged_hits.append(res is not None)
            return res

        monkeypatch.setattr(torch_attention, "_try_batched_paged_decode", spy_paged)
        actual = attention(
            q,
            k,
            v,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=past,
            page_table=pages,
            is_causal=True,
        )
    if reason == "alias":
        assert paged_hits == []
    else:
        assert paged_hits == [False]
    torch.testing.assert_close(actual.float(), ref.float(), rtol=0.02, atol=0.02)
    torch.testing.assert_close(kc, ek, rtol=0, atol=0)
    torch.testing.assert_close(vc, ev, rtol=0, atol=0)


@pytest.mark.cuda
@torch.inference_mode()
def test_torch_paged_decode_rejects_invalid_active_page_before_write():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    kc, vc = [
        torch.zeros(4, 2, 1, 4, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    q = torch.ones(2, 1, 4, device="cuda", dtype=torch.bfloat16)
    with (
        op_backend(attention="torch"),
        pytest.raises(ValueError, match="page index outside cache"),
    ):
        attention(
            q,
            q,
            q,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=torch.tensor([1, 2], device="cuda", dtype=torch.int32),
            page_table=torch.tensor(
                [[0, -1], [1, 4]], device="cuda", dtype=torch.int32
            ),
        )
    assert not kc.any() and not vc.any()


@pytest.mark.cuda
@skip_no_attn
def test_native_entries_and_regular_cache_layout():
    native = torch.ops.astrai
    assert {name for name in dir(native) if name.startswith("attention")} == {
        "attention",
        "attention_varlen",
        "attention_with_kvcache",
    }
    q = torch.randn(2, 3, 2, 64, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    kc = torch.zeros(2, 4, 2, 64, device=q.device, dtype=q.dtype)
    vc = torch.zeros_like(kc)
    pages = torch.tensor([[1], [0]], device=q.device, dtype=torch.int32)
    past = torch.zeros(2, device=q.device, dtype=torch.int32)
    out = native.attention_with_kvcache(q, kc, vc, k, v, past, pages, is_causal=True)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
        is_causal=True,
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), expected, rtol=0.03, atol=0.035)
    torch.testing.assert_close(kc.flip(0)[:, :3], k, rtol=0, atol=0)
    torch.testing.assert_close(vc.flip(0)[:, :3], v, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_multiquery_cache_matches_token_decode(dtype):
    if not torch.cuda.is_available() or not is_available("attention"):
        pytest.skip("native CUDA attention required")

    # A chunk spans multiple physical pages with distinct request histories.
    batch, tokens, page = 2, 17, 16
    torch.manual_seed(137)
    q, k, v = [
        torch.randn(batch, tokens, heads, 128, device="cuda", dtype=dtype)
        for heads in (16, 4, 4)
    ]
    past = torch.tensor([15, 31], device="cuda", dtype=torch.int32)
    pages = torch.tensor([[4, 0, 2], [3, 5, 1]], device="cuda", dtype=torch.int32)
    kc = torch.randn(6, page, 4, 128, device="cuda", dtype=dtype)
    vc = torch.randn_like(kc)
    step_k, step_v = kc.clone(), vc.clone()
    with op_backend(attention="cuda"):
        out = attention(
            q,
            k,
            v,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=past,
            page_table=pages,
            is_causal=True,
        )
        steps = [
            attention(
                q[:, i],
                k[:, i],
                v[:, i],
                k_cache=step_k,
                v_cache=step_v,
                cache_seqlens=past + i,
                page_table=pages,
                is_causal=True,
            )
            for i in range(tokens)
        ]
    torch.testing.assert_close(out, torch.stack(steps, dim=1), rtol=0.03, atol=0.015)
    torch.testing.assert_close(kc, step_k, rtol=0, atol=0)
    torch.testing.assert_close(vc, step_v, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [32, 128, 256])
def test_decode_bitwise_across_graphs(dtype, dim):
    if not is_available("attention") or not torch.cuda.is_available():
        pytest.skip("native CUDA attention required")

    torch.manual_seed(91)
    device = "cuda"
    page_size, heads, kv_heads = 16, 16, 4
    lengths = (1, 64, 65, 2048, 4096, 4097, 8193, 16384)
    pages = max(lengths) // page_size
    k_cache = torch.randn(
        pages + 3, page_size, kv_heads, dim, device=device, dtype=dtype
    )
    v_cache = torch.randn_like(k_cache)
    table = torch.randperm(pages, device=device, dtype=torch.int32)
    q = torch.randn(1, heads, dim, device=device, dtype=dtype)
    k_new = torch.randn(1, kv_heads, dim, device=device, dtype=dtype)
    v_new = torch.randn_like(k_new)
    native = torch.ops.astrai.attention_with_kvcache
    expected = {}
    # A graph per request capacity, followed by a larger graph with the same row
    # in a different batch slot. Other rows write a separate physical page.
    for batch, width, replay_lengths in [
        (1, (length + page_size - 1) // page_size, [length]) for length in lengths
    ] + [
        (1, pages, lengths),
        (4, pages, lengths),
    ]:
        tables = torch.full((batch, width), pages, device=device, dtype=torch.int32)
        tables[:-1, 0] += torch.arange(batch - 1, device=device, dtype=torch.int32)
        tables[-1].copy_(table[:width])
        past = torch.zeros(batch, device=device, dtype=torch.int32)
        qs, ks, vs = [t.repeat(batch, 1, 1) for t in (q, k_new, v_new)]
        args = (qs, k_cache, v_cache, ks, vs, past, tables)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = native(*args)
        for length in replay_lengths:
            past[-1] = length - 1
            graph.replay()
            value = out[-1].view(torch.int16).clone()
            if length in expected:
                assert torch.equal(value, expected[length])
            else:
                expected[length] = value


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_multiquery_split_graph_replay(dtype):
    if not torch.cuda.is_available() or not is_available("attention"):
        pytest.skip("native CUDA attention required")
    torch.manual_seed(127)
    page, tokens, heads, kv_heads, dim = 16, 65, 4, 2, 64
    device = "cuda"
    q, k, v = [
        torch.randn(1, tokens, h, dim, device=device, dtype=dtype)
        for h in (heads, kv_heads, kv_heads)
    ]
    n = 160
    kc, vc = [
        torch.randn(2 * n, page, kv_heads, dim, device=device, dtype=dtype)
        for _ in range(2)
    ]
    pages = torch.randperm(n, device=device, dtype=torch.int32)
    mask = torch.ones(1, 1, tokens, n * page, device=device, dtype=torch.bool)
    mask[..., 0, :] = False
    native = torch.ops.astrai.attention_with_kvcache
    expected = {}
    for batch, width in [(1, 8), (1, n), (2, n)]:
        table = pages[:width].repeat(batch, 1)
        if batch == 2:
            table[0] += n
        past = torch.zeros(batch, device=device, dtype=torch.int32)
        args = [t.repeat(batch, 1, 1, 1) for t in (q, k, v)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = native(
                args[0],
                kc,
                vc,
                args[1],
                args[2],
                past,
                table,
                None,
                mask[..., : width * page],
                True,
            )
        for length in [15, 57, 401, 2031]:
            if length + tokens > width * page:
                continue
            past[-1] = length
            graph.replay()
            actual = out[-1].clone()
            assert torch.count_nonzero(actual[0]).item() == 0
            if length in expected:
                assert torch.equal(
                    actual.view(torch.int16), expected[length].view(torch.int16)
                )
            else:
                expected[length] = actual
                logical = pages[: (length + tokens + page - 1) // page].long()
                kk, vv = [
                    x[logical]
                    .flatten(0, 1)[: length + tokens]
                    .repeat_interleave(heads // kv_heads, dim=1)
                    for x in (kc, vc)
                ]
                visible = torch.arange(length + tokens, device=device)[None, :] <= (
                    length + torch.arange(tokens, device=device)[:, None]
                )
                visible[0] = False
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q[0].transpose(0, 1).float(),
                    kk.transpose(0, 1).float(),
                    vv.transpose(0, 1).float(),
                    attn_mask=visible,
                ).transpose(0, 1)
                torch.testing.assert_close(actual.float(), ref, rtol=0.035, atol=0.012)


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(("sq", "hq", "hkv"), [(4, 16, 4), (8, 32, 4)])
def test_multiquery_packgqa_1warp_and_4warp(head_dim, sq, hq, hkv):
    """Multi-query PackGQA Split-KV (1-warp & 4-warp) and strided append match single-token decode."""
    if not torch.cuda.is_available() or not is_available("attention"):
        pytest.skip("native CUDA attention required")
    torch.manual_seed(211 + head_dim + sq)
    batch, seq, page = 2, 1024, 16
    pages_per_req = (seq + sq + page - 1) // page
    num_pages = batch * pages_per_req
    dtype = torch.bfloat16

    q = torch.randn(batch, sq, hq, head_dim, device="cuda", dtype=dtype)
    # Non-contiguous head stride exercises scalar fallback in append_kv.
    k_pad = torch.randn(batch, sq, hkv * 2, head_dim, device="cuda", dtype=dtype)
    v_pad = torch.randn(batch, sq, hkv * 2, head_dim, device="cuda", dtype=dtype)
    k, v = k_pad[:, :, ::2], v_pad[:, :, ::2]

    past = torch.tensor([seq - 13, seq], device="cuda", dtype=torch.int32)
    pages = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        batch, pages_per_req
    )
    kc = torch.randn(num_pages, page, hkv, head_dim, device="cuda", dtype=dtype) * 0.5
    vc = torch.randn_like(kc)
    step_k, step_v = kc.clone(), vc.clone()

    with op_backend(attention="cuda"):
        out = attention(
            q,
            k,
            v,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=past,
            page_table=pages,
            is_causal=True,
        )
        steps = [
            attention(
                q[:, i],
                k[:, i],
                v[:, i],
                k_cache=step_k,
                v_cache=step_v,
                cache_seqlens=past + i,
                page_table=pages,
                is_causal=True,
            )
            for i in range(sq)
        ]
    torch.testing.assert_close(out, torch.stack(steps, dim=1), rtol=0.03, atol=0.015)
    torch.testing.assert_close(kc, step_k, rtol=0, atol=0)
    torch.testing.assert_close(vc, step_v, rtol=0, atol=0)


def _mk_task_cache(pool: BlockPool) -> CacheManager:
    return CacheManager(pool)


from tests.support.cache import make_cache_workspace


def _ws(pool: BlockPool) -> InferenceWorkspace:
    return make_cache_workspace(pool, max_q_heads=2)


@pytest.mark.cuda
@skip_no_cuda
def test_training_forward_matches_torch(cuda_model):
    """Training forward (kv_cache=None) resolves to a capable dense backend.

    CUDA attention cannot run training (requires a KV cache), so the default
    falls back by capability — flash when it can handle the call
    (mask-free/causal), otherwise torch SDPA.  The default path must not
    raise and must produce finite logits; explicitly selected torch SDPA
    must be deterministic across runs.
    """

    model, _ = cuda_model
    input_ids = torch.randint(0, 1000, (2, 16), device="cuda")

    with torch.no_grad():
        out_default = model(input_ids)

    with op_backend(attention="torch"):
        with torch.no_grad():
            out_torch_a = model(input_ids)
        with torch.no_grad():
            out_torch_b = model(input_ids)

    assert out_default["logits"].shape == out_torch_a["logits"].shape
    assert torch.isfinite(out_default["logits"]).all()
    torch.testing.assert_close(
        out_torch_a["logits"], out_torch_b["logits"], atol=0, rtol=0
    )


@pytest.mark.cuda
@skip_no_attn
def test_prefill_with_kv_cache_matches_torch(cuda_model):
    """Inference prefill with KV cache should match torch backend."""
    model, _ = cuda_model
    prompt_ids = [[1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15]]
    device = "cuda"
    input_ids = torch.tensor(sum(prompt_ids, []), dtype=torch.long, device=device)
    position_ids = torch.cat([torch.arange(len(p), device=device) for p in prompt_ids])

    cache = BlockPool(
        n_layers=2,
        n_kv_heads=1,
        head_dim=D,
        max_batch_size=4,
        max_seq_len=64,
        device=device,
        dtype=torch.bfloat16,
    )

    task_cache = _mk_task_cache(cache)
    ws = _ws(cache)
    req_t1 = Request("t1", prompt_ids[0])
    task_cache.alloc([req_t1])[0]
    req_t2 = Request("t2", prompt_ids[1])
    task_cache.alloc([req_t2])[0]
    kv1 = bind_cache(task_cache, ws, [req_t1, req_t2], start_pos=0)
    with torch.inference_mode():
        out_torch = model(input_ids, kv_cache=kv1, position_ids=position_ids)

    task_cache.free([req_t1])
    task_cache.free([req_t2])
    req_t1 = Request("t1", prompt_ids[0])
    task_cache.alloc([req_t1])[0]
    req_t2 = Request("t2", prompt_ids[1])
    task_cache.alloc([req_t2])[0]
    kv2 = bind_cache(task_cache, ws, [req_t1, req_t2], start_pos=0)
    with op_backend(attention="cuda"):
        with torch.inference_mode():
            out_cuda = model(input_ids, kv_cache=kv2, position_ids=position_ids)

    offset = 0
    for i, p in enumerate(prompt_ids):
        d = (
            (
                out_torch["logits"][offset : offset + len(p)].float()
                - out_cuda["logits"][offset : offset + len(p)].float()
            )
            .abs()
            .max()
            .item()
        )
        assert d == 0.0, f"Prefill diff for sample {i}: {d}"
        offset += len(p)


@pytest.mark.cuda
@skip_no_attn
@pytest.mark.parametrize("mask_len", [4, 6])
def test_masked_cached_chunk_prefill_matches_torch(cuda_model, mask_len):
    model, _ = cuda_model
    device = "cuda"
    prompt_ids = [1, 2, 3, 4, 5, 6]
    ids = torch.tensor(prompt_ids, device=device)
    key_mask = torch.tensor([[True, False, True, True, False, True]], device=device)[
        :, :mask_len
    ]

    def run(backend):
        pool = BlockPool(
            n_layers=2,
            n_kv_heads=1,
            head_dim=D,
            max_batch_size=1,
            max_seq_len=64,
            device=device,
            dtype=torch.bfloat16,
        )
        task_cache = _mk_task_cache(pool)
        workspace = _ws(pool)
        req_t = Request("t", prompt_ids)
        assert task_cache.alloc([req_t])[0]
        with op_backend(attention=backend), torch.inference_mode():
            model(
                ids[:3],
                input_mask=key_mask[:, :3],
                position_ids=torch.arange(3, device=device),
                kv_cache=bind_cache(
                    task_cache, workspace, [req_t], start_pos=0, seq_ends=[3]
                ),
            )
            chunk = model(
                ids[3:],
                input_mask=key_mask,
                position_ids=torch.arange(3, 6, device=device),
                kv_cache=bind_cache(
                    task_cache, workspace, [req_t], start_pos=3, seq_ends=[6]
                ),
            )
        return chunk["logits"]

    torch_out = run("torch")
    cuda_out = run("cuda")
    torch.testing.assert_close(cuda_out, torch_out, atol=0.05, rtol=0.05)


@pytest.mark.cuda
@skip_no_attn
def test_decode_mixed_seq_lens_matches_torch(cuda_model):
    """Decode with mixed seq_lens in batch — padding mask must produce correct output."""
    model, _ = cuda_model
    device = "cuda"

    prompt_ids = [[1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15]]
    cache = BlockPool(
        n_layers=2,
        n_kv_heads=1,
        head_dim=D,
        max_batch_size=4,
        max_seq_len=64,
        device=device,
        dtype=torch.bfloat16,
    )

    # Prefill to populate cache
    input_ids = torch.tensor(sum(prompt_ids, []), dtype=torch.long, device=device)
    position_ids = torch.cat([torch.arange(len(p), device=device) for p in prompt_ids])

    task_cache = _mk_task_cache(cache)
    ws = _ws(cache)
    req_t1 = Request("t1", prompt_ids[0])
    task_cache.alloc([req_t1])[0]
    req_t2 = Request("t2", prompt_ids[1])
    task_cache.alloc([req_t2])[0]
    kv = bind_cache(task_cache, ws, [req_t1, req_t2], start_pos=0)
    with torch.inference_mode():
        model(input_ids, kv_cache=kv, position_ids=position_ids)

    # Decode step — seq_lens are 9 and 7 (after extending)
    dec_ids = torch.tensor([99, 98], dtype=torch.long, device=device)
    dec_pos = torch.tensor([8, 6], dtype=torch.long, device=device)

    task_cache.alloc([req_t1], [9])[0]
    task_cache.alloc([req_t2], [7])[0]
    kv_t = bind_cache(task_cache, ws, [req_t1, req_t2])
    with torch.inference_mode():
        out_torch = model(dec_ids, kv_cache=kv_t, position_ids=dec_pos)

    kv_c = bind_cache(task_cache, ws, [req_t1, req_t2])
    with op_backend(attention="cuda"):
        with torch.inference_mode():
            out_cuda = model(dec_ids, kv_cache=kv_c, position_ids=dec_pos)

    diff = (out_torch["logits"].float() - out_cuda["logits"].float()).abs().max().item()
    assert diff < 0.05, f"Decode diff (mixed seq_lens): {diff}"


@pytest.mark.cuda
@skip_no_attn
def test_paged_decode_appends_new_kv_in_kernel():
    """Fused decode writes current-token K/V to each request's paged slot."""
    pool = BlockPool(
        n_layers=1,
        n_kv_heads=1,
        head_dim=D,
        max_batch_size=2,
        max_seq_len=64,
        device="cuda",
        dtype=torch.bfloat16,
        page_size=8,
        n_tokens=128,
    )
    task_cache = _mk_task_cache(pool)
    ws = _ws(pool)
    req_t1 = Request("t1", list(range(8)))
    task_cache.alloc([req_t1])[0]
    req_t2 = Request("t2", list(range(6)))
    task_cache.alloc([req_t2])[0]
    task_cache.alloc([req_t1], [9])[0]
    task_cache.alloc([req_t2], [7])[0]
    kv_cache = bind_cache(task_cache, ws, [req_t1, req_t2])
    kv_cache.k_buffer[0].zero_()
    kv_cache.v_buffer[0].zero_()

    q = torch.randn(2, 2, D, device="cuda", dtype=torch.bfloat16)
    new_k = torch.randn(2, 1, D, device="cuda", dtype=torch.bfloat16)
    new_v = torch.randn(2, 1, D, device="cuda", dtype=torch.bfloat16)
    out = attention(
        q[:, None],
        new_k[:, None],
        new_v[:, None],
        k_cache=kv_cache.k_buffer[0],
        v_cache=kv_cache.v_buffer[0],
        cache_seqlens=kv_cache.cache_seqlens,
        page_table=kv_cache.page_table,
        is_causal=True,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        kv_cache.k_buffer[0].flatten(0, 1)[appended_slots(kv_cache)],
        new_k,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        kv_cache.v_buffer[0].flatten(0, 1)[appended_slots(kv_cache)],
        new_v,
        rtol=0,
        atol=0,
    )
    assert torch.isfinite(out).all()


@pytest.mark.cuda
@skip_no_attn
def test_decode_cuda_graph_replay_is_exact(cuda_model):
    """INT32 cache indices must remain graph-capturable and replay exactly."""
    model, _ = cuda_model
    device = "cuda"
    prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    cache = BlockPool(
        n_layers=2,
        n_kv_heads=1,
        head_dim=D,
        max_batch_size=2,
        n_tokens=128,
        page_size=4,
        max_seq_len=64,
        device=device,
        dtype=torch.bfloat16,
    )
    task_cache = _mk_task_cache(cache)
    ws = _ws(cache)
    req_t1 = Request("t1", prompt_ids)
    task_cache.alloc([req_t1])[0]

    input_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    position_ids = torch.arange(len(prompt_ids), device=device)

    with op_backend(attention="cuda"), torch.inference_mode():
        model(
            input_ids,
            position_ids=position_ids,
            kv_cache=bind_cache(task_cache, ws, [req_t1], start_pos=0),
        )

        task_cache.alloc([req_t1], [len(prompt_ids) + 1])[0]
        kv_cache = bind_cache(task_cache, ws, [req_t1])
        assert kv_cache.page_table.dtype == torch.int32
        assert kv_cache.cache_seqlens.dtype == torch.int32
        assert appended_slots(kv_cache).dtype == torch.int32

        decode_args = {
            "input_ids": torch.tensor([9], dtype=torch.long, device=device),
            "position_ids": torch.tensor([len(prompt_ids)], device=device),
            "kv_cache": kv_cache,
        }
        graph = CUDAGraphRunner(enabled=True)
        graph.forward(model, key=(1,), **decode_args)
        graph.forward(model, key=(1,), **decode_args)
        first = graph.forward(model, key=(1,), **decode_args)["logits"].clone()
        slot = appended_slots(kv_cache)[0]
        first_k = kv_cache.k_buffer.flatten(1, 2)[:, slot].clone()
        first_v = kv_cache.v_buffer.flatten(1, 2)[:, slot].clone()

        second = graph.forward(model, key=(1,), **decode_args)["logits"].clone()
        torch.cuda.synchronize()

    assert graph.has_graph((1,))
    torch.testing.assert_close(second, first, rtol=0, atol=0)
    torch.testing.assert_close(
        kv_cache.k_buffer.flatten(1, 2)[:, slot], first_k, rtol=0, atol=0
    )
    torch.testing.assert_close(
        kv_cache.v_buffer.flatten(1, 2)[:, slot], first_v, rtol=0, atol=0
    )

    # Replay the same capture with a different request, then cross a page boundary.
    with op_backend(attention="cuda"), torch.inference_mode():
        prompt = [32, 31, 30]
        req_other = Request("other", prompt)
        assert task_cache.alloc([req_other])[0]
        model(
            torch.tensor(prompt, device=device),
            position_ids=torch.arange(3, device=device),
            kv_cache=bind_cache(task_cache, ws, [req_other], start_pos=0),
        )
        for pos in (3, 4):
            assert task_cache.alloc([req_other], [pos + 1])[0]
            bound = bind_cache(task_cache, ws, [req_other])
            assert bound.page_table.data_ptr() == kv_cache.page_table.data_ptr()
            assert bound.cache_seqlens.data_ptr() == kv_cache.cache_seqlens.data_ptr()
            decode_args["input_ids"].fill_(40 + pos)
            decode_args["position_ids"].fill_(pos)
            decode_args["kv_cache"] = bound
            replayed = graph.forward(model, key=(1,), **decode_args)["logits"].clone()
            eager = model(**decode_args)["logits"]
            torch.testing.assert_close(replayed, eager, rtol=0, atol=0)


@pytest.mark.cuda
@skip_no_attn
def test_run_batch_cuda_matches_torch_greedy(cuda_model):
    """Greedy decode (temperature=0) should produce identical tokens."""
    model, _ = cuda_model
    tokenizer = FakeTokenizer()

    prompts = [[1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15, 16]]

    sched = EngineLoop(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=4,
        max_seq_len=64,
        device="cuda",
        dtype=torch.bfloat16,
    )
    out_torch = sched.run_batch(prompts, max_tokens=5, temperature=0.0)
    sched.stop()

    cache_cuda = BlockPool(
        n_layers=2,
        n_kv_heads=1,
        head_dim=D,
        max_batch_size=4,
        max_seq_len=64,
        device="cuda",
        dtype=torch.bfloat16,
    )
    sched2 = EngineLoop(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=4,
        max_seq_len=64,
        device="cuda",
        dtype=torch.bfloat16,
        cache=cache_cuda,
    )
    with op_backend(attention="cuda"):
        out_cuda = sched2.run_batch(prompts, max_tokens=5, temperature=0.0)
    sched2.stop()

    assert out_torch == out_cuda, f"Torch={out_torch} != CUDA={out_cuda}"


@pytest.mark.cuda
@skip_no_attn
def test_mla_chunk_and_decode_match_dense():
    from astrai.model import AutoRegressiveLM
    from tests.support.models import make_tiny_config

    torch.manual_seed(17)
    cfg = make_tiny_config(
        attn_type="mla",
        hidden_size=128,
        num_attention_heads=2,
        # MLA reconstructs one key and one value per query head, so the paged
        # cache has to be allocated for the query head count.
        num_key_value_heads=2,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        kv_lora_rank=16,
    )
    device = torch.device("cuda")
    model = AutoRegressiveLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    pool = BlockPool(2, 2, 64, 1, 16, device, torch.bfloat16, page_size=4, n_tokens=16)
    manager, workspace = CacheManager(pool), _ws(pool)
    ids = torch.arange(1, 7, device=device)
    pos = torch.arange(6, device=device)
    req_request = Request("request", ids[:5].tolist())
    assert manager.alloc([req_request])[0]
    with torch.inference_mode(), op_backend(attention="torch"):
        dense = model(ids[None])["logits"][0]
    with torch.inference_mode(), op_backend(attention="cuda"):
        chunks = []
        for start, end in ((0, 1), (1, 5)):
            cache = bind_cache(
                manager, workspace, [req_request], start_pos=start, seq_ends=[end]
            )
            chunks.append(
                model(ids[start:end], position_ids=pos[start:end], kv_cache=cache)[
                    "logits"
                ]
            )
        assert manager.alloc([req_request], [6])[0]
        chunks.append(
            model(
                ids[5:],
                position_ids=pos[5:],
                kv_cache=bind_cache(manager, workspace, [req_request]),
            )["logits"]
        )
    torch.testing.assert_close(torch.cat(chunks), dense, rtol=0.035, atol=0.035)


@pytest.mark.cuda
@skip_no_attn
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(("batch", "seq"), [(1, 256), (4, 1024)])
def test_fp8_kv_cache_decode_parity(dtype, batch, seq):
    """FP8 E4M3 paged KV cache decode matches BF16/FP16 reference."""
    torch.manual_seed(0)
    page_size, hq, hkv, d = 16, 16, 4, 128
    pages_per_req = (seq + 1 + page_size - 1) // page_size
    num_pages = batch * pages_per_req

    kc_ref = torch.randn(num_pages, page_size, hkv, d, device="cuda", dtype=dtype) * 0.5
    vc_ref = torch.randn(num_pages, page_size, hkv, d, device="cuda", dtype=dtype) * 0.5
    k_scale = (kc_ref.abs().max().float() / 448.0).item()
    v_scale = (vc_ref.abs().max().float() / 448.0).item()
    kc_fp8 = (kc_ref.float() / k_scale).to(torch.float8_e4m3fn)
    vc_fp8 = (vc_ref.float() / v_scale).to(torch.float8_e4m3fn)

    q = torch.randn(batch, hq, d, device="cuda", dtype=dtype)
    kn = torch.randn(batch, hkv, d, device="cuda", dtype=dtype) * 0.5
    vn = torch.randn(batch, hkv, d, device="cuda", dtype=dtype) * 0.5
    past = torch.full((batch,), seq, device="cuda", dtype=torch.int32)
    pt = torch.arange(num_pages, device="cuda", dtype=torch.int32).reshape(
        batch, pages_per_req
    )

    out_ref = attention_with_kvcache(
        q, kc_ref, vc_ref, kn, vn, past, pt, None, None, False
    )
    out_fp8 = attention_with_kvcache(
        q,
        kc_fp8,
        vc_fp8,
        kn,
        vn,
        past,
        pt,
        None,
        None,
        False,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    cos = cosine_similarity(out_ref, out_fp8)
    assert cos > 0.995


@pytest.mark.cuda
@skip_no_attn
@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_kv_cache_fused_decode_all_head_dims(head_dim, dtype):
    """Fused s_q=1 FP8 decode matches reference and persists exact FP8 bytes across head dims."""
    torch.manual_seed(head_dim)
    batch, seq, page_size, hq, hkv = 2, 137, 16, 16, 4
    pages_per_req = (seq + 1 + page_size - 1) // page_size
    num_pages = batch * pages_per_req

    kc_ref = (
        torch.randn(num_pages, page_size, hkv, head_dim, device="cuda", dtype=dtype)
        * 0.5
    )
    vc_ref = (
        torch.randn(num_pages, page_size, hkv, head_dim, device="cuda", dtype=dtype)
        * 0.5
    )
    k_scale = (kc_ref.abs().max().float() / 448.0).item()
    v_scale = (vc_ref.abs().max().float() / 448.0).item()
    kc_fp8 = (kc_ref.float() / k_scale).to(torch.float8_e4m3fn)
    vc_fp8 = (vc_ref.float() / v_scale).to(torch.float8_e4m3fn)

    q = torch.randn(batch, hq, head_dim, device="cuda", dtype=dtype)
    # Non-contiguous outer token stride exercises strided single-token FP8 staging.
    kn_full = torch.randn(batch, 2, hkv, head_dim, device="cuda", dtype=dtype) * 0.5
    vn_full = torch.randn(batch, 2, hkv, head_dim, device="cuda", dtype=dtype) * 0.5
    kn, vn = kn_full[:, 0], vn_full[:, 0]
    past = torch.full((batch,), seq, device="cuda", dtype=torch.int32)
    pt = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        batch, pages_per_req
    )

    out_ref = attention_with_kvcache(
        q, kc_ref, vc_ref, kn, vn, past, pt, None, None, False
    )
    out_fp8 = attention_with_kvcache(
        q,
        kc_fp8,
        vc_fp8,
        kn,
        vn,
        past,
        pt,
        None,
        None,
        False,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    cos = cosine_similarity(out_ref, out_fp8)
    assert cos > 0.995

    # Verify fused cache persistence matches exact E4M3 quantization for every batch item.
    exp_k = (kn.float() * (1.0 / k_scale)).to(torch.float8_e4m3fn).view(torch.uint8)
    exp_v = (vn.float() * (1.0 / v_scale)).to(torch.float8_e4m3fn).view(torch.uint8)
    for b in range(batch):
        page = pt[b, seq // page_size].item()
        slot = seq % page_size
        assert torch.equal(kc_fp8[page, slot].view(torch.uint8), exp_k[b])
        assert torch.equal(vc_fp8[page, slot].view(torch.uint8), exp_v[b])


@pytest.mark.cuda
@skip_no_attn
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_kv_cache_long_multisplit_and_graph(dtype):
    """Long multi-split FP8 decode is bitwise invariant across CUDA Graph widths and batches."""
    torch.manual_seed(73)
    page_size, hq, hkv, d = 16, 16, 4, 128
    lengths = (1, 64, 2048, 4096)
    pages = max(lengths) // page_size
    kc_raw = torch.randn(pages + 3, page_size, hkv, d, device="cuda", dtype=dtype) * 0.5
    vc_raw = torch.randn(pages + 3, page_size, hkv, d, device="cuda", dtype=dtype) * 0.5
    k_scale = (kc_raw.abs().max().float() / 448.0).item()
    v_scale = (vc_raw.abs().max().float() / 448.0).item()
    kc = (kc_raw.float() / k_scale).to(torch.float8_e4m3fn)
    vc = (vc_raw.float() / v_scale).to(torch.float8_e4m3fn)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32)
    q = torch.randn(1, hq, d, device="cuda", dtype=dtype)
    kn = torch.randn(1, hkv, d, device="cuda", dtype=dtype) * 0.5
    vn = torch.randn_like(kn)
    native = torch.ops.astrai.attention_with_kvcache
    expected = {}

    for batch, width, replay_lengths in [
        (1, (length + page_size - 1) // page_size, [length]) for length in lengths
    ] + [
        (1, pages, lengths),
        (4, pages, lengths),
    ]:
        tables = torch.full((batch, width), pages, device="cuda", dtype=torch.int32)
        tables[:-1, 0] += torch.arange(batch - 1, device="cuda", dtype=torch.int32)
        tables[-1].copy_(table[:width])
        past = torch.zeros(batch, device="cuda", dtype=torch.int32)
        qs, ks, vs = [t.repeat(batch, 1, 1) for t in (q, kn, vn)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = native(
                qs,
                kc,
                vc,
                ks,
                vs,
                past,
                tables,
                None,
                None,
                False,
                0,
                None,
                None,
                None,
                k_scale,
                v_scale,
            )
        for length in replay_lengths:
            past[-1] = length - 1
            graph.replay()
            bits = out[-1].view(torch.int16).clone()
            if length in expected:
                assert torch.equal(bits, expected[length])
            else:
                expected[length] = bits


@pytest.mark.cuda
@skip_no_attn
@pytest.mark.parametrize(("sq", "hq", "hkv"), [(4, 16, 4), (8, 32, 4)])
def test_fp8_kv_cache_multiquery_splitkv(sq, hq, hkv):
    """Multi-query FP8 decode (1-warp & 4-warp PackGQA Split-KV) matches BF16 reference."""
    torch.manual_seed(101 + sq)
    batch, seq, page_size, d = 2, 2048, 16, 128
    pages_per_req = (seq + sq + page_size - 1) // page_size
    num_pages = batch * pages_per_req

    kc_ref = (
        torch.randn(num_pages, page_size, hkv, d, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    vc_ref = (
        torch.randn(num_pages, page_size, hkv, d, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    k_scale = (kc_ref.abs().max().float() / 448.0).item()
    v_scale = (vc_ref.abs().max().float() / 448.0).item()
    kc_fp8 = (kc_ref.float() / k_scale).to(torch.float8_e4m3fn)
    vc_fp8 = (vc_ref.float() / v_scale).to(torch.float8_e4m3fn)

    q = torch.randn(batch, sq, hq, d, device="cuda", dtype=torch.bfloat16)
    kn = torch.randn(batch, sq, hkv, d, device="cuda", dtype=torch.bfloat16) * 0.5
    vn = torch.randn(batch, sq, hkv, d, device="cuda", dtype=torch.bfloat16) * 0.5
    past = torch.full((batch,), seq, device="cuda", dtype=torch.int32)
    pt = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        batch, pages_per_req
    )

    out_ref = attention_with_kvcache(
        q, kc_ref, vc_ref, kn, vn, past, pt, None, None, True
    )
    out_fp8 = attention_with_kvcache(
        q,
        kc_fp8,
        vc_fp8,
        kn,
        vn,
        past,
        pt,
        None,
        None,
        True,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    cos = cosine_similarity(out_ref, out_fp8)
    assert cos > 0.995
