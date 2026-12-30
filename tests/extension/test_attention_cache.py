import pytest
import torch

from astrai.extension import attention, op_backend
from astrai.extension.attention import native as torch_attention
from astrai.extension.runtime import is_available
from tests.support.capabilities import skip_no_cuda


@pytest.mark.parametrize("regular", [False, True])
@pytest.mark.parametrize("page_size", [3, 4])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_paged_append_crosses_physical_blocks(device, regular, page_size):
    if device == "cuda" and (
        not torch.cuda.is_available() or not is_available("attention")
    ):
        pytest.skip("native CUDA required")
    torch.manual_seed(31)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pq = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
    table = pq([[3, 0, 2], [4, 1, 5]])
    ks, vs = [
        torch.randn(6, page_size, 2, 64, device=device, dtype=dtype) for _ in range(2)
    ]
    oldk, oldv = ks.clone(), vs.clone()
    lengths = [3, 2] if not regular else [3, 3]
    offsets = [0, 3, sum(lengths)]
    q, k, v = [
        torch.randn(sum(lengths), h, 64, device=device, dtype=dtype) for h in (4, 2, 2)
    ]
    qin, kin, vin = (
        tuple(t.reshape(2, 3, *t.shape[1:]) for t in (q, k, v))
        if regular
        else (q, k, v)
    )
    with op_backend(attention="cuda" if device == "cuda" else "torch"):
        out = attention(
            qin,
            kin,
            vin,
            k_cache=ks,
            v_cache=vs,
            cache_seqlens=pq([3, 5]),
            page_table=table,
            cu_seqlens_q=None if regular else pq(offsets),
            is_causal=True,
        ).reshape_as(q)
    for i, (n, past) in enumerate(zip(lengths, [3, 5])):
        a, b = offsets[i : i + 2]
        pos = torch.arange(past + n, device=device)
        slot = table[i, pos // page_size].long() * page_size + pos % page_size
        oldk.view(-1, 2, 64)[slot[past:]] = k[a:b]
        oldv.view(-1, 2, 64)[slot[past:]] = v[a:b]
        keys = oldk.view(-1, 2, 64)[slot].repeat_interleave(2, 1)
        vals = oldv.view(-1, 2, 64)[slot].repeat_interleave(2, 1)
        mask = pos[None, :] <= past + torch.arange(n, device=device)[:, None]
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[a:b].float().transpose(0, 1),
            keys.float().transpose(0, 1),
            vals.float().transpose(0, 1),
            attn_mask=mask,
        ).transpose(0, 1)
        torch.testing.assert_close(out[a:b].float(), ref, rtol=0.03, atol=0.035)
    torch.testing.assert_close(ks, oldk, rtol=0, atol=0)
    torch.testing.assert_close(vs, oldv, rtol=0, atol=0)


@pytest.mark.parametrize("regular", [False, True])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
@torch.inference_mode()
def test_torch_decode_with_spaced_cache_rows(device, regular):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(12)
    dtype = torch.bfloat16 if device == "cuda" else torch.float64
    pages = torch.tensor(
        [[1, 2, -1], [5, 6, -1], [9, 10, -1]], device=device, dtype=torch.int32
    )
    past = torch.full((3,), 4, device=device, dtype=torch.int32)
    # Keep a storage offset, gaps between rows and an invalid unused page.
    kc, vc = [
        torch.randn(13, 3, 2, 16, device=device, dtype=dtype)[1:] for _ in range(2)
    ]
    q, k, v = [torch.randn(3, h, 16, device=device, dtype=dtype) for h in (6, 2, 2)]
    expected_k, expected_v = kc.clone(), vc.clone()
    expected_k[[2, 6, 10], 1] = k
    expected_v[[2, 6, 10], 1] = v
    histories = [
        torch.stack([t[i : i + 2].flatten(0, 1)[:5] for i in (1, 5, 9)])
        .repeat_interleave(3, dim=2)
        .transpose(1, 2)
        .double()
        for t in (expected_k, expected_v)
    ]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.double().unsqueeze(2), *histories
    ).squeeze(2)
    if regular:
        q, k, v = (t.unsqueeze(1) for t in (q, k, v))
    with op_backend(attention="torch"):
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
    assert out.shape == q.shape
    tol = 0.015 if device == "cuda" else 1e-10
    torch.testing.assert_close(
        out.reshape_as(expected).double(), expected, atol=tol, rtol=tol
    )
    torch.testing.assert_close(kc, expected_k, atol=0, rtol=0)
    torch.testing.assert_close(vc, expected_v, atol=0, rtol=0)


@torch.inference_mode()
def test_torch_paged_decode_budgets_whole_page_gather_before_write(monkeypatch):
    # Single-block gather only slices max_len (768 B) and fits in 1024 B.
    kc1 = torch.zeros(2, 16, 1, 16)
    vc1 = torch.zeros_like(kc1)
    q1 = torch.ones(2, 2, 16)
    k1 = v1 = torch.ones(2, 1, 16)
    past1 = torch.tensor([1, 2], dtype=torch.int32)
    pages1 = torch.tensor([[1], [0]], dtype=torch.int32)
    monkeypatch.setattr(torch_attention, "_MAX_BATCHED_PAGED_BYTES", 1024)
    assert (
        torch_attention._try_batched_paged_decode(
            q1, kc1, vc1, k1, v1, past1, pages1, [1, 2], pages1
        )
        is not None
    )

    # Multi-block gather retains complete pages: 1536 B live vs 2048 B gathered.
    kc2 = torch.zeros(4, 4, 1, 16)
    vc2 = torch.zeros_like(kc2)
    q2 = torch.ones(2, 2, 16)
    k2 = v2 = torch.ones(2, 1, 16)
    past2 = torch.tensor([4, 5], dtype=torch.int32)
    pages2 = torch.tensor([[1, 3], [0, 2]], dtype=torch.int32)
    monkeypatch.setattr(torch_attention, "_MAX_BATCHED_PAGED_BYTES", 1792)
    assert (
        torch_attention._try_batched_paged_decode(
            q2, kc2, vc2, k2, v2, past2, pages2, [4, 5], pages2
        )
        is None
    )
    assert not kc2.any() and not vc2.any()


@torch.inference_mode()
def test_torch_decode_preserves_writes_visible_in_request_order():
    # Row 1 overwrites row 0's history after row 0 has consumed it.
    kc = torch.zeros(3, 1, 1, 1)
    vc = torch.tensor([2.0, 0.0, 6.0]).view_as(kc)
    q = k = torch.zeros(2, 1, 1)
    v = torch.tensor([4.0, 10.0]).view_as(q)
    with op_backend(attention="torch"):
        out = attention(
            q,
            k,
            v,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=torch.tensor([1, 1], dtype=torch.int32),
            page_table=torch.tensor([[0, 1], [2, 0]], dtype=torch.int32),
        )
    torch.testing.assert_close(out.flatten(), torch.tensor([3.0, 8.0]))
    torch.testing.assert_close(vc.flatten(), torch.tensor([10.0, 4.0, 6.0]))


@pytest.mark.parametrize("external", [False, True])
@torch.inference_mode()
def test_torch_decode_preserves_query_aliasing_a_later_cache_write(external):
    kc = torch.zeros(4, 1, 1, 1)
    vc = torch.tensor([2.0, 0.0, 6.0, 0.0]).view_as(kc)
    # Both queries read slot 3. It is still zero when row 0 attends.
    last_slot = torch.from_numpy(vc.numpy()[3:]).view(1, 1, 1) if external else vc[3]
    q = last_slot.expand(2, 1, 1)
    k, v = torch.ones_like(q), torch.tensor([4.0, 8.0]).view_as(q)
    with op_backend(attention="torch"):
        out = attention(
            q,
            k,
            v,
            k_cache=kc,
            v_cache=vc,
            cache_seqlens=torch.tensor([1, 1], dtype=torch.int32),
            page_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        )
    torch.testing.assert_close(out[0], torch.full_like(out[0], 3.0))
    torch.testing.assert_close(vc.flatten(), torch.tensor([2.0, 4.0, 6.0, 8.0]))


@pytest.mark.parametrize(
    ("device", "dtype", "page_size", "seqlens", "table"),
    [
        pytest.param("cpu", torch.float32, 1, [1, 1], [[0, 1], [2, 4]], id="cpu-ps1"),
        pytest.param(
            "cuda",
            torch.bfloat16,
            2,
            [1, 2],
            [[0, -1], [1, 4]],
            marks=[pytest.mark.cuda, skip_no_cuda],
            id="cuda-ps2",
        ),
    ],
)
@torch.inference_mode()
def test_torch_decode_validates_last_active_page_before_any_write(
    device, dtype, page_size, seqlens, table
):
    kc, vc = [
        torch.zeros(4, page_size, 1, 4, device=device, dtype=dtype) for _ in range(2)
    ]
    q = torch.ones(2, 1, 4, device=device, dtype=dtype)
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
            cache_seqlens=torch.tensor(seqlens, device=device, dtype=torch.int32),
            page_table=torch.tensor(table, device=device, dtype=torch.int32),
        )
    assert not kc.any() and not vc.any()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
@pytest.mark.parametrize("zero_heads", [False, True])
def test_invalid_cache_shape_is_rejected_before_write(device, zero_heads):
    if device == "cuda" and (
        not torch.cuda.is_available() or not is_available("attention")
    ):
        pytest.skip("native CUDA required")
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    q = torch.randn(1, 2, 2, 64, device=device, dtype=dtype)
    kc = torch.randn(1, 4, 1, 64, device=device, dtype=dtype)
    vc = torch.randn_like(kc)
    before = kc.clone(), vc.clone()
    k_new = q[:, :, :1] if zero_heads else q
    if zero_heads:
        q = q[:, :, :0]
    with op_backend(attention="torch" if device == "cpu" else "cuda"):
        with pytest.raises((ValueError, RuntimeError)):
            attention(
                q,
                k_new,
                k_new,
                k_cache=kc,
                v_cache=vc,
                cache_seqlens=torch.zeros(1, device=device, dtype=torch.int32),
                page_table=torch.zeros(1, 1, device=device, dtype=torch.int32),
            )
    torch.testing.assert_close(kc, before[0])
    torch.testing.assert_close(vc, before[1])


@pytest.mark.cuda
@skip_no_cuda
@pytest.mark.parametrize("past_values", [[0, 0], [3, 5]])
def test_append_kvcache_matches_slot_copy(past_values):
    if not is_available("attention"):
        pytest.skip("native CUDA required")
    from astrai.extension.attention import cuda as attention_cuda

    torch.manual_seed(41)
    device, dtype = "cuda", torch.bfloat16
    page_size = 4
    table = torch.tensor(
        [[3, 0, 2, 7], [4, 1, 5, 6]], dtype=torch.int32, device=device
    )
    kc = torch.randn(8, page_size, 2, 64, device=device, dtype=dtype)
    vc = torch.randn_like(kc)
    lengths = [5, 3]
    offsets = [0, 5, 8]
    k = torch.randn(8, 2, 64, device=device, dtype=dtype)
    v = torch.randn(8, 2, 64, device=device, dtype=dtype)
    past = torch.tensor(past_values, dtype=torch.int32, device=device)
    cu = torch.tensor(offsets, dtype=torch.int32, device=device)
    expected_k, expected_v = kc.clone(), vc.clone()
    for b, n in enumerate(lengths):
        a = offsets[b]
        pos = torch.arange(past_values[b], past_values[b] + n, device=device)
        slot = table[b, pos // page_size].long() * page_size + pos % page_size
        expected_k.view(-1, 2, 64)[slot] = k[a : a + n]
        expected_v.view(-1, 2, 64)[slot] = v[a : a + n]
    attention_cuda.append_kvcache(kc, vc, k, v, past, table, cu)
    torch.cuda.synchronize()
    torch.testing.assert_close(kc, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(vc, expected_v, rtol=0, atol=0)
