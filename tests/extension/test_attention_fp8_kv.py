"""Tests for Attention FP8 (E4M3) paged KV cache decode and prefill."""

import pytest
import torch

from astrai.extension.attention.cuda import attention_with_kvcache
from astrai.extension.runtime import is_available

skip_no_attn = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("attention"),
    reason="CUDA + attention extension required",
)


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
    cos = torch.nn.functional.cosine_similarity(
        out_ref.float().flatten(), out_fp8.float().flatten(), dim=0
    ).item()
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
    cos = torch.nn.functional.cosine_similarity(
        out_ref.float().flatten(), out_fp8.float().flatten(), dim=0
    ).item()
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
    ] + [(1, pages, lengths), (4, pages, lengths)]:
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
    cos = torch.nn.functional.cosine_similarity(
        out_ref.float().flatten(), out_fp8.float().flatten(), dim=0
    ).item()
    assert cos > 0.995
