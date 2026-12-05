"""Tests for Attention FP8 (E4M3) paged KV cache decode and prefill."""

import pytest
import torch

from astrai.extension.kernel.attention import attention_with_kvcache
from astrai.extension.runtime.loader import is_available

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
