"""Validation and stride-handling tests for the native GEMM extension."""

import pytest
import torch

from astrai.extension.gemm import gemm
from astrai.extension.runtime import is_available

skip_no_gemm = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_available("gemm")),
    reason="CUDA GEMM extension unavailable",
)


@pytest.mark.cuda
@skip_no_gemm
def test_gemm_broadcast_expanded_view_matches_matmul():
    base = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    a = base.expand(32, 128)  # stride(-2) == 0 broadcast view
    b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    out = gemm(a, b, trans_a=False, trans_b=True)
    ref = a @ b.t()
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.cuda
@skip_no_gemm
def test_gemm_negative_batch_stride_view_matches_matmul():
    a = torch.randn(4, 32, 128, device="cuda", dtype=torch.bfloat16).flip(0)
    b = torch.randn(4, 64, 128, device="cuda", dtype=torch.bfloat16)
    out = gemm(a, b, trans_a=False, trans_b=True)
    ref = torch.bmm(a, b.transpose(-1, -2))
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.cuda
@skip_no_gemm
def test_gemm_empty_bias_rejected():
    a = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    empty_bias = torch.empty(0, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="bias"):
        gemm(a, b, bias=empty_bias)


@pytest.mark.cuda
@skip_no_gemm
def test_gemm_quant_scale_rejects_misshaped_2d_with_matching_numel():
    a = torch.randint(-10, 10, (16, 64), device="cuda", dtype=torch.int8)
    b = torch.randint(-10, 10, (32, 64), device="cuda", dtype=torch.int8)
    bad_a_scale = torch.ones((2, 8), device="cuda", dtype=torch.float32)
    b_scale = torch.ones((32,), device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="a_scale"):
        gemm(a, b, a_scale=bad_a_scale, b_scale=b_scale)


@pytest.mark.cuda
@skip_no_gemm
def test_gemm_mxfp8_rejects_one_sided_uint8_scale():
    a = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    b = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    a_scale = torch.ones((32,), device="cuda", dtype=torch.float32)
    b_scale = torch.full((32, 2), 127, device="cuda", dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="MXFP8 requires both"):
        gemm(a, b, a_scale=a_scale, b_scale=b_scale)
