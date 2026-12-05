"""Tests for SM120 native MXFP8 block-scaled quantize + GEMM and Split-K GEMM."""

import pytest
import torch

from astrai.extension import quantize_mxfp8
from astrai.extension.kernel.gemm import quant_gemm
from astrai.extension.runtime.loader import is_available

skip_no_mx = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 12
    or not is_available("gemm")
    or not is_available("quantize"),
    reason="SM120+ CUDA + gemm/quantize extensions required",
)


def _dequant_mx(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    qf = q.float().reshape(*q.shape[:-1], -1, 32)
    sf = torch.pow(2.0, s.float() - 127.0).unsqueeze(-1)
    return (qf * sf).reshape(q.shape)


@pytest.mark.cuda
@skip_no_mx
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("shape", [(16, 16, 32), (37, 53, 96), (256, 512, 1024)])
def test_mxfp8_quantize_and_gemm_parity(dtype, shape):
    """MXFP8 quantize + GEMM matches exact dequantized FP32 reference even with outliers."""
    torch.manual_seed(42)
    m, n, k = shape
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    x[:, :32] *= 100.0
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

    xq, xs = quantize_mxfp8(x, dtype=dtype)
    wq, ws = quantize_mxfp8(w, dtype=dtype)
    assert xs.dtype == torch.uint8 and xs.shape == (m, k // 32)
    assert ws.dtype == torch.uint8 and ws.shape == (n, k // 32)

    out = quant_gemm(xq, wq, a_scale=xs, b_scale=ws, bias=bias)
    ref = (_dequant_mx(xq, xs) @ _dequant_mx(wq, ws).T + bias.float()).to(
        torch.bfloat16
    )
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.9999


@pytest.mark.cuda
@skip_no_mx
@pytest.mark.parametrize("shape", [(1, 4096, 4096), (8, 4096, 4096), (8, 2048, 8192)])
def test_split_k_small_m_bf16_and_mxfp8(shape):
    """Split-K small-M Decode GEMM matches reference for both BF16 and MXFP8."""
    torch.manual_seed(7)
    m, n, k = shape
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

    ref = (a.float() @ b.float().T + bias.float()).to(torch.bfloat16)
    out_bf16 = quant_gemm(a, b, bias=bias)
    rel = (out_bf16.float() - ref.float()).abs().max().item() / (
        ref.float().abs().max().item() + 1e-6
    )
    assert rel < 0.02

    aq, as_ = quantize_mxfp8(a)
    bq, bs_ = quantize_mxfp8(b)
    out_mx = quant_gemm(aq, bq, a_scale=as_, b_scale=bs_, bias=bias)
    cos = torch.nn.functional.cosine_similarity(
        out_mx.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.99
