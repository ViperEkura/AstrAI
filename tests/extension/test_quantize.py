"""Focused unit tests for stateless quantize and quantize_scaled CUDA kernels."""

import pytest
import torch

from astrai.extension import quantize, quantize_scaled
from astrai.extension.runtime.loader import is_available

skip_no_quant = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("quantize"),
    reason="CUDA + quantize extension required",
)


@pytest.mark.cuda
@skip_no_quant
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("shape", [(32, 64), (19, 37)])
def test_quantize_scalar_and_transpose(dtype, shape):
    """quantize matches reference for both row-major and transposed FP8 outputs."""
    torch.manual_seed(0)
    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    inv_scale = torch.tensor(2.0, device="cuda", dtype=torch.float32)

    q, qt, amax = quantize(x, inv_scale, dtype=dtype, tdtype=dtype)
    assert amax is None
    ref = (x.float() * 2.0).to(dtype)
    assert torch.equal(q, ref)
    assert torch.equal(qt, ref.t().contiguous())


@pytest.mark.cuda
@skip_no_quant
@pytest.mark.parametrize("mode", ["row", "col"])
def test_quantize_per_axis_scale(mode):
    """quantize supports per-row [M, 1] and per-col [N] inv_scale tensors."""
    torch.manual_seed(1)
    m, n = 24, 48
    x = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    inv_scale = (
        torch.rand(m, 1, device="cuda", dtype=torch.float32) + 0.5
        if mode == "row"
        else torch.rand(n, device="cuda", dtype=torch.float32) + 0.5
    )
    q, _, _ = quantize(x, inv_scale, dtype=torch.float8_e4m3fn)
    ref = (x.float() * inv_scale).to(torch.float8_e4m3fn)
    assert torch.equal(q, ref)


@pytest.mark.cuda
@skip_no_quant
@pytest.mark.parametrize("margin", [0, 2])
def test_quantize_scaled_folds_amax_and_publishes_next_scale(margin):
    """quantize_scaled records amax into ring_state and publishes next_scale/recip."""
    torch.manual_seed(2)
    hist_len = 4
    ring = torch.zeros(hist_len + 38, device="cuda", dtype=torch.float32)
    inv_scale = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    next_scale = ring[hist_len + 36]
    next_inv = ring[hist_len + 37]

    x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16) * 1.5
    q, qt, amax = quantize_scaled(
        x,
        inv_scale,
        ring,
        hist_len=hist_len,
        hist_idx=0,
        dtype=torch.float8_e4m3fn,
        tdtype=torch.float8_e5m2,
        margin=margin,
        next_scale=next_scale,
        next_inv_scale=next_inv,
    )
    expected_amax = x.abs().amax().float()
    expected_scale = expected_amax / 448.0 / (2.0**margin)
    torch.testing.assert_close(amax.squeeze(), expected_amax, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(next_scale, expected_scale, rtol=1e-4, atol=1e-4)
    assert torch.equal(next_inv, torch.reciprocal(next_scale))
    assert q.dtype == torch.float8_e4m3fn and qt.dtype == torch.float8_e5m2
