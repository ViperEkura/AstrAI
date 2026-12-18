"""CUDA quantization and FP8 training-quality verification."""

import pytest
import torch
import torch.nn.functional as F

import astrai.extension.float8.autocast as f8mod
from astrai.extension import quantize, quantize_mxfp8, quantize_scaled
from astrai.extension.gemm import gemm
from tests.support.capabilities import requires_kernel, skip_no_fp8
from tests.support.kernels import cosine_similarity, relative_l2

skip_no_quant = requires_kernel("quantize")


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


skip_no_mx = requires_kernel("gemm", "quantize", min_cc=(12, 0))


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

    out = gemm(xq, wq, a_scale=xs, b_scale=ws, bias=bias)
    ref = (_dequant_mx(xq, xs) @ _dequant_mx(wq, ws).T + bias.float()).to(
        torch.bfloat16
    )
    cos = cosine_similarity(out, ref)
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
    out_bf16 = gemm(a, b, bias=bias)
    rel = (out_bf16.float() - ref.float()).abs().max().item() / (
        ref.float().abs().max().item() + 1e-6
    )
    assert rel < 0.02

    aq, as_ = quantize_mxfp8(a)
    bq, bs_ = quantize_mxfp8(b)
    out_mx = gemm(aq, bq, a_scale=as_, b_scale=bs_, bias=bias)
    cos = cosine_similarity(out_mx, ref)
    assert cos > 0.99


DEV = "cuda"


@pytest.fixture(autouse=True)
def _clean_fp8_state():
    f8mod.fp8_reset()
    yield
    f8mod.fp8_reset()


def _operands(seed=1, n=1536, k=1536, m=2048, x_scale=0.5):
    torch.manual_seed(seed)
    w = (torch.randn(n, k, device=DEV, dtype=torch.bfloat16) * 0.02).requires_grad_()
    x = (torch.randn(m, k, device=DEV, dtype=torch.bfloat16) * x_scale).requires_grad_()
    return x, w


def _fwd_bwd(x, w, fp8):
    # Fresh leaves: clones of a leaf are non-leaves and keep no .grad.
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    if fp8:
        with f8mod.fp8_autocast(enabled=True):
            out = F.linear(x, w)
    else:
        out = F.linear(x, w)
    out.float().pow(2).sum().backward()
    return out.detach(), x.grad.clone(), w.grad.clone()


@pytest.mark.cuda
@skip_no_fp8
def test_single_step_output_parity():
    """One fp8 step on production-shape operands keeps the output close to
    bf16: relative Frobenius error and cosine within the measured envelope
    (the e4m3 cast accumulates ~4% over a K=1536 contraction)."""
    x, w = _operands()
    ref, _, _ = _fwd_bwd(x, w, fp8=False)
    got, _, _ = _fwd_bwd(x, w, fp8=True)

    rel = relative_l2(got, ref)
    cos = cosine_similarity(ref, got)
    assert rel < 8e-2, f"single-step relative error {rel:.4f} exceeds the envelope"
    assert cos > 0.995, f"single-step cosine {cos:.5f} below the envelope"


@pytest.mark.cuda
@skip_no_fp8
def test_single_step_gradients_parity():
    """dX and dW keep their direction and scale: cosine > 0.99, norm ratio
    within +-5% (the e5m2 backward format is coarser than e4m3, so this is
    deliberately looser than an elementwise comparison but still catches a
    broken quantize, a lost scale or a swapped operand)."""
    x, w = _operands()
    _, gx_ref, gw_ref = _fwd_bwd(x, w, fp8=False)
    _, gx, gw = _fwd_bwd(x, w, fp8=True)

    for name, a, b in (("grad_x", gx, gx_ref), ("grad_w", gw, gw_ref)):
        assert torch.isfinite(a.float()).all(), f"{name} non-finite"
        cos = cosine_similarity(a, b)
        ratio = (a.float().norm() / b.float().norm()).item()
        assert cos > 0.99, f"{name} cosine {cos:.5f} below the envelope"
        assert 0.95 < ratio < 1.05, f"{name} norm ratio {ratio:.4f} drifted"


@pytest.mark.cuda
@skip_no_fp8
def test_training_smoke_no_divergence():
    """A 30-step AdamW trajectory on a 3-layer MLP must learn under fp8 and
    stay in the same basin as bf16 — the disaster detector (NaN, collapse,
    or a scale blow-up), not a trajectory-equality check: quantization noise
    is legitimately amplified by the optimizer over 30 steps."""
    steps = 30

    def run(fp8):
        torch.manual_seed(0)
        layers = [
            torch.nn.Linear(512, 1024, bias=False, device=DEV, dtype=torch.bfloat16),
            torch.nn.Linear(1024, 1024, bias=False, device=DEV, dtype=torch.bfloat16),
            torch.nn.Linear(1024, 512, bias=False, device=DEV, dtype=torch.bfloat16),
        ]
        torch.manual_seed(100)
        x = torch.randn(64, 512, device=DEV, dtype=torch.bfloat16)
        torch.manual_seed(200)
        target = x @ (torch.randn(512, 512, device=DEV, dtype=torch.bfloat16) * 0.1)
        opt = torch.optim.AdamW(
            [p for layer in layers for p in layer.parameters()], lr=3e-3
        )

        def forward(inp):
            h = F.gelu(F.linear(inp, layers[0].weight))
            h = F.gelu(F.linear(h, layers[1].weight))
            return F.linear(h, layers[2].weight)

        losses = []
        for _ in range(steps):
            if fp8:
                with f8mod.fp8_autocast(enabled=True):
                    out = forward(x)
            else:
                out = forward(x)
            loss = F.mse_loss(out.float(), target.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return losses

    bf16 = run(False)
    fp8 = run(True)

    assert all(map(torch.isfinite, torch.tensor(fp8))), "fp8 loss went non-finite"
    assert fp8[-1] < 0.1 * fp8[0], f"fp8 did not learn: {fp8[0]:.3f} -> {fp8[-1]:.3f}"
    ratio = fp8[-1] / bf16[-1]
    assert 0.5 < ratio < 2.0, (
        f"fp8 diverged from the bf16 basin: {fp8[-1]:.4f} vs {bf16[-1]:.4f}"
    )
