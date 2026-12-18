"""CUDA GEMM verification: staging paths and quantized W8A16/W8A8/W16A16 kernels."""

import pytest
import torch
import torch.nn.functional as F

from astrai.extension import plan, quantize
from astrai.extension.gemm import gemm, set_staging
from tests.support.capabilities import requires_kernel, skip_no_kernel
from tests.support.kernels import cosine_similarity

skip_no_gemm = requires_kernel("gemm")


@pytest.fixture
def staging():
    """Restore the session defaults (conftest pins tma/mx on) after each case."""
    try:
        yield set_staging
    finally:
        set_staging(tma=True, mx=True)


def _run(a, b, tma: bool):
    set_staging(tma=tma)
    out = gemm(a, b)
    torch.cuda.synchronize()
    return out


@skip_no_gemm
@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(64, 64, 64), (128, 128, 256), (37, 53, 96)])
def test_bf16_staging_paths_agree(staging, shape):
    """1-/2-byte congruous operands: TMA and cp.async stage the same GEMM."""
    torch.manual_seed(0)
    m, n, k = shape
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    ref = a.float() @ b.float().T

    async_out = _run(a, b, tma=False)
    tma_out = _run(a, b, tma=True)
    for out in (async_out, tma_out):
        cos = cosine_similarity(out, ref)
        assert cos > 0.9999


@skip_no_gemm
@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(64, 64, 64), (128, 256, 128)])
def test_fp8_staging_paths_agree(staging, shape):
    """A 1-byte pair stages with SWIZZLE_64B, so its box spans change too."""
    torch.manual_seed(1)
    m, n, k = shape
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    ref = a.float() @ b.float().T

    async_out = _run(a, b, tma=False)
    tma_out = _run(a, b, tma=True)
    for out in (async_out, tma_out):
        cos = cosine_similarity(out, ref)
        assert cos > 0.999


@skip_no_gemm
@pytest.mark.cuda
def test_staging_fallback_still_describes_odd_bases(staging):
    """A misaligned operand base must fall back rather than launch a broken map."""
    torch.manual_seed(2)
    m, n, k = 64, 64, 128
    base = torch.randn(m, k + 1, device="cuda", dtype=torch.bfloat16)
    a = base[:, 1:]  # ld = k + 1 keeps the rows contiguous but the contract odd
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    ref = a.float() @ b.float().T

    set_staging(tma=True)
    out = gemm(a, b)
    torch.cuda.synchronize()
    cos = cosine_similarity(out, ref)
    assert cos > 0.9999


ATOL, RTOL = 0.25, 0.02


class TestQuantGemmCPUValidation:
    def test_cpu_rejected(self):
        x = torch.randn(8, 16).to(torch.bfloat16)
        w8 = torch.zeros(8, 16, dtype=torch.int8)
        s = torch.ones(8)
        with pytest.raises(RuntimeError, match="CUDA"):
            gemm(x, w8, b_scale=s)


def _rand(m, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, k, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    return x, w


def _quant_rows(x):
    rows = x.detach().float().reshape(-1, x.shape[-1])
    scale = rows.abs().amax(dim=-1).clamp_min(1e-12) / 127.0
    out, _, _ = quantize(x, scale.reciprocal().reshape(-1, 1), dtype=torch.int8)
    return out, scale


def _quant_weight(w):
    w8, ws = _quant_rows(w)
    w_ref = (w8.float() * ws.unsqueeze(1)).to(torch.bfloat16)
    return w8, ws, w_ref


@pytest.mark.cuda
@skip_no_kernel
@pytest.mark.parametrize(("m", "n", "k"), [(64, 64, 64), (256, 384, 512), (17, 9, 33)])
class TestQuantGemm:
    def test_w16a16_layouts(self, m, n, k):
        x, w = _rand(m, n, k)
        ref = F.linear(x, w).float()
        base = gemm(x, w)
        torch.testing.assert_close(base.float(), ref, atol=ATOL, rtol=RTOL)
        # crosswise activation storage [K][M] (trans_a)
        assert torch.allclose(
            gemm(x.t().contiguous().t(), w).float(), base.float(), atol=ATOL, rtol=RTOL
        )
        # transposed-view zero copy: w.t() storage [K][N], trans_b=False
        out_t = gemm(x, w.t(), trans_b=False)
        torch.testing.assert_close(out_t.float(), ref, atol=ATOL, rtol=RTOL)
        # crosswise weight storage [K][N] (trans_b=False, contiguous)
        out_c = gemm(x, w.t().contiguous(), trans_b=False)
        torch.testing.assert_close(out_c.float(), ref, atol=ATOL, rtol=RTOL)

    @pytest.mark.parametrize("per_tensor", [False, True])
    def test_w8a16(self, m, n, k, per_tensor):
        x, w = _rand(m, n, k)
        w8, ws, _ = _quant_weight(w)
        if per_tensor:
            ws = (w.float().abs().amax() / 127.0).reshape(1)
        w_ref = (w8.float() * ws.reshape(-1, 1)).to(torch.bfloat16)
        out = gemm(x, w8, b_scale=ws)
        torch.testing.assert_close(
            out.float(), F.linear(x, w_ref).float(), atol=ATOL, rtol=RTOL
        )

    @pytest.mark.parametrize("per_tensor", [False, True])
    def test_w8a8(self, m, n, k, per_tensor):
        x, w = _rand(m, n, k)
        w8, ws, w_ref = _quant_weight(w)
        if per_tensor:
            xs = (x.float().abs().amax() / 127.0).reshape(1)
            x8, _, _ = quantize(x, xs.reciprocal(), dtype=torch.int8)
        else:
            x8, xs = _quant_rows(x)
        x_ref = (x8.float() * xs.reshape(-1, 1)).to(torch.bfloat16)
        out = gemm(x8, w8, a_scale=xs, b_scale=ws)
        torch.testing.assert_close(
            out.float(), F.linear(x_ref, w_ref).float(), atol=ATOL, rtol=RTOL
        )

    def test_bias_fusion(self, m, n, k):
        x, w = _rand(m, n, k)
        w8, ws, w_ref = _quant_weight(w)
        bias = torch.randn(n, device="cuda").to(torch.bfloat16)
        fused = gemm(x, w8, b_scale=ws, bias=bias)
        ref = F.linear(x, w_ref).float() + bias.float()
        torch.testing.assert_close(fused.float(), ref, atol=ATOL, rtol=RTOL)

    def test_batched_broadcast(self, m, n, k):
        x, w = _rand(m, n, k)
        w8, ws, w_ref = _quant_weight(w)
        xb = x.unsqueeze(0).expand(3, -1, -1)
        out = gemm(xb, w8, b_scale=ws)
        assert out.shape == (3, m, n)
        ref = F.linear(x, w_ref)
        for b in range(3):
            torch.testing.assert_close(
                out[b].float(), ref.float(), atol=ATOL, rtol=RTOL
            )


@pytest.mark.cuda
@skip_no_kernel
@pytest.mark.parametrize(
    ("trans_a", "trans_b"), [(False, True), (True, True), (False, False), (True, False)]
)
@pytest.mark.parametrize("k", [127, 128, 129])
def test_w8a8_k128_swizzle_and_tail(trans_a, trans_b, k):
    m, n = 65, 129
    x = torch.randint(-128, 128, (m, k), device="cuda", dtype=torch.int8)
    w = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8)
    xs = torch.ones(m, device="cuda")
    ws = torch.ones(n, device="cuda")
    a = x.T.contiguous() if trans_a else x
    b = w if trans_b else w.T.contiguous()
    with plan.override(planner="hybrid", rows="0 0 0 0 2 -1 2 2 0 128"):
        selected = plan.probe(m, n, k, torch.int8, torch.int8, trans_a, trans_b)
        assert (selected.source, selected.k_tile) == ("override", 128)
        out = gemm(a, b, a_scale=xs, b_scale=ws, trans_a=trans_a, trans_b=trans_b)
    ref = ((x.float() @ w.float().T) * xs[:, None] * ws[None, :]).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.cuda
@skip_no_kernel
class TestQuantGemmValidation:
    def test_unsupported_dtype_pair_rejected(self):
        x = torch.randn(8, 8, device="cuda", dtype=torch.float16)
        w = torch.randn(8, 8, device="cuda", dtype=torch.float16)
        # The dispatch switch's default arm is the single validator; its
        # message names the unsupported pair and the supported set.
        with pytest.raises(RuntimeError, match="unsupported operand dtype pair"):
            gemm(x, w)

    def test_int8_without_scale_rejected(self):
        x8 = torch.zeros(8, 8, device="cuda", dtype=torch.int8)
        w8 = torch.zeros(8, 8, device="cuda", dtype=torch.int8)
        s = torch.ones(8, device="cuda")
        with pytest.raises(RuntimeError, match="a_scale is required"):
            gemm(x8, w8, b_scale=s)

    def test_bf16_with_scale_rejected(self):
        x = torch.randn(8, 8, device="cuda").to(torch.bfloat16)
        w = torch.randn(8, 8, device="cuda").to(torch.bfloat16)
        s = torch.ones(8, device="cuda")
        with pytest.raises(RuntimeError, match="bf16 operand"):
            gemm(x, w, b_scale=s)

    def test_scale_extent_rejected(self):
        x = torch.randn(8, 16, device="cuda").to(torch.bfloat16)
        w8 = torch.zeros(8, 16, device="cuda", dtype=torch.int8)
        bad = torch.ones(7, device="cuda")  # n=8
        with pytest.raises(RuntimeError, match="b_scale"):
            gemm(x, w8, b_scale=bad)

    def test_scale_dtype_rejected(self):
        x = torch.randn(8, 16, device="cuda").to(torch.bfloat16)
        w8 = torch.zeros(8, 16, device="cuda", dtype=torch.int8)
        bad = torch.ones(8, device="cuda", dtype=torch.float16)
        with pytest.raises(RuntimeError, match="float32"):
            gemm(x, w8, b_scale=bad)

    def test_rank_rejected_before_shape_access(self):
        x = torch.ones(8, device="cuda", dtype=torch.bfloat16)
        w = torch.ones(8, 8, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="2D or 3D"):
            gemm(x, w)

    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
    def test_scale_and_bias_must_share_operand_device(self):
        x = torch.ones(8, 8, device="cuda:0", dtype=torch.bfloat16)
        w8 = torch.ones(8, 8, device="cuda:0", dtype=torch.int8)
        other_scale = torch.ones(8, device="cuda:1")
        with pytest.raises(RuntimeError, match="same device"):
            gemm(x, w8, b_scale=other_scale)

        w = torch.ones(8, 8, device="cuda:0", dtype=torch.bfloat16)
        other_bias = torch.ones(8, device="cuda:1", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="same device"):
            gemm(x, w, bias=other_bias)


@pytest.mark.cuda
@skip_no_kernel
class TestQuantGemmPositiveGeometry:
    """Reject zero dimensions before allocation or planner selection."""

    @pytest.mark.parametrize("mode", ["hybrid", "table", "heuristic", "model"])
    @pytest.mark.parametrize("shape", [(0, 64, 32), (8, 0, 32), (8, 64, 0)])
    @pytest.mark.parametrize("batched", [False, True])
    def test_zero_dimension_rejected(self, mode, shape, batched):
        m, n, k = shape
        prefix = (3,) if batched else ()
        a = torch.empty((*prefix, m, k), device="cuda", dtype=torch.bfloat16)
        b = torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
        with plan.override(planner=mode, table_off=True):
            with pytest.raises(
                RuntimeError, match="M, N and K must be greater than zero"
            ):
                gemm(a, b)

    def test_zero_k_with_bias_rejected(self):
        a = torch.empty((4, 0), device="cuda", dtype=torch.bfloat16)
        b = torch.empty((5, 0), device="cuda", dtype=torch.bfloat16)
        bias = torch.arange(5, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="M, N and K must be greater than zero"):
            gemm(a, b, bias=bias)


@pytest.mark.cuda
@skip_no_gemm
def test_bf16_gemm_consistent_split_k_batch_invariant():
    torch.manual_seed(0)
    for n, k in ((2048, 2048), (2048, 5504)):
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(128, k, device="cuda", dtype=torch.bfloat16)
        ref = gemm(x, w, split_k=-1)
        for m in (1, 4, 16):
            out = gemm(x[:m].contiguous(), w, split_k=-1)
            torch.testing.assert_close(out, ref[:m], atol=0.0, rtol=0.0)
