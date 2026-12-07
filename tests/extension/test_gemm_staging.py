"""The two staging paths must agree: cp.async is the TMA twin's fallback.

``gemm/launcher/gemm_launch.cuh`` falls back to the cp.async policy whenever a
descriptor cannot be encoded, so the TMA arm can be dead on a whole box without
any caller noticing. That is exactly what happened: the descriptor rode a bare
``CUtensorMap`` kernel parameter, which is only 8B aligned, so it landed behind
``GemmParams`` off the 64B boundary ``cp.async.bulk.tensor`` requires and every
TMA issue died with ``cudaErrorMisalignedAddress`` — while nothing compared the
two stagings. Pinning the equivalence keeps that arm honest.
"""

import pytest
import torch

from astrai.extension.kernel.gemm import gemm, set_staging
from astrai.extension.runtime.loader import is_available

skip_no_gemm = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("gemm"),
    reason="CUDA gemm extension required",
)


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
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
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
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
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
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.flatten(), dim=0
    ).item()
    assert cos > 0.9999
