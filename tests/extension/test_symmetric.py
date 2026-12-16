"""Symmetric rank-k (SYRK) contracts, layout handling, and fallback behavior."""

import pytest
import torch

from astrai.extension import ExplicitSelectionError, op_backend, set_op
from astrai.extension.newton_schulz import is_available, syrk_out

CUDA_AVAILABLE = torch.cuda.is_available() and is_available()


@pytest.mark.parametrize("alpha,beta", [(1.0, 0.0), (-0.3, 0.7), (0.0, -0.5)])
def test_arbitrary_cpu_geometry_and_independent_addend(alpha, beta):
    x = torch.randn((7, 13), dtype=torch.float64)
    output = torch.empty((7, 7), dtype=x.dtype)
    addend = torch.randn_like(output)
    addend = (addend + addend.T) / 2
    syrk_out(x, output, alpha=alpha, beta=beta, addend=addend)
    expected = alpha * (x @ x.T) + beta * addend
    torch.testing.assert_close(output, expected)


def test_invalid_contracts_and_strict_cuda_selection():
    x = torch.randn(7, 13)
    output = torch.empty(7, 7)
    with pytest.raises(ValueError, match="addend"):
        syrk_out(x, output, beta=1)
    with pytest.raises(ValueError, match="finite"):
        syrk_out(x, output, alpha=float("nan"))
    with pytest.raises(ValueError, match="alias"):
        sq = torch.eye(7)
        syrk_out(sq, sq)
    with pytest.raises(ExplicitSelectionError):
        syrk_out(x, output, backend="cuda")
    with op_backend(syrk="torch"):
        syrk_out(x, output)
    torch.testing.assert_close(output, x @ x.T)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.skipif(
                    not CUDA_AVAILABLE, reason="SYRK CUDA extension unavailable"
                ),
            ],
        ),
    ],
)
def test_zero_beta_does_not_read_addend(device):
    x = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
    x.div_(x.norm())
    output = torch.empty(64, 64, device=device, dtype=x.dtype)
    addend = torch.full_like(output, float("nan"))
    syrk_out(
        x,
        output,
        addend=addend,
        beta=0,
        backend="cuda" if device == "cuda" else "torch",
    )
    torch.testing.assert_close(output, x @ x.T, atol=0.0001, rtol=0.02)


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="SYRK CUDA extension unavailable")
@pytest.mark.parametrize("input_layout", ["row", "column"])
@pytest.mark.parametrize("addend_layout", ["row", "column"])
def test_syrk_nonproduction_geometry_and_graph(input_layout, addend_layout):
    torch.manual_seed(29)
    x = torch.randn(
        (192, 320) if input_layout == "row" else (320, 192),
        device="cuda",
        dtype=torch.bfloat16,
    )
    if input_layout == "column":
        x = x.T
    x.div_(x.norm())
    output = torch.empty((192, 192), device=x.device, dtype=x.dtype)
    addend = torch.randn((192, 192), device=x.device, dtype=x.dtype)
    addend = (addend + addend.T) / 2
    addend.div_(addend.norm())
    if addend_layout == "column":
        addend = addend.T
    alpha, beta = -0.7, 0.3
    expected = torch.addmm(addend, x, x.T, alpha=alpha, beta=beta)

    syrk_out(x, output, alpha=alpha, beta=beta, addend=addend, backend="cuda")
    torch.testing.assert_close(output, expected, atol=0.0001, rtol=0.02)
    assert torch.equal(output, output.T)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        syrk_out(x, output, alpha=alpha, beta=beta, addend=addend, backend="cuda")
    output.zero_()
    graph.replay()
    torch.testing.assert_close(output, expected, atol=0.0001, rtol=0.02)


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="SYRK CUDA extension unavailable")
def test_unaligned_and_nondense_fallback_and_op_controls():
    storage = torch.randn(64 * 128 + 1, device="cuda", dtype=torch.bfloat16)
    x = storage[1:].view(64, 128)
    output = torch.empty(64, 64, device=x.device, dtype=x.dtype)
    syrk_out(x, output)
    assert torch.equal(output, x @ x.T)
    with pytest.raises(ExplicitSelectionError):
        syrk_out(x, output, backend="cuda")

    sliced = torch.randn(192, 640, device=x.device, dtype=x.dtype)[:, ::2]
    gram = torch.empty(192, 192, device=x.device, dtype=x.dtype)
    syrk_out(sliced, gram)
    assert torch.equal(gram, sliced @ sliced.T)
    with pytest.raises(ExplicitSelectionError):
        syrk_out(sliced, gram, backend="cuda")

    aligned = torch.randn(192, 320, device=x.device, dtype=x.dtype)
    with op_backend(syrk="torch"):
        syrk_out(aligned, gram)
    assert torch.equal(gram, aligned @ aligned.T)

    set_op("syrk", "torch")
    try:
        syrk_out(aligned, gram)
        assert torch.equal(gram, aligned @ aligned.T)
    finally:
        set_op("syrk")
