"""CPU contract and dispatch tests for cross_entropy, newton_schulz, gdn_step, gemm, and syrk."""

import pytest
import torch

from astrai.extension import ExplicitSelectionError, op_backend, set_op
from astrai.extension.cross_entropy import linear_cross_entropy, linear_logprobs
from astrai.extension.gated_deltanet import gdn_step, gdn_step_dispatcher
from astrai.extension.gated_deltanet import step as backend
from astrai.extension.gemm.autotune import GemmAutotuner
from astrai.extension.newton_schulz import is_available, newton_schulz, syrk_out


def test_cpu_rejected():
    with pytest.raises(ValueError, match="CUDA"):
        linear_cross_entropy(
            torch.ones(2, 3), torch.ones(4, 3), torch.zeros(2, dtype=torch.long)
        )


def test_linear_logprobs_validation():
    with pytest.raises(ValueError, match="CUDA"):
        linear_logprobs(
            torch.ones(2, 3), torch.ones(4, 3), torch.zeros(2, dtype=torch.long)
        )
    for bad_temp in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="temperature"):
            linear_logprobs(
                torch.ones(2, 3),
                torch.ones(4, 3),
                torch.zeros(2, dtype=torch.long),
                temperature=bad_temp,
            )


_NS_COEFFICIENTS = (3.4445, -4.775, 2.0315)


def test_auto_backend_uses_torch_path_for_cpu_tensors():
    torch.manual_seed(151)
    source = torch.randn((32, 64), device="cpu", dtype=torch.bfloat16)
    actual = newton_schulz(source.clone(), _NS_COEFFICIENTS, 3, backend="auto")
    expected = newton_schulz(source.clone(), _NS_COEFFICIENTS, 3, backend="torch")
    assert actual.device.type == "cpu"
    assert torch.equal(actual, expected)


def _gdn_step_inputs(shape, dtype=torch.float32, device="cuda", seed=0):
    batch, heads, key_dim, value_dim = shape
    torch.manual_seed(seed)
    q = torch.randn(batch, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn(batch, heads, key_dim, device=device, dtype=dtype)
    v = torch.randn(batch, heads, value_dim, device=device, dtype=dtype)
    g = -torch.rand(batch, heads, device=device)
    beta = torch.rand(batch, heads, device=device)
    state = torch.randn(batch, heads, key_dim, value_dim, device=device)
    return q, k, v, g, beta, state


def test_cpu_selects_the_reference():
    q, k, v, g, beta, state = _gdn_step_inputs((1, 2, 8, 8), device="cpu")
    selected = gdn_step_dispatcher.select(q, k, v, g, beta, state)
    assert selected is backend._torch_step


def test_cuda_cannot_be_forced_on_the_cpu_path():
    q, k, v, g, beta, state = _gdn_step_inputs((1, 2, 8, 8), device="cpu")
    with pytest.raises(ExplicitSelectionError), op_backend(gdn="cuda"):
        gdn_step(q, k, v, g, beta, state)


def test_the_state_must_be_float32():
    q, k, v, g, beta, state = _gdn_step_inputs(
        (1, 2, 8, 8), dtype=torch.bfloat16, device="cpu"
    )
    with pytest.raises(ValueError, match="float32"):
        gdn_step(q, k, v, g, beta, state.bfloat16())


def test_the_step_takes_single_tokens():
    q, k, v, g, beta, state = _gdn_step_inputs((1, 2, 8, 8), device="cpu")
    with pytest.raises(ValueError, match=r"\[B, H, D\]"):
        gdn_step(q[:, :, None], k[:, :, None], v[:, :, None], g, beta, state)


def test_candidates_unpacks_twelve_field_tile_vocabulary():
    """Regression for #162: tile_vocabulary() yields 12-field Tile tuples."""
    tuner = GemmAutotuner(max_shapes=4, trigger=1)
    tuner._facts = {"smem_max": 100_000}
    tuner._perf_of = {("torch.bfloat16", "torch.bfloat16"): 0}
    # 12 fields matching gemm/plan.py::Tile:
    # (crosswise, ba, bb, cta, k_stages, k_tile, bm, bn, wm, wn, threads, smem)
    tuner._vocab = [
        (0, 2, 2, 1, 3, 64, 128, 128, 2, 2, 128, 65_536),  # matches
        (1, 2, 2, 2, 3, 64, 128, 128, 2, 2, 128, 65_536),  # wrong crosswise
        (0, 1, 1, 3, 4, 128, 128, 128, 2, 2, 128, 65_536),  # wrong widths
        (0, 2, 2, 4, 4, 64, 128, 256, 2, 2, 128, 200_000),  # exceeds smem_max
    ]
    key = (128, 256, 512, 1, 0, "torch.bfloat16", "torch.bfloat16")
    candidates = tuner._candidates(key)
    assert len(candidates) == 1
    row = candidates[0]
    assert (row.cta, row.k_stages, row.k_tile) == (1, 3, 64)
    assert (row.m_min, row.m_max, row.n_min, row.n_max) == (127, 128, 255, 256)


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
