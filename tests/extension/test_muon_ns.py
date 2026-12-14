"""Numerics, layout selection, and Graph replay for Muon's NS kernels."""

from importlib import import_module

import pytest
import torch

from astrai.extension.newton_schulz import newton_schulz, plan
from astrai.extension.newton_schulz.binding import (
    is_available,
    symm_out,
    syrk_out,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available(),
    reason="Muon NS CUDA kernels are unavailable",
)

COEFFICIENTS = (3.4445, -4.775, 2.0315)
PRODUCTION_SHAPES = [(256, 1536), (1536, 1536), (1536, 6912), (6912, 1536)]


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(64, 128), (256, 512), (1536, 6912)])
def test_syrk_and_polynomial_match_normalized_torch(shape):
    torch.manual_seed(23)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    x.div_(x.norm().clamp_min(1e-7))
    gram = torch.empty((shape[0], shape[0]), device="cuda", dtype=torch.bfloat16)
    polynomial = torch.empty_like(gram)
    syrk_out(x, gram)
    syrk_out(gram, polynomial, addend=gram, beta=COEFFICIENTS[1], alpha=COEFFICIENTS[2])
    expected_gram = x @ x.T
    expected_polynomial = torch.addmm(
        expected_gram,
        expected_gram,
        expected_gram,
        beta=COEFFICIENTS[1],
        alpha=COEFFICIENTS[2],
    )
    assert torch.equal(gram, gram.T)
    assert torch.equal(polynomial, polynomial.T)
    torch.testing.assert_close(gram, expected_gram, atol=0.002, rtol=0.01)
    torch.testing.assert_close(polynomial, expected_polynomial, atol=0.002, rtol=0.01)


@pytest.mark.cuda
@pytest.mark.parametrize("shape", PRODUCTION_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_newton_schulz_production_shapes_have_bounded_error(shape, dtype):
    torch.manual_seed(17)
    gradient = torch.randn(shape, device="cuda", dtype=dtype)
    saved = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        expected = newton_schulz(gradient.clone(), COEFFICIENTS, 5, 1e-7)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved
    actual = newton_schulz(gradient.clone(), COEFFICIENTS, 5, 1e-7, backend="auto")
    difference = (actual.float() - expected.float()).abs()
    assert torch.isfinite(actual).all()
    assert actual.is_contiguous()
    assert difference.max().item() <= (0.005 if shape[0] == 256 else 0.002)
    assert (difference.norm() / expected.float().norm()).item() <= 0.01


@pytest.mark.cuda
def test_unlisted_shape_uses_native_model_with_table_only_fallback():
    torch.manual_seed(31)
    gradient = torch.randn((192, 384), device="cuda", dtype=torch.float32)
    expected = newton_schulz(gradient.clone(), COEFFICIENTS, 5, 1e-7)
    with plan.override([], heuristic=True):
        assert plan.probe("syrk", gradient.bfloat16()).backend == "cuda"
        actual = newton_schulz(gradient.clone(), COEFFICIENTS, 5, 1e-7, backend="auto")
    assert torch.isfinite(actual).all()
    relative = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert relative.item() <= 0.01
    with plan.override([]):
        fallback = newton_schulz(
            gradient.clone(), COEFFICIENTS, 5, 1e-7, backend="auto"
        )
    assert torch.equal(fallback, expected)


@pytest.mark.cuda
@pytest.mark.parametrize("shape", PRODUCTION_SHAPES)
def test_newton_schulz_graph_replay_uses_current_gradient(shape):
    torch.manual_seed(37)
    gradient = torch.randn(shape, device="cuda", dtype=torch.float32)
    newton_schulz(gradient, COEFFICIENTS, 5, 1e-7, backend="auto")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = newton_schulz(gradient, COEFFICIENTS, 5, 1e-7, backend="auto")
    gradient.copy_(torch.randn_like(gradient))
    graph.replay()
    expected = newton_schulz(gradient, COEFFICIENTS, 5, 1e-7, backend="auto")
    assert torch.equal(output, expected)


@pytest.mark.cuda
def test_symm_matches_torch():
    x = torch.randn((256, 1536), device="cuda", dtype=torch.bfloat16)
    x.div_(x.norm())
    symmetric = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    symmetric = (symmetric + symmetric.T) * 0.5
    symmetric.div_(symmetric.norm())
    output = torch.empty_like(x)
    symm_out(symmetric, x, output, addend=x, beta=COEFFICIENTS[0])
    expected = torch.addmm(x, symmetric, x, beta=COEFFICIENTS[0])
    torch.testing.assert_close(output, expected, atol=0.0001, rtol=0.01)


@pytest.mark.cuda
def test_kernels_reject_overlapping_storage():
    storage = torch.empty(12288, device="cuda", dtype=torch.bfloat16)
    x = storage[:8192].view(64, 128)
    overlapping = storage[4096:8192].view(64, 64)
    with pytest.raises(RuntimeError, match="must not alias"):
        syrk_out(x, overlapping)
    square = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="must not alias"):
        syrk_out(square, square, addend=square, beta=-4.775, alpha=2.0315)
    with pytest.raises(RuntimeError, match="must not alias"):
        symm_out(square, x, x, addend=x, beta=3.4445)
    with pytest.raises(RuntimeError, match="multiples of 64"):
        syrk_out(x[:63], torch.empty((63, 63), device="cuda", dtype=x.dtype))


@pytest.mark.cuda
def test_zero_gradient_is_finite():
    gradient = torch.zeros((6912, 1536), device="cuda", dtype=torch.bfloat16)
    actual = newton_schulz(gradient, COEFFICIENTS, 5, 1e-7, backend="auto")
    assert torch.count_nonzero(actual).item() == 0


@pytest.mark.cuda
@pytest.mark.parametrize("steps", [0, 1, 2, 4, 5])
def test_layout_transition_preserves_normalized_input_for_each_step_count(steps):
    torch.manual_seed(41)
    gradient = torch.randn(320, 192, device="cuda", dtype=torch.bfloat16)
    reference_input = gradient.clone()
    expected = newton_schulz(reference_input, COEFFICIENTS, steps)
    normalized = gradient.clone()
    normalized.div_(gradient.T.norm().clamp_min(1e-7))
    cc = sum(a * b for a, b in zip(torch.cuda.get_device_capability(), (10, 1)))
    row = dict(
        operation="syrk",
        cc=cc,
        rows=192,
        cols=320,
        backend="cuda",
        tile="64x64x32_W16x32_S2",
    )
    with plan.override([row]):
        actual = newton_schulz(gradient, COEFFICIENTS, steps, backend="auto")
    assert actual.is_contiguous()
    assert torch.equal(gradient, normalized)
    relative = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert relative.item() <= 0.01


@pytest.mark.cuda
@pytest.mark.parametrize("batch_size", [1, 3])
def test_native_iteration_matches_python_dispatch(monkeypatch, batch_size):
    module = import_module("astrai.extension.newton_schulz.ops")
    shape = (256, 1536) if batch_size == 1 else (batch_size, 256, 1536)
    torch.manual_seed(149)
    source = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    called = []
    native_iterate = module.cuda.iterate

    def traced(*args, **kwargs):
        called.append(True)
        return native_iterate(*args, **kwargs)

    monkeypatch.setattr(module.cuda, "iterate", traced)
    fused_input = source.clone()
    fused = module.newton_schulz(fused_input, COEFFICIENTS, 5, backend="auto")
    assert called
    repeat = module.newton_schulz(source.clone(), COEFFICIENTS, 5, backend="auto")
    assert torch.equal(fused, repeat)

    monkeypatch.setattr(module, "_choice", lambda operation, selected: None)
    reference_input = source.clone()
    reference = module.newton_schulz(reference_input, COEFFICIENTS, 5, backend="auto")
    assert torch.equal(fused_input, reference_input)
    difference = (fused.float() - reference.float()).abs()
    assert difference.max().item() <= 0.005
    assert (difference.norm() / reference.float().norm()).item() <= 0.01


@pytest.mark.cuda
def test_default_symm_plan_is_torch_and_override_is_respected():
    x = torch.randn((1536, 1536), device="cuda", dtype=torch.bfloat16)
    assert plan.probe("syrk", x).backend == "cuda"
    assert plan.probe("symm", x).backend == "torch"
    cc = sum(a * b for a, b in zip(torch.cuda.get_device_capability(), (10, 1)))
    row = dict(
        operation="symm",
        cc=cc,
        rows=1536,
        cols=1536,
        addend=True,
        backend="cuda",
        tile="128x128x32_W32x32_S2",
    )
    with plan.override([row], heuristic=True):
        assert plan.probe("symm", x, addend=True).backend == "cuda"
        assert not plan.uses_fused_small_m(
            torch.randn((256, 1536), device="cuda", dtype=torch.bfloat16), 5
        )


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(256, 1536), (4, 512, 1536)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_normalize_matches_torch_and_graph_replay(shape, dtype):
    from astrai.extension.newton_schulz.binding import normalize

    torch.manual_seed(61)
    source = torch.randn(shape, device="cuda", dtype=dtype)
    expected = source.bfloat16().clone()
    norm = (
        expected.norm()
        if expected.ndim == 2
        else expected.norm(dim=(-2, -1), keepdim=True)
    )
    expected.div_(norm.clamp_min(1e-7))
    actual_in = source.clone()
    actual = normalize(actual_in, 1e-7)
    assert actual.dtype == torch.bfloat16
    if dtype == torch.bfloat16:
        assert actual.data_ptr() == actual_in.data_ptr()
    else:
        assert torch.equal(actual_in, source)
    assert torch.equal(actual, expected)

    graph_in = source.clone()
    normalize(graph_in.clone(), 1e-7)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = normalize(graph_in, 1e-7)
    fresh = torch.randn_like(source)
    graph_in.copy_(fresh)
    graph.replay()
    assert torch.equal(graph_out, normalize(fresh.clone(), 1e-7))


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(512, 1536), (8, 256, 1536)])
def test_fused_small_m_graph_replay_and_accuracy(shape):
    torch.manual_seed(73)
    gradient = torch.randn(shape, device="cuda", dtype=torch.float32)
    expected = newton_schulz(gradient.clone(), COEFFICIENTS, 5, 1e-7)
    actual = newton_schulz(gradient.clone(), COEFFICIENTS, 5, 1e-7, backend="auto")
    relative = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert relative.item() <= 0.01

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = newton_schulz(gradient, COEFFICIENTS, 5, 1e-7, backend="auto")
    gradient.copy_(torch.randn_like(gradient))
    graph.replay()
    assert torch.equal(
        output, newton_schulz(gradient, COEFFICIENTS, 5, 1e-7, backend="auto")
    )


def test_auto_backend_uses_torch_path_for_cpu_tensors():
    torch.manual_seed(151)
    source = torch.randn((32, 64), device="cpu", dtype=torch.bfloat16)
    actual = newton_schulz(source.clone(), COEFFICIENTS, 3, backend="auto")
    expected = newton_schulz(source.clone(), COEFFICIENTS, 3, backend="torch")
    assert actual.device.type == "cpu"
    assert torch.equal(actual, expected)
