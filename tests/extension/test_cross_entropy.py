"""The native linear CE wrapper rejects CPU inputs."""

import pytest
import torch
import torch.nn.functional as F

from astrai.extension.cross_entropy import (
    is_available,
    linear_cross_entropy,
    linear_logprobs,
)


def test_cpu_rejected():
    with pytest.raises(ValueError, match="CUDA"):
        linear_cross_entropy(
            torch.ones(2, 3), torch.ones(4, 3), torch.zeros(2, dtype=torch.long)
        )


skip_no_ce = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available(),
    reason="CE CUDA kernel not built",
)


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize("chunk", [1, 16, 128, 256, 512, 1024])
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_linear_gradients(chunk, smoothing, dtype):
    torch.manual_seed(8)
    x = torch.randn(137, 64, device="cuda", dtype=dtype, requires_grad=True)
    w = (torch.randn(257, 64, device="cuda", dtype=dtype) * 0.02).requires_grad_()
    y = torch.randint(257, (137,), device="cuda")
    y[::4] = -100
    loss = linear_cross_entropy(x, w, y, label_smoothing=smoothing, chunk_size=chunk)
    ref = F.cross_entropy(
        F.linear(x, w).float(), y, reduction="sum", label_smoothing=smoothing
    )
    grads = torch.autograd.grad(loss / 103, (x, w), retain_graph=True)
    again = torch.autograd.grad(loss / 103, (x, w))
    refs = torch.autograd.grad(ref / 103, (x, w))
    torch.testing.assert_close(loss, ref, rtol=3e-5, atol=1e-3)
    for actual, repeated, expected in zip(grads, again, refs):
        torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
        relative_l2 = (
            actual.float() - expected.float()
        ).norm() / expected.float().norm()
        assert relative_l2 < (0.008 if dtype == torch.bfloat16 else 1e-5)
        torch.testing.assert_close(
            actual, expected, rtol=0.03, atol=3e-4 if dtype == torch.bfloat16 else 1e-7
        )


@pytest.mark.cuda
@skip_no_ce
def test_all_masked():
    x = torch.randn(7, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(99, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.full((7,), -100, device="cuda")
    loss = linear_cross_entropy(x, w, y)
    loss.backward()
    assert loss.item() == 0
    assert torch.count_nonzero(x.grad) == torch.count_nonzero(w.grad) == 0


@pytest.mark.cuda
@skip_no_ce
def test_noncontiguous_frozen_and_autocast():
    x = torch.randn(17, 32, device="cuda", requires_grad=True)
    w = torch.randn(32, 123, device="cuda").T
    y = torch.randint(123, (34,), device="cuda")[::2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = linear_cross_entropy(x, w, y, chunk_size=8)
    loss.backward()
    assert x.grad.dtype == torch.float32 and torch.isfinite(x.grad).all()
    with torch.no_grad():
        assert torch.isfinite(linear_cross_entropy(x, w, y))


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_multiple_vocabulary_tiles(dtype):
    torch.manual_seed(41)
    x = torch.randn(37, 64, device="cuda", dtype=dtype, requires_grad=True)
    w = (torch.randn(17003, 64, device="cuda", dtype=dtype) * 0.02).requires_grad_()
    y = torch.randint(17003, (37,), device="cuda")
    y[0], y[1], y[2] = 17002, 16384, -100
    actual = linear_cross_entropy(x, w, y, label_smoothing=0.1, chunk_size=16)
    expected = F.cross_entropy(
        F.linear(x, w).float(), y, reduction="sum", label_smoothing=0.1
    )
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-3)
    for a, b in zip(
        torch.autograd.grad(actual / 36, (x, w)),
        torch.autograd.grad(expected / 36, (x, w)),
    ):
        relative_l2 = (a.float() - b.float()).norm() / b.float().norm()
        assert relative_l2 < (0.008 if dtype == torch.bfloat16 else 1e-5)


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize(
    "input_grad,weight_grad", [(True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_precomputed_gradients_preserve_retain_graph_and_scaling(
    input_grad, weight_grad, dtype
):
    torch.manual_seed(17)
    x = torch.randn(65, 64, device="cuda", dtype=dtype, requires_grad=input_grad)
    w = (torch.randn(257, 64, device="cuda", dtype=dtype) * 0.02).requires_grad_(
        weight_grad
    )
    y = torch.randint(257, (65,), device="cuda")
    y[::3] = -100
    loss = linear_cross_entropy(x, w, y, label_smoothing=0.1, chunk_size=32)
    reference = F.cross_entropy(
        F.linear(x, w).float(), y, reduction="sum", label_smoothing=0.1
    )
    active = tuple(t for t in (x, w) if t.requires_grad)
    repeated = None
    for scale in (1e-5, -0.25, 0.0, 1e-5):
        actual = torch.autograd.grad(loss * scale, active, retain_graph=True)
        expected = torch.autograd.grad(reference * scale, active, retain_graph=True)
        for grad, ref in zip(actual, expected):
            if scale == 0.0:
                assert torch.count_nonzero(grad) == 0
            else:
                relative_l2 = (grad.float() - ref.float()).norm() / ref.float().norm()
                assert relative_l2 < (0.008 if dtype == torch.bfloat16 else 1e-5)
        if scale == 1e-5:
            if repeated is not None:
                for grad, previous in zip(actual, repeated):
                    torch.testing.assert_close(grad, previous, rtol=0, atol=0)
            repeated = actual


@pytest.mark.cuda
@skip_no_ce
def test_precomputed_large_vocabulary_head():
    torch.manual_seed(19)
    x = torch.randn(513, 1536, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (
        torch.randn(100003, 1536, device="cuda", dtype=torch.bfloat16) * 0.02
    ).requires_grad_()
    y = torch.randint(100003, (513,), device="cuda")
    y[::2] = -100
    loss = linear_cross_entropy(x, w, y, chunk_size=256)
    reference = F.cross_entropy(F.linear(x, w).float(), y, reduction="sum")
    torch.testing.assert_close(loss, reference, rtol=3e-5, atol=1e-3)
    for grad, ref in zip(
        torch.autograd.grad(loss / 257, (x, w)),
        torch.autograd.grad(reference / 257, (x, w)),
    ):
        error = (grad.float() - ref.float()).norm() / ref.float().norm()
        assert error < 0.008


@pytest.mark.cuda
@skip_no_ce
def test_precomputed_fp16_scales_before_casting_projected_gradients():
    x = torch.full(
        (2048, 16), 1000.0, device="cuda", dtype=torch.float16, requires_grad=True
    )
    w = torch.zeros(33, 16, device="cuda", dtype=torch.float16, requires_grad=True)
    y = torch.zeros(2048, device="cuda", dtype=torch.long)
    loss = linear_cross_entropy(x, w, y, chunk_size=256) / 2048
    reference = F.cross_entropy(F.linear(x.float(), w.float()), y)
    actual = torch.autograd.grad(loss, (x, w))
    expected = torch.autograd.grad(reference, (x, w))
    for grad, ref in zip(actual, expected):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, ref, rtol=0.001, atol=0.01)


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mask", ["none", "half", "all"])
def test_large_head_skips_ignored_rows(dtype, mask):
    torch.manual_seed(51)
    x = torch.randn(521, 32, device="cuda", dtype=dtype, requires_grad=True)
    w = (torch.randn(32771, 32, device="cuda", dtype=dtype) * 0.02).requires_grad_()
    y = torch.randint(32771, (521,), device="cuda")
    if mask == "half":
        y[::2] = -7
    elif mask == "all":
        y.fill_(-7)
    loss = linear_cross_entropy(
        x, w, y, ignore_index=-7, label_smoothing=0.1, chunk_size=128
    )
    ref = F.cross_entropy(
        F.linear(x, w).float(), y, ignore_index=-7, label_smoothing=0.1, reduction="sum"
    )
    torch.testing.assert_close(loss, ref, rtol=3e-5, atol=1e-3)
    for scale in (1.0 / 521, -0.25, 0.0):
        actual = torch.autograd.grad(loss * scale, (x, w), retain_graph=True)
        expected = torch.autograd.grad(ref * scale, (x, w), retain_graph=True)
        for grad, reference in zip(actual, expected):
            if mask == "all" or scale == 0:
                assert torch.count_nonzero(grad) == 0
            else:
                error = (
                    grad.float() - reference.float()
                ).norm() / reference.float().norm()
                assert error < (0.008 if dtype == torch.bfloat16 else 1e-5)
        assert torch.count_nonzero(actual[0][y == -7]) == 0
    with torch.no_grad():
        torch.testing.assert_close(
            linear_cross_entropy(x, w, y, ignore_index=-7),
            F.cross_entropy(
                F.linear(x, w).float(), y, ignore_index=-7, reduction="sum"
            ),
            rtol=3e-5,
            atol=1e-3,
        )


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize("mask", ["half", "all"])
def test_large_masked_head_cuda_graph(mask):
    torch.manual_seed(52)
    x = torch.randn(4097, 1025, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (
        torch.randn(131071, 1025, device="cuda", dtype=torch.bfloat16) * 0.02
    ).requires_grad_()
    y = torch.randint(131071, (4097,), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Warm the fixed shape GEMMs before capturing a masked loss.
        for _ in range(3):
            x.grad = w.grad = None
            linear_cross_entropy(x, w, y, chunk_size=511).div(4097).backward()
        x.grad = w.grad = None
        if mask == "half":
            y[::2] = -100
        else:
            y.fill_(-100)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            loss = linear_cross_entropy(x, w, y, chunk_size=511) / 4097
            loss.backward()
        graph.replay()
        reference = F.cross_entropy(F.linear(x, w).float(), y, reduction="sum") / 4097
        expected = torch.autograd.grad(reference, (x, w))
        torch.testing.assert_close(loss, reference, rtol=3e-5, atol=1e-3)
        for actual, ref in zip((x.grad, w.grad), expected):
            if mask == "all":
                assert torch.count_nonzero(actual) == 0
            else:
                error = (actual.float() - ref.float()).norm() / ref.float().norm()
                assert error < 0.008
        y.fill_(-100)
        graph.replay()
        assert loss.item() == 0
        assert torch.count_nonzero(x.grad) == torch.count_nonzero(w.grad) == 0
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "input_grad,weight_grad", [(True, False), (False, True), (True, True)]
)
def test_compacted_irregular_head_with_frozen_inputs(dtype, input_grad, weight_grad):
    torch.manual_seed(53)
    x = torch.randn(19, 263, device="cuda", dtype=dtype).T.requires_grad_(input_grad)
    w = (torch.randn(19, 16387, device="cuda", dtype=dtype).T * 0.02).requires_grad_(
        weight_grad
    )
    y = torch.randint(16387, (526,), device="cuda")[::2]
    y[::3] = -23
    loss = linear_cross_entropy(
        x, w, y, ignore_index=-23, label_smoothing=1.0, chunk_size=73
    )
    logits = F.linear(x, w).detach().float().requires_grad_()
    reference = F.cross_entropy(
        logits,
        y,
        ignore_index=-23,
        label_smoothing=1.0,
        reduction="sum",
    )
    torch.testing.assert_close(loss, reference, rtol=3e-5, atol=1e-3)
    # A FP32 projection oracle avoids underflow before FP16 gradient GEMMs.
    dz = torch.autograd.grad(reference, logits)[0]
    expected = []
    if input_grad:
        expected.append(dz @ w.detach().float())
    if weight_grad:
        expected.append(dz.T @ x.detach().float())
    active = tuple(t for t in (x, w) if t.requires_grad)
    for scale in (1.0, 1.0 / 263):
        actual = torch.autograd.grad(loss * scale, active, retain_graph=True)
        for grad, raw_reference in zip(actual, expected):
            ref = (raw_reference * scale).to(dtype)
            assert torch.isfinite(grad).all()
            error = (grad.float() - ref.float()).norm() / ref.float().norm()
            if dtype == torch.float16:
                # Two subnormal steps (2**-24 each): below the smallest normal
                # the fp16 spacing is flat, so an fp32 reduction ordered
                # differently from the oracle matmul can land a code either side
                # of a tie. Normal values stay audited at rtol 1e-3.
                ulp = 2 * torch.finfo(dtype).tiny * torch.finfo(dtype).eps
                torch.testing.assert_close(grad, ref, rtol=0.001, atol=ulp)
                if scale == 1.0:
                    assert error < 0.0005
            else:
                assert error < (0.008 if dtype == torch.bfloat16 else 1e-5)


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compacted_projection_large_irregular_shape(dtype):
    torch.manual_seed(54)
    x = torch.randn(1025, 4097, device="cuda", dtype=dtype).T.requires_grad_()
    w = (torch.randn(131071, 1025, device="cuda", dtype=dtype) * 0.02).requires_grad_()
    y = torch.randint(131071, (4097,), device="cuda")
    y[::3] = -100
    actual = linear_cross_entropy(x, w, y, chunk_size=511, label_smoothing=0.1)
    reference = F.cross_entropy(
        F.linear(x, w).float(), y, label_smoothing=0.1, reduction="sum"
    )
    torch.testing.assert_close(actual, reference, rtol=3e-5, atol=1e-3)
    for grad, ref in zip(
        torch.autograd.grad(actual / 4097, (x, w)),
        torch.autograd.grad(reference / 4097, (x, w)),
    ):
        error = (grad.float() - ref.float()).norm() / ref.float().norm()
        assert error < (0.008 if dtype == torch.bfloat16 else 1e-5)


@pytest.mark.cuda
@skip_no_ce
def test_no_grad_skips_gradient_allocation():
    x = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(
        32000, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    y = torch.randint(32000, (2048,), device="cuda")

    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        loss = linear_cross_entropy(x, w, y, chunk_size=256)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - baseline
    # Saved FP32 dw_raw alone would be 32000 * 1024 * 4 = 128 MiB.
    assert not loss.requires_grad and loss.grad_fn is None
    assert peak_delta < 64 * 1024 * 1024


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


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize("chunk", [1, 17, 128])
@pytest.mark.parametrize("temperature", [0.6, 1.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_linear_logprobs_gradients(chunk, temperature, dtype):
    torch.manual_seed(71)
    x = torch.randn(97, 64, device="cuda", dtype=dtype, requires_grad=True)
    w = (torch.randn(257, 64, device="cuda", dtype=dtype) * 0.02).requires_grad_()
    y = torch.randint(257, (97,), device="cuda")

    actual = linear_logprobs(x, w, y, temperature=temperature, chunk_size=chunk)
    x_ref = x.detach().float().requires_grad_()
    w_ref = w.detach().float().requires_grad_()
    expected = (
        F.log_softmax(F.linear(x_ref, w_ref) / temperature, dim=-1)
        .gather(-1, y[:, None])
        .squeeze(-1)
    )
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-3)

    g1 = torch.randn(97, device="cuda", dtype=torch.float32)
    g1[::3] = 0.0
    g2 = torch.randn(97, device="cuda", dtype=torch.float32) * 1e-4
    for g in (g1, g2):
        grads = torch.autograd.grad(actual, (x, w), grad_outputs=g, retain_graph=True)
        refs = torch.autograd.grad(
            expected, (x_ref, w_ref), grad_outputs=g, retain_graph=True
        )
        for grad, raw_ref in zip(grads, refs):
            ref = raw_ref.to(dtype)
            assert torch.isfinite(grad).all()
            relative_l2 = (grad.float() - ref.float()).norm() / ref.float().norm()
            tol = (
                1e-5
                if dtype == torch.float32
                else (0.003 if dtype == torch.float16 else 0.008)
            )
            assert relative_l2 < tol


@pytest.mark.cuda
@skip_no_ce
@pytest.mark.parametrize(
    "input_grad,weight_grad", [(True, False), (False, True), (True, True)]
)
def test_linear_logprobs_partial_grad_empty_zero_and_autocast(input_grad, weight_grad):
    torch.manual_seed(72)
    x = torch.randn(32, 48, device="cuda", dtype=torch.float32).requires_grad_(
        input_grad
    )
    w = (
        torch.randn(193, 48, device="cuda", dtype=torch.float32) * 0.02
    ).requires_grad_(weight_grad)
    y = torch.randint(193, (32,), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lp = linear_logprobs(x, w, y, temperature=0.8, chunk_size=13)
    active = tuple(t for t in (x, w) if t.requires_grad)
    zero_grads = torch.autograd.grad(
        lp, active, grad_outputs=torch.zeros_like(lp), retain_graph=True
    )
    for g in zero_grads:
        assert torch.count_nonzero(g) == 0
    grads = torch.autograd.grad(lp, active, grad_outputs=torch.ones_like(lp))
    for g in grads:
        assert g.dtype == torch.float32 and torch.isfinite(g).all()

    with torch.no_grad():
        lp_ng = linear_logprobs(x, w, y, temperature=0.8)
    assert not lp_ng.requires_grad and lp_ng.grad_fn is None

    empty_x = torch.empty(
        0, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    empty_w = torch.randn(
        193, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    empty_y = torch.empty(0, device="cuda", dtype=torch.long)
    empty_lp = linear_logprobs(empty_x, empty_w, empty_y)
    assert empty_lp.shape == (0,)
    dx, dw = torch.autograd.grad(empty_lp.sum(), (empty_x, empty_w))
    assert dx.shape == (0, 48) and torch.count_nonzero(dw) == 0


@pytest.mark.cuda
@skip_no_ce
def test_linear_logprobs_cuda_graph_and_fp16_extreme_scales():
    torch.manual_seed(73)
    x = torch.randn(128, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    w = (
        torch.randn(2051, 64, device="cuda", dtype=torch.float16) * 0.02
    ).requires_grad_()
    y = torch.randint(2051, (128,), device="cuda")
    g = torch.randn(128, device="cuda", dtype=torch.float32) * 1e-5
    g[::2] = 0.0

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            x.grad = w.grad = None
            linear_logprobs(x, w, y, temperature=0.7, chunk_size=32).backward(g)
        x.grad = w.grad = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            lp = linear_logprobs(x, w, y, temperature=0.7, chunk_size=32)
            lp.backward(g)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)

    x_ref = x.detach().float().requires_grad_()
    w_ref = w.detach().float().requires_grad_()
    ref_lp = (
        F.log_softmax(F.linear(x_ref, w_ref) / 0.7, dim=-1)
        .gather(-1, y[:, None])
        .squeeze(-1)
    )
    ref_dx, ref_dw = torch.autograd.grad(ref_lp, (x_ref, w_ref), grad_outputs=g)
    torch.testing.assert_close(lp, ref_lp, rtol=5e-4, atol=2e-3)
    ulp = 2 * torch.finfo(torch.float16).tiny * torch.finfo(torch.float16).eps
    for actual, expected in ((x.grad, ref_dx), (w.grad, ref_dw)):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(
            actual, expected.to(torch.float16), rtol=2e-3, atol=ulp
        )
