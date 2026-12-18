"""FP8 Module-owned state lifecycle tests: checkpointing, recompute, recipe, eviction."""

import gc
import threading

import pytest
import torch

from astrai.extension.float8.autocast import (
    FP8Recipe,
    fp8_autocast,
    fp8_linear_enabled,
    fp8_load_state_dict,
    fp8_reset,
    fp8_state_dict,
)
from astrai.extension.float8.state import _TENSOR_STATES, state_for_weight
from astrai.extension.runtime import is_available
from astrai.model.components.linear import Linear

skip_no_fp8 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("gemm"),
    reason="CUDA + gemm extension required",
)


def _linear(seed: int) -> Linear:
    torch.manual_seed(seed)
    return Linear(64, 32, bias=False).to(device="cuda", dtype=torch.bfloat16)


def _step(lin: Linear, x: torch.Tensor) -> torch.Tensor:
    with fp8_autocast(enabled=True):
        out = lin(x)
        out.float().pow(2).sum().backward()
    return out


@pytest.fixture(autouse=True)
def _clean_fp8():
    fp8_reset()
    yield
    fp8_reset()


@pytest.mark.cuda
@skip_no_fp8
def test_ring_snapshot_resume_continuity():
    """Restoring fp8_state_dict produces the exact same next output as uninterrupted."""
    dev = torch.device("cuda")
    xs = [torch.randn(16, 64, device=dev, dtype=torch.bfloat16) for _ in range(4)]

    lin = _linear(0)
    for x in xs[:3]:
        _step(lin, x)
    saved = fp8_state_dict()
    assert saved["entries"]

    with torch.no_grad(), fp8_autocast(enabled=True):
        expected = lin(xs[3])

    fp8_reset()
    fp8_load_state_dict(saved)
    with torch.no_grad(), fp8_autocast(enabled=True):
        actual = lin(xs[3])

    assert torch.equal(actual, expected)


@pytest.mark.cuda
@skip_no_fp8
def test_nograd_forward_leaves_ring_untouched():
    """A no-grad forward (recompute / eval) reads scales without advancing rings."""
    dev = torch.device("cuda")
    x = torch.randn(16, 64, device=dev, dtype=torch.bfloat16)
    lin = _linear(3)
    _step(lin, x)
    idx_before = lin._fp8_state.x_ring.hist_idx
    buf_before = lin._fp8_state.x_ring.buf.clone()

    with torch.no_grad(), fp8_autocast(enabled=True):
        lin(x * 10)

    assert lin._fp8_state.x_ring.hist_idx == idx_before
    assert torch.equal(lin._fp8_state.x_ring.buf, buf_before)


@pytest.mark.cuda
@skip_no_fp8
def test_recipe_change_rebuilds_rings():
    """Changing FP8Recipe parameters rebuilds the module's ScaleRings cleanly."""
    dev = torch.device("cuda")
    x = torch.randn(16, 64, device=dev, dtype=torch.bfloat16)
    lin = _linear(7)
    _step(lin, x)
    assert lin._fp8_state.x_ring.history_len == 16

    with fp8_autocast(enabled=True, recipe=FP8Recipe(history_len=4, margin=1)):
        lin(x).float().sum().backward()

    assert lin._fp8_state.x_ring.history_len == 4
    assert lin._fp8_state.x_ring.margin == 1


@pytest.mark.cuda
@skip_no_fp8
def test_dead_weight_evicts_tensor_state():
    """Deleting a raw weight tensor evicts its fallback entry from _TENSOR_STATES."""
    w = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    key = id(w)
    _ = state_for_weight(w)
    assert key in _TENSOR_STATES
    del w
    gc.collect()
    assert key not in _TENSOR_STATES


@pytest.mark.cuda
@skip_no_fp8
def test_linear_state_dict_stays_clean():
    """Linear.state_dict() must not be polluted by internal FP8 state."""
    dev = torch.device("cuda")
    x = torch.randn(16, 64, device=dev, dtype=torch.bfloat16)
    lin = _linear(9)
    _step(lin, x)
    assert set(lin.state_dict().keys()) == {"weight"}


def test_weight_cast_invalidates_on_replaced_storage_and_stride():
    """Regression for #162: WeightCast must not return stale data when storage changes."""
    from astrai.extension.float8.state import WeightCast

    calls = 0

    class _StubRing:
        def quantize_tensor(self, src, *, dtype, tdtype=None, advance=True):
            nonlocal calls
            calls += 1
            return (
                src.clone(),
                src.T.contiguous().clone() if tdtype is not None else None,
                torch.tensor(1.0),
            )

    ring = _StubRing()
    cache = WeightCast()

    w1 = torch.full((16, 16), 1.0, dtype=torch.float32)
    q1, _, _ = cache.get(w1, ring, torch.float8_e4m3fn, None, advance=False)
    assert calls == 1

    # Same tensor, same version -> cache hit.
    q1_again, _, _ = cache.get(w1, ring, torch.float8_e4m3fn, None, advance=False)
    assert calls == 1
    assert q1_again is q1

    # In-place mutation increments _version -> cache miss.
    w1.mul_(2.0)
    q1_mut, _, _ = cache.get(w1, ring, torch.float8_e4m3fn, None, advance=False)
    assert calls == 2
    assert q1_mut[0, 0].item() == 2.0

    # Brand new tensor (also _version == 0 after fresh alloc) -> cache miss via data_ptr.
    w2 = torch.full((16, 16), 5.0, dtype=torch.float32)
    w3 = torch.full((16, 16), 7.0, dtype=torch.float32)
    assert w2._version == w3._version == 0
    q2, _, _ = cache.get(w2, ring, torch.float8_e4m3fn, None, advance=False)
    assert calls == 3 and q2[0, 0].item() == 5.0
    q3, _, _ = cache.get(w3, ring, torch.float8_e4m3fn, None, advance=False)
    assert calls == 4 and q3[0, 0].item() == 7.0

    # Transposed view sharing data_ptr with different stride -> cache miss.
    w3_t = w3.t()
    assert w3_t.data_ptr() == w3.data_ptr() and w3_t._version == w3._version
    cache.get(w3_t, ring, torch.float8_e4m3fn, None, advance=False)
    assert calls == 5


def _patch_cpu_fp8(monkeypatch):
    import astrai.extension.float8.state as fp8_state

    advanced = []
    gemm_calls = []

    def fake_quantize(x, inv_scale, *, dtype=None, tdtype=None):
        q = (x.float() * inv_scale.float()).to(x.dtype)
        qt = q.t().contiguous() if tdtype is not None else None
        return q, qt, None

    def fake_quantize_scaled(x, inv_scale, ring_state, **kwargs):
        advanced.append(kwargs.get("hist_idx"))
        q = (x.float() * inv_scale.float()).to(x.dtype)
        qt = q.t().contiguous() if kwargs.get("tdtype") is not None else None
        return q, qt, ring_state

    def fake_gemm(
        a,
        b,
        bias=None,
        a_scale=None,
        b_scale=None,
        trans_a=False,
        trans_b=True,
        split_k=0,
    ):
        gemm_calls.append((tuple(a.shape), tuple(b.shape)))
        lhs = a.float().t() if trans_a else a.float()
        rhs = b.float().t() if trans_b else b.float()
        out = lhs @ rhs
        if a_scale is not None:
            out = out * a_scale.float()
        if b_scale is not None:
            out = out * b_scale.float()
        if bias is not None:
            out = out + bias.float()
        return out.to(a.dtype)

    monkeypatch.setattr(fp8_state, "_can_use_fp8", lambda *a: True)
    monkeypatch.setattr(fp8_state, "quantize", fake_quantize)
    monkeypatch.setattr(fp8_state, "quantize_scaled", fake_quantize_scaled)
    monkeypatch.setattr(fp8_state, "gemm", fake_gemm)
    return fp8_state, advanced, gemm_calls


def test_fp8_linear_recompute_train_false_runs_backward_without_advancing_rings(
    monkeypatch,
):
    """Regression for #162: train=False with requires_grad=True must support backward."""
    fp8_state, advanced, _ = _patch_cpu_fp8(monkeypatch)
    torch.manual_seed(0)
    x = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    w = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    b = torch.randn(16, dtype=torch.float32, requires_grad=True)
    st = fp8_state.FP8LinearState("recompute_test")

    out = fp8_state.fp8_linear(
        x,
        w,
        b,
        state=st,
        recipe=FP8Recipe(history_len=4),
        fp8_format=(torch.float8_e4m3fn, torch.float8_e5m2),
        train=False,
    )
    out.pow(2).sum().backward()

    assert not advanced, (
        "train=False must not advance amax rings in forward or backward"
    )
    assert (
        st.x_ring.hist_idx == 0 and st.w_ring.hist_idx == 0 and st.g_ring.hist_idx == 0
    )

    ref_x = x.detach().clone().requires_grad_(True)
    ref_w = w.detach().clone().requires_grad_(True)
    ref_b = b.detach().clone().requires_grad_(True)
    ref_out = torch.nn.functional.linear(ref_x, ref_w, ref_b)
    ref_out.pow(2).sum().backward()

    torch.testing.assert_close(out.detach(), ref_out.detach(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w.grad, ref_w.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(b.grad, ref_b.grad, rtol=1e-4, atol=1e-4)


def test_fp8_linear_bias_only_grad_computes_dbias_cleanly(monkeypatch):
    """Regression for #162: bias.requires_grad alone must run backward cleanly."""
    fp8_state, _, gemm_calls = _patch_cpu_fp8(monkeypatch)
    torch.manual_seed(1)
    x = torch.randn(4, 16, dtype=torch.float32)
    w = torch.randn(16, 16, dtype=torch.float32)
    b = torch.randn(16, dtype=torch.float32, requires_grad=True)
    st = fp8_state.FP8LinearState("bias_only_test")

    out = fp8_state.fp8_linear(
        x,
        w,
        b,
        state=st,
        recipe=FP8Recipe(history_len=4),
        fp8_format=(torch.float8_e4m3fn, torch.float8_e5m2),
    )
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert len(gemm_calls) == 1, "bias-only backward should not launch dx/dw GEMMs"
    torch.testing.assert_close(b.grad, grad_out.sum(dim=0), rtol=1e-5, atol=1e-5)


def test_fp8_linear_no_grad_skips_transpose_and_ring_advance(monkeypatch):
    """Under torch.no_grad(), ctx.needs_input_grad is False so no transpose or ring advance."""
    fp8_state, advanced, _ = _patch_cpu_fp8(monkeypatch)
    seen_tdtypes = []
    orig_q = fp8_state.quantize

    def spy_quantize(x, inv_scale, *, dtype=None, tdtype=None):
        seen_tdtypes.append(tdtype)
        return orig_q(x, inv_scale, dtype=dtype, tdtype=tdtype)

    monkeypatch.setattr(fp8_state, "quantize", spy_quantize)
    x = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    w = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    st = fp8_state.FP8LinearState("nograd_test")

    with torch.no_grad():
        out = fp8_state.fp8_linear(
            x,
            w,
            None,
            state=st,
            recipe=FP8Recipe(history_len=4),
            fp8_format=(torch.float8_e4m3fn, torch.float8_e5m2),
        )
    assert not out.requires_grad
    assert not advanced
    assert seen_tdtypes == [None, None]


def test_autocast_state_is_thread_local():
    """torch parity: the active config is thread-local — another thread does
    not see an open region (CPU-only check of the flag, no kernels)."""
    seen = {}
    with fp8_autocast(enabled=True):
        assert fp8_linear_enabled()
        t = threading.Thread(target=lambda: seen.update(enabled=fp8_linear_enabled()))
        t.start()
        t.join(timeout=5)
        assert not t.is_alive()
    assert seen["enabled"] is False
    assert not fp8_linear_enabled()
