"""FP8 Module-owned state lifecycle tests: checkpointing, recompute, recipe, eviction."""

import gc

import pytest
import torch

from astrai.extension.policy.quantization.autocast import (
    FP8Recipe,
    fp8_autocast,
    fp8_load_state_dict,
    fp8_reset,
    fp8_state_dict,
)
from astrai.extension.policy.quantization.state import (
    _TENSOR_STATES,
    state_for_weight,
)
from astrai.extension.runtime.loader import is_available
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
