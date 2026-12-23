"""Tests for universal sharding primitives, DTensor metrics, and standalone CP reduction."""

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import (
    DTensor,
    Partial,
    Replicate,
    Shard,
    distribute_tensor,
)

from astrai.config import ParallelConfig
from astrai.parallel import validate_parallel_plan
from astrai.parallel.sharding import (
    full_tensor,
    global_grad_norm,
    is_sharded,
    local_view,
    map_full_2d,
    slice_into_local,
    validate_sharded_2d,
    wrap_like,
)
from astrai.trainer.callbacks.metric_util import GradSNRTracker, grad_norm
from tests.support.capabilities import run_distributed
from tests.support.trainer import create_train_config


def test_sharding_plain_tensors():
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert local_view(t) is t
    assert wrap_like(t, None) is t
    assert wrap_like(t, t) is t
    assert full_tensor(t) is t
    assert not is_sharded(t)
    validate_sharded_2d(t, "Test")
    with pytest.raises(ValueError, match="2D"):
        validate_sharded_2d(torch.ones(2, 3, 4), "Test")
    copied = full_tensor(t, copy=True)
    assert copied is not t and torch.equal(copied, t)

    t2 = torch.arange(12, 24, dtype=torch.float32).reshape(3, 4)
    mapped = map_full_2d(
        [(t, t * 2.0), (t2, t2 * 2.0)],
        lambda u, p: u + p,
        batch_size=2,
        include_param=True,
    )
    torch.testing.assert_close(mapped[0], t * 3.0)
    torch.testing.assert_close(mapped[1], t2 * 3.0)

    sliced = slice_into_local(t, t, dtype=torch.bfloat16)
    assert sliced.dtype == torch.bfloat16
    torch.testing.assert_close(sliced, t.bfloat16(), atol=0, rtol=0)

    g1 = torch.tensor([3.0, 4.0], dtype=torch.bfloat16)
    g2 = torch.tensor([12.0], dtype=torch.float32)
    norm = global_grad_norm([g1, g2], max_norm=6.5)
    assert norm.item() == pytest.approx(13.0, rel=1e-4)
    # Clipped to half magnitude
    assert float(global_grad_norm([g1, g2]).item()) == pytest.approx(6.5, rel=1e-2)


def _worker_dsharding_and_metrics(rank):
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(19)

    # Odd dim0 (9 across 2 ranks -> 5 and 4 rows) exercises uneven FSDP/TP shards.
    w_full = torch.randn(9, 6, dtype=torch.float32)
    b_full = torch.randn(6, dtype=torch.float32)
    expected_rows = 5 if rank == 0 else 4
    w_dt = distribute_tensor(w_full.clone(), mesh, [Shard(0)])
    assert local_view(w_dt).shape == (expected_rows, 6)
    assert is_sharded(w_dt)
    validate_sharded_2d(w_dt, "Test")

    w_rep = distribute_tensor(w_full.clone(), mesh, [Replicate()])
    assert not is_sharded(w_rep)
    validate_sharded_2d(w_rep, "Test")

    w_partial = DTensor.from_local(w_full.clone(), mesh, [Partial()], run_check=False)
    with pytest.raises(ValueError, match="Shard\\(0\\), Shard\\(1\\), or Replicate"):
        validate_sharded_2d(w_partial, "Test")

    # map_full_2d handles uneven sharded + batched + include_param roundtrips
    w_dt_2 = distribute_tensor((w_full * 0.5).clone(), mesh, [Shard(0)])
    mapped = map_full_2d(
        [(w_dt, local_view(w_dt) * 2.0), (w_dt_2, local_view(w_dt_2) * 2.0)],
        lambda u, p: (u + p).sum(dim=-1, keepdim=True).expand_as(u),
        batch_size=2,
        include_param=True,
    )
    expected_full_0 = (w_full * 3.0).sum(dim=-1, keepdim=True).expand_as(w_full)
    expected_full_1 = (w_full * 1.5).sum(dim=-1, keepdim=True).expand_as(w_full)
    torch.testing.assert_close(full_tensor(wrap_like(mapped[0], w_dt)), expected_full_0)
    torch.testing.assert_close(
        full_tensor(wrap_like(mapped[1], w_dt_2)), expected_full_1
    )

    # wrap_like + full_tensor roundtrip
    doubled = wrap_like(local_view(w_dt) * 2.0, w_dt)
    assert isinstance(doubled, DTensor)
    torch.testing.assert_close(
        full_tensor(doubled, device="cpu", copy=True), w_full * 2.0
    )

    # slice_into_local (raw and wrapped)
    local_raw = slice_into_local(w_full, w_dt, dtype=torch.bfloat16, wrap=False)
    assert not isinstance(local_raw, DTensor) and local_raw.shape == (expected_rows, 6)
    torch.testing.assert_close(local_raw, local_view(w_dt).bfloat16(), atol=0, rtol=0)
    local_wrapped = slice_into_local(w_full, w_dt, dtype=torch.float32, wrap=True)
    assert isinstance(local_wrapped, DTensor)
    torch.testing.assert_close(full_tensor(local_wrapped), w_full)

    # Heterogeneous model: sharded DTensor weight + plain tensor bias
    model = nn.Module()
    model.weight = nn.Parameter(w_dt)
    model.bias = nn.Parameter(b_full.clone())

    ref_model = nn.Module()
    ref_model.weight = nn.Parameter(w_full.clone())
    ref_model.bias = nn.Parameter(b_full.clone())

    g_w_full = torch.randn(9, 6, dtype=torch.float32)
    g_b_full = torch.randn(6, dtype=torch.float32)
    expected_w_norm = float(g_w_full.norm(2).item())
    expected_b_norm = float(g_b_full.norm(2).item())
    expected_total = float(
        torch.linalg.vector_norm(
            torch.tensor([expected_w_norm, expected_b_norm])
        ).item()
    )

    model.weight.grad = distribute_tensor(g_w_full.clone(), mesh, [Shard(0)])
    model.bias.grad = g_b_full.clone()

    # grad_norm (total and per-param) works transparently on mixed plain + DTensor
    per_param = grad_norm(model, per_param=True)
    assert per_param["weight"] == pytest.approx(expected_w_norm, rel=1e-5)
    assert per_param["bias"] == pytest.approx(expected_b_norm, rel=1e-5)
    assert per_param["total"] == pytest.approx(expected_total, rel=1e-5)

    # Clipping preserves global norm target without inflating across ranks
    pre_clip = float(
        global_grad_norm([model.weight.grad, model.bias.grad], max_norm=1.0).item()
    )
    assert pre_clip == pytest.approx(expected_total, rel=1e-5)
    post_clip = grad_norm(model)
    assert post_clip == pytest.approx(min(expected_total, 1.0), rel=1e-4)

    # GradSNRTracker matches single-device reference in global coordinates and
    # survives rank-0 checkpoint broadcast across uneven shards.
    tracker = GradSNRTracker(beta=0.5, max_samples=16)
    ref_tracker = GradSNRTracker(beta=0.5, max_samples=16)
    for step in range(1, 5):
        gw = g_w_full * (1.0 + 0.1 * step)
        gb = g_b_full * (1.0 + 0.1 * step)
        model.weight.grad = distribute_tensor(gw.clone(), mesh, [Shard(0)])
        model.bias.grad = gb.clone()
        ref_model.weight.grad = gw.clone()
        ref_model.bias.grad = gb.clone()
        tracker.stage(model, step_span=1)
        tracker.commit(step)
        ref_tracker.stage(ref_model, step_span=1)
        ref_tracker.commit(step)
    assert tracker.snr is not None
    assert tracker.snr == pytest.approx(ref_tracker.snr, rel=1e-5)

    state_box = [tracker.state_dict() if rank == 0 else None]
    dist.broadcast_object_list(state_box, src=0)
    restored = GradSNRTracker(beta=0.5, max_samples=16)
    restored.load_state_dict(state_box[0])
    assert restored.snr == pytest.approx(ref_tracker.snr, rel=1e-5)
    # Next step after resume on uneven shard must match single-device continuation
    model.weight.grad = distribute_tensor(g_w_full * 1.5, mesh, [Shard(0)])
    model.bias.grad = g_b_full * 1.5
    ref_model.weight.grad = g_w_full * 1.5
    ref_model.bias.grad = g_b_full * 1.5
    restored.stage(model, step_span=1)
    restored.commit(5)
    ref_tracker.stage(ref_model, step_span=1)
    ref_tracker.commit(5)
    assert restored.snr == pytest.approx(ref_tracker.snr, rel=1e-5)


def test_dsharding_and_metrics_distributed(tmp_path):
    run_distributed(
        _worker_dsharding_and_metrics,
        tmp_path,
        nprocs=2,
        backend="gloo",
        name="rdzv_sharding",
        single_thread=True,
    )


@pytest.mark.parametrize(
    "parallel_kwargs",
    [
        {"dp": {"mode": "none", "size": 2}},
        {"dp": {"mode": "none", "size": 1}, "cp": {"size": 2}},
        {"dp": {"mode": "none", "size": 1}, "tp": {"size": 2}},
        {"dp": {"mode": "none", "size": 1}, "pp": {"size": 2}},
    ],
)
def test_dp_mode_none_requires_all_parallel_dims_one(parallel_kwargs):
    dataset = type("_D", (), {"__len__": lambda self: 8, "length": 8})()
    single = create_train_config(dataset, "unused", device="cpu")
    validate_parallel_plan(single)

    multi = create_train_config(
        dataset, "unused", device="cpu", parallel=ParallelConfig(**parallel_kwargs)
    )
    with pytest.raises(ValueError, match="all parallel dimensions to be 1"):
        validate_parallel_plan(multi)
