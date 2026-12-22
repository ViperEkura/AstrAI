"""Tests for universal tensor_ops primitives, DTensor metrics, and standalone CP reduction."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from astrai.parallel import (
    NoneExecutor,
    ParallelTopology,
    full_tensor,
    global_grad_norm,
    local_view,
    slice_into_local,
    wrap_like,
)
from astrai.parallel.runtime.engine import GradAccumSchedule
from astrai.trainer.callbacks.metric_util import GradSNRTracker, grad_norm
from tests.support.capabilities import run_distributed


def test_tensor_ops_plain_tensors():
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert local_view(t) is t
    assert wrap_like(t, None) is t
    assert wrap_like(t, t) is t
    assert full_tensor(t) is t
    copied = full_tensor(t, copy=True)
    assert copied is not t and torch.equal(copied, t)

    sliced = slice_into_local(t, t, dtype=torch.bfloat16)
    assert sliced.dtype == torch.bfloat16
    torch.testing.assert_close(sliced, t.bfloat16(), atol=0, rtol=0)

    g1 = torch.tensor([3.0, 4.0], dtype=torch.bfloat16)
    g2 = torch.tensor([12.0], dtype=torch.float32)
    norm = global_grad_norm([g1, g2], max_norm=6.5)
    assert norm.item() == pytest.approx(13.0, rel=1e-4)
    # Clipped to half magnitude
    assert float(global_grad_norm([g1, g2]).item()) == pytest.approx(6.5, rel=1e-2)


def _worker_dtensor_ops_and_metrics(rank):
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(19)

    w_full = torch.randn(8, 6, dtype=torch.float32)
    b_full = torch.randn(6, dtype=torch.float32)
    w_dt = distribute_tensor(w_full.clone(), mesh, [Shard(0)])
    assert local_view(w_dt).shape == (4, 6)

    # wrap_like + full_tensor roundtrip
    doubled = wrap_like(local_view(w_dt) * 2.0, w_dt)
    assert isinstance(doubled, DTensor)
    torch.testing.assert_close(
        full_tensor(doubled, device="cpu", copy=True), w_full * 2.0
    )

    # slice_into_local (raw and wrapped)
    local_raw = slice_into_local(w_full, w_dt, dtype=torch.bfloat16, wrap=False)
    assert not isinstance(local_raw, DTensor) and local_raw.shape == (4, 6)
    torch.testing.assert_close(local_raw, local_view(w_dt).bfloat16(), atol=0, rtol=0)
    local_wrapped = slice_into_local(w_full, w_dt, dtype=torch.float32, wrap=True)
    assert isinstance(local_wrapped, DTensor)
    torch.testing.assert_close(full_tensor(local_wrapped), w_full)

    # Heterogeneous model: sharded DTensor weight + plain tensor bias
    model = nn.Module()
    model.weight = nn.Parameter(w_dt)
    model.bias = nn.Parameter(b_full.clone())

    g_w_full = torch.randn(8, 6, dtype=torch.float32)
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

    # GradSNRTracker samples local shard coordinates cleanly and survives save/load
    tracker = GradSNRTracker(beta=0.5, max_samples=16)
    for step in range(1, 5):
        model.weight.grad = distribute_tensor(
            g_w_full * (1.0 + 0.1 * step), mesh, [Shard(0)]
        )
        model.bias.grad = g_b_full * (1.0 + 0.1 * step)
        tracker.stage(model, step_span=1)
        tracker.commit(step)
    assert tracker.snr is not None
    restored = GradSNRTracker(beta=0.5, max_samples=16)
    restored.load_state_dict(tracker.state_dict())
    assert restored.snr == pytest.approx(tracker.snr, rel=1e-6)


def test_dtensor_ops_and_metrics_distributed(tmp_path):
    run_distributed(
        _worker_dtensor_ops_and_metrics,
        tmp_path,
        nprocs=2,
        backend="gloo",
        name="rdzv_tensor_ops",
        single_thread=True,
    )


def _worker_standalone_cp_none_executor(rank):
    topology = ParallelTopology(world_size=2, cp_size=2, device_type="cpu")
    assert topology.dp_size == 1 and topology.cp_size == 2 and topology.dp_cp_size == 2

    torch.manual_seed(7)
    model = nn.Linear(4, 2, bias=False)
    ref_model = nn.Linear(4, 2, bias=False)
    ref_model.load_state_dict(model.state_dict())

    x_full = torch.randn(2, 4)
    # Split along batch/sequence across the 2 CP ranks.
    x_local = x_full[rank : rank + 1]

    class _FakeCP:
        size = 2

        def evaluate_token_mean(self, strategy, batch):
            out = model(x_local).pow(2)
            local_sum = out.sum()
            token_count = torch.tensor(float(out.numel()))
            stats = torch.stack([local_sum.detach().float(), token_count])
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=topology.cp_group)
            mean = (stats[0] / stats[1]).detach()
            scaled = local_sum * (self.size / stats[1])
            return {
                "loss": scaled,
                "metrics": {"task_loss": float(mean.item())},
                "normalizer": float(stats[1].item()),
            }

    schedule = GradAccumSchedule(
        NoneExecutor(grad_accum_steps=1),
        topology=topology,
        cp=_FakeCP(),
    )
    loss, _ = schedule.step(model, strategy=SimpleNamespace(), chunks=[({}, 1)])

    ref_loss = ref_model(x_full).pow(2).mean()
    ref_loss.backward()

    assert loss == pytest.approx(float(ref_loss.item()), rel=1e-5)
    torch.testing.assert_close(
        model.weight.grad, ref_model.weight.grad, atol=1e-5, rtol=1e-5
    )


def test_standalone_cp_with_none_executor_reduces_cp_grads(tmp_path):
    run_distributed(
        _worker_standalone_cp_none_executor,
        tmp_path,
        nprocs=2,
        backend="gloo",
        name="rdzv_cp_none",
        single_thread=True,
    )
