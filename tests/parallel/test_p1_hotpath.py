"""Unit tests for P1 distributed hot-path optimizations and config knobs."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from astrai.config import CPConfig, DPConfig
from astrai.parallel.comm.dist import _STOP_FLAG_BUFFERS, agree_stop
from astrai.parallel.runtime.dp import build_fsdp_mp_policy
from astrai.parallel.runtime.engine import GradAccumSchedule, NoneExecutor
from astrai.trainer.callbacks.metrics import MetricCallback
from astrai.trainer.strategy.supervised import SEQStrategy
from tests.support.models import make_seeded_gqa_model


def test_dp_reduce_dtype_config_and_mp_policy():
    assert DPConfig().reduce_dtype is None
    assert (
        DPConfig(mode="fsdp", size=2, reduce_dtype="bfloat16").reduce_dtype
        == "bfloat16"
    )
    with pytest.raises(ValueError, match="reduce_dtype"):
        DPConfig(mode="fsdp", size=2, reduce_dtype="int8")

    # Default inherits master_dtype=float32.
    p_default = build_fsdp_mp_policy("bfloat16", "float32")
    assert p_default is not None
    assert p_default.param_dtype == torch.bfloat16
    assert p_default.reduce_dtype == torch.float32

    # Explicit BF16 reduce_dtype with FP32 master still keeps BF16 compute!
    p_bf16 = build_fsdp_mp_policy("bfloat16", "float32", reduce_dtype="bfloat16")
    assert p_bf16 is not None
    assert p_bf16.param_dtype == torch.bfloat16
    assert p_bf16.reduce_dtype == torch.bfloat16

    # Pure FP32 compute + master + reduce needs no MixedPrecisionPolicy.
    assert build_fsdp_mp_policy("float32", "float32", reduce_dtype="float32") is None


def test_cp_config_load_balance_default_and_override():
    assert CPConfig().load_balance is False
    assert CPConfig(size=2, load_balance=True).load_balance is True


def test_grad_accum_defers_metric_sync_until_step_end():
    model = make_seeded_gqa_model(torch.device("cpu"))
    strategy = SEQStrategy(model, "cpu")
    executor = NoneExecutor(grad_accum_steps=2, grad_accum_dtype="model")
    schedule = GradAccumSchedule(executor)

    vocab = model.config.backbone.vocab_size
    torch.manual_seed(7)
    chunks = [
        (
            {
                "input_ids": torch.randint(0, vocab, (1, 8)),
                "target_ids": torch.randint(0, vocab, (1, 8)),
            },
            1,
        )
        for _ in range(2)
    ]

    # Direct strategy call still returns Python floats for external callers.
    direct = strategy(chunks[0][0])
    assert isinstance(direct["metrics"]["loss"], float)
    assert isinstance(direct["normalizer"], float)
    assert not strategy._defer_metric_sync

    # Inside defer_metric_sync, scalars stay as detached tensors on device.
    with strategy.defer_metric_sync():
        deferred = strategy(chunks[0][0])
        assert isinstance(deferred["metrics"]["loss"], torch.Tensor)
        assert isinstance(deferred["normalizer"], torch.Tensor)
    assert not strategy._defer_metric_sync

    # Full GradAccumSchedule step returns standard Python float metrics.
    loss, metrics = schedule.step(model, strategy, chunks)
    assert isinstance(loss, float) and loss > 0.0
    assert isinstance(metrics["loss"], float)
    assert isinstance(metrics["task_loss"], float)


def test_metric_callback_skips_redundant_dp_reduce_for_pre_reduced_metrics(monkeypatch):
    reduce_calls = []

    class _FakeTopology:
        def reduce_mean(self, tensor):
            reduce_calls.append(tensor.clone())
            return tensor

    monkeypatch.setattr(
        "astrai.trainer.callbacks.metrics.dist.is_initialized", lambda: True
    )
    monkeypatch.setattr(
        "astrai.trainer.callbacks.metrics.get_current_device", lambda: "cpu"
    )

    cb = MetricCallback(metrics=["loss", "lr", "grad_norm"])
    ctx = SimpleNamespace(
        dp_size=2,
        topology=_FakeTopology(),
        loss=1.5,
        grad_norm=0.4,
        val_loss=None,
        metrics={"loss": 1.5, "task_loss": 1.5},
        optimizer=SimpleNamespace(param_groups=[{"lr": 3e-4}]),
        strategy=SimpleNamespace(_moe_metrics={}),
        config=SimpleNamespace(rollout=SimpleNamespace(mode="sync")),
    )

    out = cb._metrics(ctx, ["loss", "lr", "grad_norm"])
    assert reduce_calls == []
    assert out["loss"] == pytest.approx(1.5)
    assert out["lr"] == pytest.approx(3e-4)
    assert out["grad_norm"] == pytest.approx(0.4)

    # MoE routing diagnostics are rank-local and MUST still be reduced.
    ctx.strategy._moe_metrics = {"router_entropy": 2.0}
    out_moe = cb._metrics(ctx, ["loss", "router_entropy"])
    assert len(reduce_calls) == 1
    assert out_moe["router_entropy"] == pytest.approx(2.0)

    # async_round rollout metrics are rank-local and MUST still be reduced.
    reduce_calls.clear()
    ctx.config.rollout.mode = "async_round"
    ctx.strategy._moe_metrics = {}
    out_async = cb._metrics(ctx, ["loss"])
    assert len(reduce_calls) == 1
    assert out_async["task_loss"] == pytest.approx(1.5)


def test_scale_gradients_skips_unit_factor_and_scales_otherwise():
    model = nn.Linear(4, 4, bias=False)
    model.weight.grad = torch.ones_like(model.weight)
    executor = NoneExecutor(grad_accum_steps=1, grad_accum_dtype="model")

    executor.scale_gradients(model, 1.0)
    torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight))

    executor.scale_gradients(model, 0.25)
    torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 0.25))


def test_agree_stop_reuses_device_buffer(monkeypatch):
    seen_ids = []

    def _fake_all_reduce(tensor, op=None):
        seen_ids.append(id(tensor))

    monkeypatch.setattr("astrai.parallel.comm.dist.dist.is_available", lambda: True)
    monkeypatch.setattr("astrai.parallel.comm.dist.dist.is_initialized", lambda: True)
    monkeypatch.setattr("astrai.parallel.comm.dist.dist.get_world_size", lambda: 2)
    monkeypatch.setattr("astrai.parallel.comm.dist.dist.all_reduce", _fake_all_reduce)

    _STOP_FLAG_BUFFERS.clear()
    assert agree_stop(False, "cpu") is False
    assert agree_stop(True, torch.device("cpu")) is True
    assert len(seen_ids) == 2 and seen_ids[0] == seen_ids[1]
