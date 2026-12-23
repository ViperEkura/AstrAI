"""Tests for PP OOM cleanup, crash-time checkpoint skip, and launcher error logging."""

import gc
import logging
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.multiprocessing as mp
from torch import nn

from astrai.parallel.launcher.launch import LocalStrategy
from astrai.parallel.runtime.pipe.engine import PipelineUpdate
from astrai.trainer.callbacks.checkpoint import CheckpointCallback
from astrai.trainer.context.state import TrainContext
from astrai.trainer.session import TrainSession


def _make_context(**overrides):
    defaults = dict(
        model=MagicMock(),
        optimizer_steps_completed=42,
        consumed_samples=128,
        epoch=1,
        executor=SimpleNamespace(use_distributed=True),
        rollout=None,
    )
    defaults.update(overrides)
    return TrainContext(**defaults)


def test_checkpoint_callback_skips_sync_save_on_failure():
    cb = CheckpointCallback(save_dir="/tmp/unused", interval=10)
    cb._save_checkpoint = MagicMock()

    failed_ctx = _make_context(failed_exception=torch.OutOfMemoryError("oom"))
    cb.on_shutdown(failed_ctx)
    cb.on_train_end(failed_ctx)
    cb._save_checkpoint.assert_not_called()

    # Graceful shutdown (no exception) still persists checkpoint.
    graceful_ctx = _make_context(failed_exception=None)
    cb.on_shutdown(graceful_ctx)
    cb._save_checkpoint.assert_called_once_with(graceful_ctx)


def test_train_session_oom_cleanup_and_logs_context(tmp_path, monkeypatch, caplog):
    ctx = _make_context()
    cb = CheckpointCallback(save_dir=str(tmp_path), interval=10)
    cb._save_checkpoint = MagicMock()

    def call_callbacks(name, context):
        method = getattr(cb, name, None)
        if method is not None:
            method(context)

    barrier_mock = MagicMock()
    monkeypatch.setattr("astrai.trainer.session.dist.barrier", barrier_mock)
    monkeypatch.setattr("astrai.trainer.session.dist.is_initialized", lambda: False)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(torch.OutOfMemoryError, match="step 42 oom"):
            with TrainSession(lambda: ctx, call_callbacks):
                raise torch.OutOfMemoryError("step 42 oom")

    assert ctx.is_oom_failure is True
    ctx.model.zero_grad.assert_called_once_with(set_to_none=True)
    cb._save_checkpoint.assert_not_called()
    barrier_mock.assert_not_called()
    assert "Training failed on rank 0 (step=42, epoch=1): step 42 oom" in caplog.text


def test_pipeline_update_oom_releases_buffers_and_logs_context(monkeypatch, caplog):
    held_refs: list[weakref.ReferenceType] = []

    class _OOMOnSecondForward(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4, 4))
            self.calls = 0

        def forward(self, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise torch.OutOfMemoryError("simulated PP OOM")
            hidden = self.weight.sum() * torch.ones(1, 2, 4)
            aux = self.weight.sum() * torch.ones(1)
            held_refs.append(weakref.ref(hidden))
            held_refs.append(weakref.ref(aux))
            return {"hidden_states": hidden, "aux_loss": aux}

    model = _OOMOnSecondForward()
    model.weight.grad = torch.ones_like(model.weight)

    update = object.__new__(PipelineUpdate)
    update.model = model
    update.stage = SimpleNamespace(total_moe_layers=0, local_moe_layers=0)
    update.executor = None
    update.dp = None
    update.pp = None
    update.index = 0
    update.num_stages = 2
    update.first = True
    update.last = False
    update.hidden_size = 4
    update.device = torch.device("cpu")
    update.moe_aux_loss_coef = 0.01
    update.p2p = SimpleNamespace(send_forward=lambda _t: None)
    update._is_fsdp = True
    update.gradients = None

    fsdp_sync_calls: list[bool] = []
    monkeypatch.setattr(
        "astrai.parallel.runtime.pipe.engine._set_fsdp_grad_sync",
        lambda _model, enabled: fsdp_sync_calls.append(enabled),
    )
    monkeypatch.setattr(
        "astrai.parallel.runtime.pipe.engine.dist.is_initialized",
        lambda: False,
    )

    chunks = [
        ({"input_ids": torch.zeros(1, 2, dtype=torch.long)}, 1),
        ({"input_ids": torch.zeros(1, 2, dtype=torch.long)}, 1),
    ]
    strategy = SimpleNamespace(moe_aux_loss_coef=0.01)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(torch.OutOfMemoryError, match="simulated PP OOM"):
            update.forward_backward(strategy, chunks)

    gc.collect()
    assert model.weight.grad is None
    assert len(held_refs) == 2
    assert all(ref() is None for ref in held_refs)
    assert fsdp_sync_calls == [True]
    assert "CUDA OOM in PP 1F1B (rank=0, pp_stage=0/2, op=forward, mb=1" in caplog.text


@pytest.mark.parametrize(
    ("exc", "expected_log"),
    [
        (
            mp.ProcessRaisedException(
                "OutOfMemoryError: CUDA out of memory", error_index=3, error_pid=9999
            ),
            "Rank 3 (pid=9999) raised an exception; terminating sibling ranks...",
        ),
        (
            mp.ProcessExitedException(
                "process 2 terminated with signal SIGKILL",
                error_index=2,
                error_pid=8888,
                exit_code=-9,
                signal_name="SIGKILL",
            ),
            "Rank 2 (pid=8888) exited abnormally (code=-9, signal=SIGKILL); "
            "terminating sibling ranks...",
        ),
    ],
)
def test_local_strategy_logs_failing_rank_from_mp_exception(
    monkeypatch, caplog, exc, expected_log
):
    alive_sibling = MagicMock()
    alive_sibling.is_alive.return_value = True
    dead_rank = MagicMock()
    dead_rank.is_alive.return_value = False

    fake_ctx = MagicMock()
    fake_ctx.processes = [dead_rank, alive_sibling]
    fake_ctx.join.side_effect = exc

    monkeypatch.setattr(
        "astrai.parallel.launcher.launch.mp.start_processes",
        lambda *args, **kwargs: fake_ctx,
    )
    monkeypatch.setattr(
        "astrai.parallel.launcher.launch.install_early_signal_handlers",
        lambda: None,
    )
    monkeypatch.setattr(
        "astrai.parallel.launcher.launch.received_stop_signal",
        lambda: None,
    )
    monkeypatch.setattr(
        "astrai.parallel.launcher.launch.clear_stop_signal",
        lambda: None,
    )
    monkeypatch.setattr(
        "astrai.parallel.launcher.launch._reap",
        lambda processes, grace: None,
    )

    strategy = LocalStrategy(
        world_size=2,
        backend="gloo",
        master_addr="127.0.0.1",
        master_port="29500",
        device_type="cpu",
        start_method="spawn",
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(type(exc)):
            strategy.launch(lambda: None)

    assert expected_log in caplog.text
    alive_sibling.terminate.assert_called_once()
    dead_rank.terminate.assert_not_called()
