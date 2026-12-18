"""CPU regressions for async-signal-safe graceful stop and launcher dedup."""

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import astrai.signal_handler as sh
from astrai.logging import setup_logging
from astrai.parallel import get_rank, spawn_parallel_fn
from astrai.parallel.comm import agree_stop, find_free_port
from astrai.trainer.context import TrainContext


def _make_context() -> TrainContext:
    return TrainContext(config=SimpleNamespace(), model_config=None)


def _sigterm_worker(ready_path: str) -> None:
    setup_logging("INFO")
    ctx = _make_context()
    sh.register_signal_handlers(ctx)
    try:
        if get_rank() == 0:
            Path(ready_path).write_text("ready", encoding="utf-8")
        log = logging.getLogger("astrai.test_graceful")
        for step in range(200):
            # Exercise logging concurrently with incoming SIGTERM to catch deadlocks.
            if step % 2 == 0:
                log.info("rank=%d step=%d", get_rank(), step)
            sh.flush_stop_log()
            if agree_stop(ctx.stop_requested, torch.device("cpu")):
                sh.flush_stop_log()
                break
            time.sleep(0.02)
    finally:
        sh.unregister_signal_handlers()


def _run_sigterm_launcher(ready_path: str) -> None:
    setup_logging("INFO")
    spawn_parallel_fn(
        _sigterm_worker,
        backend="gloo",
        world_size=4,
        master_addr="127.0.0.1",
        master_port=find_free_port(),
        device_type="cpu",
        process_group_timeout=15.0,
        ready_path=ready_path,
    )


def test_early_handler_is_lock_free_and_defers_logging(monkeypatch, caplog):
    context = _make_context()
    sh.unregister_signal_handlers()
    sh.register_signal_handlers(context)
    kills = []
    monkeypatch.setattr(sh.envs, "ASTRAI_RANK_CHILD", True)
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))

    def forbid_log(*args, **kwargs):
        raise AssertionError("signal handler must not call logger")

    monkeypatch.setattr(sh.logger, "warning", forbid_log)
    try:
        sh._early_handler(signal.SIGTERM, None)
        sh._early_handler(signal.SIGTERM, None)
        assert context.stop_requested is True
        assert sh.received_stop_signal() == signal.SIGTERM
        assert len(kills) == 1
    finally:
        monkeypatch.undo()

    with caplog.at_level(logging.WARNING, logger="astrai.signal_handler"):
        sh.flush_stop_log()
        sh.flush_stop_log()
    assert len(caplog.records) == 1
    assert "Received SIGTERM" in caplog.records[0].message
    sh.unregister_signal_handlers()


def test_signal_during_init_marks_context_on_register(caplog):
    context = _make_context()
    sh.unregister_signal_handlers()
    sh._early_handler(signal.SIGTERM, None)
    with caplog.at_level(logging.WARNING, logger="astrai.signal_handler"):
        sh.register_signal_handlers(context)
    assert context.stop_requested is True
    assert any("Received SIGTERM" in r.message for r in caplog.records)
    assert any("initialization" in r.message for r in caplog.records)
    sh.unregister_signal_handlers()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGTERM multiprocess test")
def test_spawn_launcher_forwards_sigterm_once_without_storm(tmp_path):
    """End-to-end 4-rank gloo test: parent SIGTERM stops all ranks cleanly once."""
    ready_file = tmp_path / "ready"
    repo_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_root
    )
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), str(ready_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    try:
        deadline = time.monotonic() + 20.0
        while not ready_file.exists():
            if proc.poll() is not None:
                out, _ = proc.communicate(timeout=5)
                raise AssertionError(f"Child exited early ({proc.returncode}):\n{out}")
            assert time.monotonic() < deadline, "Timed out waiting for ranks to start"
            time.sleep(0.05)

        os.kill(proc.pid, signal.SIGTERM)
        out, _ = proc.communicate(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert proc.returncode == 128 + signal.SIGTERM, out
    assert out.count("forwarding to children...") == 1, out
    assert out.count("Received SIGTERM") == 4, out


if __name__ == "__main__":
    _run_sigterm_launcher(sys.argv[1])
