"""CPU regressions for async-signal-safe graceful stop and launcher dedup."""

import logging
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import astrai.signal_handler as sh
from astrai.trainer.context import TrainContext


def _make_context() -> TrainContext:
    return TrainContext(config=SimpleNamespace(), model_config=None)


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
    script = tmp_path / "run_ranks.py"
    script.write_text(
        f"""
import logging
import time
from pathlib import Path
import torch
from astrai.logging import setup_logging
from astrai.parallel.setup import agree_stop, find_free_port, get_rank, spawn_parallel_fn
from astrai.signal_handler import flush_stop_log, received_stop_signal, register_signal_handlers, unregister_signal_handlers

class _MiniCtx:
    def __init__(self):
        self._stop_signal = None
    @property
    def stop_requested(self):
        return self._stop_signal is not None
    def request_stop(self):
        self._stop_signal = 15
    def request_stop_from_signal(self, sig):
        if self._stop_signal is None:
            self._stop_signal = sig

def worker():
    setup_logging("INFO")
    ctx = _MiniCtx()
    register_signal_handlers(ctx)
    try:
        if get_rank() == 0:
            Path({str(ready_file)!r}).write_text("ready")
        log = logging.getLogger("astrai.test_graceful")
        for step in range(200):
            # Exercise logging concurrently with incoming SIGTERM to catch deadlocks.
            if step % 2 == 0:
                log.info("rank=%d step=%d", get_rank(), step)
            flush_stop_log()
            if agree_stop(ctx.stop_requested, torch.device("cpu")):
                flush_stop_log()
                break
            time.sleep(0.02)
    finally:
        unregister_signal_handlers()

if __name__ == "__main__":
    setup_logging("INFO")
    spawn_parallel_fn(
        worker,
        backend="gloo",
        world_size=4,
        master_addr="127.0.0.1",
        master_port=find_free_port(),
        device_type="cpu",
        process_group_timeout=15.0,
    )
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.getcwd()
    proc = subprocess.Popen(
        [sys.executable, str(script)],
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
