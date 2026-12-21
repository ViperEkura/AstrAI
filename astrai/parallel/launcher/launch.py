"""Process launcher strategies and child-process lifecycle management."""

import ctypes
import logging
import os
import signal
import sys
import time
from abc import ABC, abstractmethod
from typing import Callable, Dict, Optional

import torch.distributed as dist
import torch.multiprocessing as mp

from astrai.logging import setup_logging
from astrai.parallel.comm.dist import find_free_port, setup_parallel
from astrai.signal_handler import (
    clear_stop_signal,
    install_early_signal_handlers,
    received_stop_signal,
)

logger = logging.getLogger(__name__)

# Rank processes get this long to honour a termination signal before the
# launcher force-kills them; the same budget bounds the launcher's own cleanup.
SHUTDOWN_GRACE_SECONDS = 30.0


def die_with_parent() -> None:
    """SIGTERM this rank when the launching process disappears."""
    if not sys.platform.startswith("linux"):
        return
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except OSError:
        return
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGTERM)


def follow_parent(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: tie a worker's life to its training rank."""
    die_with_parent()


def _reap(processes, grace: float) -> None:
    """Join rank processes, force-killing any that outlive the grace period."""
    deadline = time.monotonic() + grace
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            logger.warning(
                "Rank %s did not exit within %.0fs, killing it", process.pid, grace
            )
            process.kill()
            process.join()


def _run_single_rank(
    rank: int,
    world_size: int,
    backend: str,
    master_addr: str,
    master_port: str,
    device_type: str,
    func: Callable,
    kwargs: Dict,
    process_group_timeout: Optional[float] = None,
    child: bool = False,
):
    setup_logging()
    install_early_signal_handlers()
    if child:
        os.environ["ASTRAI_RANK_CHILD"] = "1"
        die_with_parent()
    with setup_parallel(
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        backend=backend,
        master_addr=master_addr,
        master_port=master_port,
        device_type=device_type,
        process_group_timeout=process_group_timeout,
    ):
        func(**kwargs)


class LaunchStrategy(ABC):
    """Strategy for launching a function in a distributed context."""

    def __init__(
        self,
        world_size: int,
        backend: str,
        master_addr: str,
        master_port: str,
        device_type: str,
        start_method: str,
        process_group_timeout: Optional[float] = None,
    ):
        self.world_size = world_size
        self.backend = backend
        self.master_addr = master_addr
        self.master_port = master_port
        self.device_type = device_type
        self.start_method = start_method
        self.process_group_timeout = process_group_timeout

    @abstractmethod
    def launch(self, func: Callable, **kwargs):
        raise NotImplementedError


class TorchrunStrategy(LaunchStrategy):
    """External orchestrator (torchrun, SLURM, K8s) — env vars pre-set."""

    def launch(self, func: Callable, **kwargs):
        install_early_signal_handlers()
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        with setup_parallel(
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            backend=self.backend,
            master_addr=os.environ.get("MASTER_ADDR", self.master_addr),
            master_port=os.environ.get("MASTER_PORT", self.master_port),
            device_type=self.device_type,
            process_group_timeout=self.process_group_timeout,
        ):
            func(**kwargs)


class LocalStrategy(LaunchStrategy):
    """Local launcher — single-process or mp.start_processes."""

    def launch(self, func: Callable, **kwargs):
        args = (
            self.world_size,
            self.backend,
            self.master_addr,
            self.master_port,
            self.device_type,
            func,
            kwargs,
            self.process_group_timeout,
        )

        if self.world_size == 1:
            _run_single_rank(0, *args, False)
            return

        install_early_signal_handlers()
        ctx = mp.start_processes(
            _run_single_rank,
            args=(*args, True),
            nprocs=self.world_size,
            start_method=self.start_method,
            join=False,
        )

        parent_stop_signal: Optional[int] = received_stop_signal()
        parent_forwarded = False
        original_handlers = {}

        def _parent_handler(signum, frame):
            # Keep the signal handler lock-free and idempotent: defer logging
            # and child forwarding to the main join loop so echoed rank signals
            # cannot cause a SIGTERM storm or re-enter logging locks.
            nonlocal parent_stop_signal
            if parent_stop_signal is None:
                parent_stop_signal = signum

        for sig in (signal.SIGTERM, signal.SIGINT):
            prev = signal.signal(sig, _parent_handler)
            if prev not in (signal.SIG_DFL, signal.SIG_IGN, None, _parent_handler):
                original_handlers[sig] = prev

        def _forward_stop_once() -> None:
            nonlocal parent_forwarded
            if parent_stop_signal is None or parent_forwarded:
                return
            parent_forwarded = True
            sig = signal.Signals(parent_stop_signal)
            logger.warning(
                "Parent (pid=%d) received %s, forwarding to children...",
                os.getpid(),
                sig.name,
            )
            for p in ctx.processes:
                if p.is_alive():
                    p.terminate()

        try:
            # Keep joining after a stop signal: a rank may need more than the
            # failure-cleanup grace period to finish its step and checkpoint.
            # A failed rank still makes join raise and enters bounded cleanup.
            while True:
                _forward_stop_once()
                if ctx.join(timeout=0.2, grace_period=SHUTDOWN_GRACE_SECONDS):
                    break
            _forward_stop_once()
        except BaseException as exc:
            if isinstance(exc, mp.ProcessRaisedException):
                logger.error(
                    "Rank %d (pid=%d) raised an exception; terminating sibling ranks...",
                    exc.error_index,
                    exc.error_pid,
                )
            elif isinstance(exc, mp.ProcessExitedException):
                logger.error(
                    "Rank %d (pid=%d) exited abnormally (code=%s, signal=%s); "
                    "terminating sibling ranks...",
                    exc.error_index,
                    exc.error_pid,
                    exc.exit_code,
                    exc.signal_name,
                )
            else:
                logger.warning(
                    "Parent received unexpected exception, terminating children..."
                )
            for p in ctx.processes:
                if p.is_alive():
                    p.terminate()
            raise
        finally:
            for sig, handler in original_handlers.items():
                signal.signal(sig, handler)
            clear_stop_signal()
            _reap(ctx.processes, SHUTDOWN_GRACE_SECONDS)

        if parent_stop_signal is not None:
            raise SystemExit(128 + parent_stop_signal)


def _is_external_launcher() -> bool:
    """Whether an external launcher (torchrun/elastic/manual env) started us."""
    if dist.is_torchelastic_launched():
        return True
    if "LOCAL_WORLD_SIZE" in os.environ:
        return True
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return True
    return False


def spawn_parallel_fn(
    func: Callable,
    world_size: int,
    backend: str = "nccl",
    master_addr: str = "localhost",
    master_port: Optional[str] = None,
    device_type: str = "cuda",
    start_method: str = "spawn",
    process_group_timeout: Optional[float] = None,
    **kwargs,
):
    if master_port is None:
        master_port = find_free_port()
    if _is_external_launcher():
        strategy = TorchrunStrategy(
            world_size,
            backend,
            master_addr,
            master_port,
            device_type,
            start_method,
            process_group_timeout,
        )
    else:
        strategy = LocalStrategy(
            world_size,
            backend,
            master_addr,
            master_port,
            device_type,
            start_method,
            process_group_timeout,
        )
    strategy.launch(func, **kwargs)
