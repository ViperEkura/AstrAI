"""Per-batch sampling metadata, steady-state decode cache, and timing helper."""

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, List, Optional

import torch
from torch import Tensor

from astrai.inference.caps import BlockCap
from astrai.inference.interface import ExecutionRequest
from astrai.inference.worker.sampler import BlockCapBatchState, SamplingMeta

logger = logging.getLogger(__name__)


@contextmanager
def timed(label: str, log: Optional[logging.Logger] = None):
    """GPU-precise timer via CUDA events; falls back to perf_counter on CPU."""
    log = log or logger
    if not log.isEnabledFor(logging.DEBUG):
        yield
        return
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
    else:
        tic = time.perf_counter()
    yield
    if use_cuda:
        end.record()
        torch.cuda.synchronize()
        elapsed_ms = start.elapsed_time(end)
    else:
        elapsed_ms = (time.perf_counter() - tic) * 1000
    log.debug("%s %.2fms", label, elapsed_ms)


@dataclass
class SamplingBatchInfo:
    """Per-batch sampling parameters, cached across decode steps.

    Sampling params are constant for a given ordered request set, so they are
    built once (pinned-memory async H2D) and reused until the request set
    changes.  ``top_ks`` is int32 to match the native consumers.

    ``meta`` holds the host-resolved facts (greedy, active filters) derived
    from the same request attributes, so steady-state decode avoids
    re-probing device tensors every step.
    """

    temperatures: Tensor  # float32 [B]
    top_ks: Tensor  # int32  [B]
    top_ps: Tensor  # float32 [B]
    freq_penalties: Tensor  # float32 [B]
    meta: SamplingMeta


@dataclass
class DecodeSteadyState:
    """Cached decode metadata for the steady-state case.

    When the same ordered request set decodes one token per step, sampling
    params and request signature are reused; only positions advance by 1.
    ``last_tokens`` keeps that step's sampled ids on-device so the next
    step with an unchanged signature can fill ``input_ids`` via a
    device-to-device copy.
    """

    task_sig: Any
    sampling_info: SamplingBatchInfo
    last_tokens: Optional[Tensor] = None
    cap_state: Optional[BlockCapBatchState] = None


def _build_sampling_batch_info(
    requests: List[ExecutionRequest], device
) -> SamplingBatchInfo:
    pin = str(device).startswith("cuda")
    freq_list = [t.sampling.frequency_penalty for t in requests]
    temps = [t.sampling.temperature for t in requests]
    top_ks = [t.sampling.top_k for t in requests]
    top_ps = [t.sampling.top_p for t in requests]
    freq_penalties = torch.tensor(freq_list, dtype=torch.float32, pin_memory=pin).to(
        device, non_blocking=True
    )
    # Host-side any()/all(): the values came from the request list, so checking
    # them on device would force a synchronize right after the non-blocking
    # H2D copies — draining whatever prefill work is still queued
    # (measured 0.6 s stall at batch 128).
    meta = SamplingMeta(
        greedy=all(t == 0.0 for t in temps),
        has_greedy=0.0 in temps,
        any_temp_not_one=any(t != 1.0 for t in temps),
        max_top_k=max(top_ks, default=0),
        any_topp_lt1=any(tp < 1.0 for tp in top_ps),
        has_freq=any(f != 0.0 for f in freq_list),
        has_caps=any(bool(t.sampling.caps) for t in requests),
        has_custom_caps=any(
            not isinstance(c, BlockCap) for t in requests for c in t.sampling.caps
        ),
    )
    temperatures = torch.tensor(temps, dtype=torch.float32, pin_memory=pin).to(
        device, non_blocking=True
    )
    top_ks_t = torch.tensor(top_ks, dtype=torch.int32, pin_memory=pin).to(
        device, non_blocking=True
    )
    top_ps_t = torch.tensor(top_ps, dtype=torch.float32, pin_memory=pin).to(
        device, non_blocking=True
    )
    return SamplingBatchInfo(
        temperatures=temperatures,
        top_ks=top_ks_t,
        top_ps=top_ps_t,
        freq_penalties=freq_penalties,
        meta=meta,
    )
