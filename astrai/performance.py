"""Shared CUDA timing and interleaved sampling for benchmark scripts."""

from __future__ import annotations

import gc
import math
import statistics
from typing import Callable, Dict, Hashable, List, TypeVar

import torch

_Key = TypeVar("_Key", bound=Hashable)


def time_operation(operation: Callable[[], torch.Tensor], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def summarize(values: List[float]) -> Dict[str, float]:
    ordered = sorted(values)
    return {
        "median_ms": statistics.median(ordered),
        "p90_ms": ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)],
    }


def measure_operations(
    operations: Dict[_Key, Callable[[], torch.Tensor]],
    *,
    warmup: int,
    iterations: int,
    trials: int,
) -> Dict[_Key, List[float]]:
    for operation in operations.values():
        for _ in range(warmup):
            operation()
    torch.cuda.synchronize()

    samples: Dict[_Key, List[float]] = {name: [] for name in operations}
    order = tuple(operations)
    # A-B-B-A (or A-B-C-C-B-A) balances cache, clock, and temperature drift.
    for _ in range(trials):
        for name in (*order, *reversed(order)):
            samples[name].append(time_operation(operations[name], iterations))
    return samples


def capture_cuda_graph(
    operation: Callable[[], object], *, warmup: int = 3
) -> Callable[[], torch.cuda.CUDAGraph]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            operation()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operation()

    def replay() -> torch.cuda.CUDAGraph:
        graph.replay()
        return graph

    return replay


def peak_memory_mb(
    operation: Callable[[], object], *, collect: bool = False, empty_cache: bool = False
) -> float:
    if collect:
        gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = operation()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    if empty_cache:
        torch.cuda.empty_cache()
    return peak / 2**20
