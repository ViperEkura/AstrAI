from datetime import timedelta
from typing import Optional, Tuple

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from astrai.extension import KERNEL_NAMES, is_available

CUDA_AVAIL = torch.cuda.is_available()
KERNEL_AVAIL = CUDA_AVAIL and all(is_available(k) for k in KERNEL_NAMES)
FP8_AVAIL = (
    CUDA_AVAIL
    and is_available("quantize")
    and torch.cuda.get_device_capability() >= (8, 9)
)
skip_no_cuda = pytest.mark.skipif(not CUDA_AVAIL, reason="CUDA not available")


def requires_kernel(
    *ops: str, min_cc: Optional[Tuple[int, int]] = None, reason: Optional[str] = None
):
    ok = CUDA_AVAIL and all(is_available(op) for op in ops)
    if ok and min_cc is not None:
        ok = torch.cuda.get_device_capability() >= min_cc
    if reason is None:
        suffix = f" (SM{min_cc[0] * 10 + min_cc[1]}+)" if min_cc is not None else ""
        reason = f"CUDA + {'+'.join(ops)} extension required{suffix}"
    return pytest.mark.skipif(not ok, reason=reason)


def requires_nccl(world_size=2):
    return pytest.mark.skipif(
        not CUDA_AVAIL
        or not dist.is_nccl_available()
        or torch.cuda.device_count() < world_size,
        reason=f"NCCL and {world_size} CUDA devices required",
    )


skip_no_multi_device = requires_nccl(2)
skip_no_kernel = pytest.mark.skipif(not KERNEL_AVAIL, reason="CUDA kernels not built")
skip_no_fp8 = pytest.mark.skipif(
    not FP8_AVAIL,
    reason="fused FP8 MMA requires a built kernel and compute capability 8.9+",
)


def _dist_worker_trampoline(
    rank, world_size, backend, rdzv, timeout, single_thread, fn, args
):
    if single_thread:
        torch.set_num_threads(1)
    if backend == "nccl":
        torch.cuda.set_device(rank)
    kwargs = {
        "backend": backend,
        "init_method": rdzv,
        "world_size": world_size,
        "rank": rank,
    }
    if timeout is not None:
        kwargs["timeout"] = timeout
    dist.init_process_group(**kwargs)
    try:
        fn(rank, *args)
    finally:
        dist.destroy_process_group()


def run_distributed(
    worker,
    tmp_path,
    *,
    nprocs: int = 2,
    backend: str = "gloo",
    name: str = "rdzv",
    args=(),
    timeout: Optional[timedelta] = None,
    single_thread: bool = False,
):
    """Spawn *nprocs* ranks inside a managed process group and run ``worker(rank, *args)``."""
    rdzv = (tmp_path / name).as_uri()
    mp.spawn(
        _dist_worker_trampoline,
        args=(nprocs, backend, rdzv, timeout, single_thread, worker, args),
        nprocs=nprocs,
        join=True,
    )
