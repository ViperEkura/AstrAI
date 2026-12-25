"""Distributed process-group initialization and basic rank/collective helpers."""

import os
import socket
from contextlib import contextmanager
from datetime import timedelta
from functools import wraps
from typing import Optional

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_flatten, tree_unflatten


def find_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return str(s.getsockname()[1])


def get_current_device():
    return os.environ["LOCAL_DEVICE"]


def get_world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


@contextmanager
def setup_parallel(
    rank: int,
    world_size: int,
    local_rank: int,
    backend: str = "nccl",
    master_addr: str = "localhost",
    master_port: str = "29500",
    device_type: str = "cuda",
    process_group_timeout: Optional[float] = None,
):

    if dist.is_available() and dist.is_initialized():
        yield dist.group.WORLD
        return

    if world_size <= 1:
        device_id = torch.device(device_type, local_rank)
        os.environ["LOCAL_RANK"] = str(local_rank)
        os.environ["WORLD_SIZE"] = "1"
        os.environ["LOCAL_DEVICE"] = str(device_id)
        yield None
        return

    device_id = torch.device(device_type, local_rank)

    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_DEVICE"] = str(device_id)

    pg_kwargs = dict(rank=rank, world_size=world_size, backend=backend)
    if backend in ("nccl", "ccl"):
        pg_kwargs["device_id"] = device_id
    if process_group_timeout:
        # Bounds how long a stalled collective (dead or wedged peer) can block,
        # which is also the worst-case latency of a graceful stop.
        pg_kwargs["timeout"] = timedelta(seconds=process_group_timeout)

    dist.init_process_group(**pg_kwargs)

    try:
        if backend == "nccl" and torch.cuda.is_available():
            torch.cuda.set_device(device_id)
        elif backend == "ccl" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.set_device(device_id)

        yield dist.group.WORLD
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def only_on_rank(rank, sync=False):
    """
    decorator to run a function only on a specific rank.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            ret_args = None
            if get_rank() == rank:
                ret_args = func(*args, **kwargs)

            if sync and dist.is_available() and dist.is_initialized():
                dist.barrier()

            return ret_args

        return wrapper

    return decorator


_STOP_FLAG_BUFFERS: dict[torch.device, torch.Tensor] = {}


def agree_stop(requested: bool, device) -> bool:
    """Agree on a stop with every rank, so they all leave on the same step."""
    if not (dist.is_available() and dist.is_initialized()):
        return requested
    if dist.get_world_size() == 1:
        return requested
    dev = torch.device(device)
    flag = _STOP_FLAG_BUFFERS.get(dev)
    if flag is None:
        flag = torch.empty((1,), dtype=torch.int32, device=dev)
        _STOP_FLAG_BUFFERS[dev] = flag
    flag.fill_(1 if requested else 0)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def gather_tensor_tree(value, source, device, group):
    """Collect CPU snapshots on rank zero without a full GPU staging buffer."""
    rank = dist.get_rank(group)
    source_rank = dist.get_global_rank(group, source)
    writer_rank = dist.get_global_rank(group, 0)
    if rank == source:
        leaves, spec = tree_flatten(value)
        descriptions = [
            (True, tuple(leaf.shape), leaf.dtype)
            if isinstance(leaf, torch.Tensor)
            else (False, leaf)
            for leaf in leaves
        ]
        metadata = [spec, descriptions]
    else:
        leaves = None
        metadata = [None, None]
    dist.broadcast_object_list(metadata, src=source_rank, group=group)
    spec, descriptions = metadata
    result = []
    for index, description in enumerate(descriptions):
        if not description[0]:
            if rank == 0:
                result.append(description[1])
            continue
        if source == 0:
            if rank == 0:
                result.append(leaves[index].detach().to(device="cpu", copy=True))
        elif rank == source:
            dist.send(
                leaves[index].detach().to(device=device).contiguous(),
                dst=writer_rank,
                group=group,
            )
        elif rank == 0:
            received = torch.empty(description[1], dtype=description[2], device=device)
            dist.recv(received, src=source_rank, group=group)
            result.append(received.to(device="cpu", copy=True))
            del received
    return tree_unflatten(result, spec) if rank == 0 else None
