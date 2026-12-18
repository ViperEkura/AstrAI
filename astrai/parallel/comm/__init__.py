"""Distributed communication primitives and 4D mesh topology (mirrors ``deepspeed/comm``)."""

from astrai.parallel.comm.dist import (
    agree_stop,
    find_free_port,
    gather_tensor_tree,
    get_current_device,
    get_rank,
    get_world_size,
    only_on_rank,
    setup_parallel,
)
from astrai.parallel.comm.p2p import P2PCommunicator
from astrai.parallel.comm.topology import ParallelTopology, build_topology

__all__ = [
    "P2PCommunicator",
    "ParallelTopology",
    "agree_stop",
    "build_topology",
    "find_free_port",
    "gather_tensor_tree",
    "get_current_device",
    "get_rank",
    "get_world_size",
    "only_on_rank",
    "setup_parallel",
]
