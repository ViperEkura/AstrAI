"""Distributed training engine and parallelism (``launcher``, ``comm``, ``runtime``)."""

from astrai.parallel.comm import (
    ParallelTopology,
    build_topology,
    get_current_device,
    get_rank,
    get_world_size,
    only_on_rank,
    setup_parallel,
)
from astrai.parallel.launcher import spawn_parallel_fn
from astrai.parallel.runtime import (
    BaseExecutor,
    CPState,
    DDPExecutor,
    ExecutorFactory,
    FSDPExecutor,
    LossReduction,
    NoneExecutor,
    RolloutCapabilities,
    TokenLoss,
    broadcast_state_dict,
    parallelize_model,
    strip_compile_prefix,
    validate_parallel_plan,
)
from astrai.parallel.tensor_ops import (
    full_tensor,
    global_grad_norm,
    local_view,
    slice_into_local,
    wrap_like,
)

__all__ = [
    "BaseExecutor",
    "CPState",
    "DDPExecutor",
    "ExecutorFactory",
    "FSDPExecutor",
    "LossReduction",
    "NoneExecutor",
    "ParallelTopology",
    "RolloutCapabilities",
    "TokenLoss",
    "broadcast_state_dict",
    "build_topology",
    "full_tensor",
    "get_current_device",
    "get_rank",
    "get_world_size",
    "global_grad_norm",
    "local_view",
    "only_on_rank",
    "parallelize_model",
    "setup_parallel",
    "slice_into_local",
    "spawn_parallel_fn",
    "strip_compile_prefix",
    "validate_parallel_plan",
    "wrap_like",
]
