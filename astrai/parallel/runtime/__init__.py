"""Training runtime engine, parallelizer, and 4D parallel dimensions (mirrors ``deepspeed/runtime``)."""

from astrai.parallel.runtime.cp import CPState, LossReduction, TokenLoss
from astrai.parallel.runtime.dp import DDPExecutor, FSDPExecutor
from astrai.parallel.runtime.engine import (
    BaseExecutor,
    ExecutorFactory,
    NoneExecutor,
    RolloutCapabilities,
    broadcast_state_dict,
    strip_compile_prefix,
)
from astrai.parallel.runtime.parallelizer import (
    parallelize_model,
    validate_parallel_plan,
)

__all__ = [
    "BaseExecutor",
    "CPState",
    "DDPExecutor",
    "ExecutorFactory",
    "FSDPExecutor",
    "LossReduction",
    "NoneExecutor",
    "RolloutCapabilities",
    "TokenLoss",
    "broadcast_state_dict",
    "parallelize_model",
    "strip_compile_prefix",
    "validate_parallel_plan",
]
