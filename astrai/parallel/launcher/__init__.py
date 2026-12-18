"""Process launcher strategies (mirrors ``deepspeed/launcher``)."""

from astrai.parallel.launcher.launch import (
    SHUTDOWN_GRACE_SECONDS,
    LaunchStrategy,
    LocalStrategy,
    TorchrunStrategy,
    die_with_parent,
    follow_parent,
    spawn_parallel_fn,
)

__all__ = [
    "LaunchStrategy",
    "LocalStrategy",
    "SHUTDOWN_GRACE_SECONDS",
    "TorchrunStrategy",
    "die_with_parent",
    "follow_parent",
    "spawn_parallel_fn",
]
