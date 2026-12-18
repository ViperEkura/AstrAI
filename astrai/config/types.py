"""Shared declarative config specifications with zero upper-layer imports."""

from __future__ import annotations

import json
from dataclasses import dataclass as plain_dataclass
from dataclasses import field
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from pydantic.dataclasses import dataclass


@dataclass
class LoRAConfig:
    r: int = 16
    alpha: int = 32
    target_modules: Tuple = ("q_proj", "v_proj")


@plain_dataclass(frozen=True)
class PrecisionConfig:
    """Explicit compute, accumulation, persistent-state and export formats."""

    compute_dtype: Optional[str] = None
    gradient_dtype: str = "float32"
    master_dtype: str = "float32"
    optimizer_state_dtype: str = "float32"
    export_dtype: Optional[str] = None

    def __post_init__(self) -> None:
        supported = {"float32", "bfloat16"}
        for name in ("compute_dtype", "master_dtype", "optimizer_state_dtype"):
            value = getattr(self, name)
            if (
                name != "compute_dtype" or value is not None
            ) and value not in supported:
                raise ValueError(f"precision.{name} must be float32 or bfloat16")
        if self.gradient_dtype not in supported | {"model"}:
            raise ValueError(
                "precision.gradient_dtype must be float32, bfloat16 or model"
            )
        if self.export_dtype not in supported | {"float16", None}:
            raise ValueError(
                "precision.export_dtype must be float32, bfloat16, float16 or None"
            )


@plain_dataclass(frozen=True, kw_only=True)
class ComponentSpec:
    """Serializable component target and constructor parameters."""

    type: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.type:
            raise ValueError("Component type must not be empty")
        try:
            json.dumps(self.params, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Component params must contain only JSON values") from exc


@plain_dataclass(frozen=True)
class StrategyCapabilities:
    """Configuration requirements declared by a training strategy."""

    online: bool = False
    reference_model: bool = False
    old_model: bool = False
    initialize_old_model: bool = False
    critic: bool = False
    async_round: bool = False
    min_group_size: int = 1


#: Immutable capability table for built-in training strategies.
#: Kept in ``astrai.config`` so config validation never depends on importing ``astrai.trainer``.
STRATEGY_CAPABILITIES: Mapping[str, StrategyCapabilities] = MappingProxyType(
    {
        "seq": StrategyCapabilities(),
        "sft": StrategyCapabilities(),
        "dpo": StrategyCapabilities(reference_model=True),
        "online_dpo": StrategyCapabilities(online=True, reference_model=True),
        "grpo": StrategyCapabilities(
            reference_model=True, old_model=True, initialize_old_model=True
        ),
        "online_grpo": StrategyCapabilities(
            online=True,
            reference_model=True,
            old_model=True,
            async_round=True,
            min_group_size=2,
        ),
        "online_ppo": StrategyCapabilities(
            online=True, reference_model=True, critic=True
        ),
    }
)


__all__ = [
    "ComponentSpec",
    "LoRAConfig",
    "PrecisionConfig",
    "STRATEGY_CAPABILITIES",
    "StrategyCapabilities",
]
