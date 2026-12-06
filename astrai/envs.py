"""Centralized environment variable registry for AstrAI.

Every project-owned environment variable is declared here with lazy reads
(via module ``__getattr__``) so runtime changes and ``monkeypatch.setenv``
take effect immediately.  New code uses the ``ASTRAI_`` prefix; legacy
``ASTR_`` names remain supported as fallbacks when the canonical name is unset.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional

_TRUE_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_VALUES = frozenset(("0", "false", "no", "off"))


def _get_raw(name: str, legacy: Optional[str] = None) -> Optional[str]:
    val = os.environ.get(name)
    if val is None and legacy is not None:
        val = os.environ.get(legacy)
    return val


def _env_bool(
    name: str, default: bool = False, *, legacy: Optional[str] = None
) -> bool:
    raw = _get_raw(name, legacy)
    if raw is None or raw == "":
        return default
    norm = raw.strip().lower()
    if norm in _TRUE_VALUES:
        return True
    if norm in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _env_int(name: str, default: int, *, legacy: Optional[str] = None) -> int:
    raw = _get_raw(name, legacy)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_str(name: str, default: str = "", *, legacy: Optional[str] = None) -> str:
    raw = _get_raw(name, legacy)
    if raw is None or raw == "":
        return default
    return raw


_LEGACY_ALIASES: Dict[str, str] = {
    "ASTRAI_LOG_LEVEL": "ASTR_LOG_LEVEL",
    "ASTRAI_OPS": "ASTR_OPS",
    "ASTRAI_GEMM_AUTOTUNE": "ASTR_GEMM_AUTOTUNE",
    "ASTRAI_GEMM_TUNE_DIR": "ASTR_GEMM_TUNE_DIR",
    "ASTRAI_GEMM_TUNE_MAX_SHAPES": "ASTR_GEMM_TUNE_MAX_SHAPES",
    "ASTRAI_GEMM_TUNE_TRIGGER": "ASTR_GEMM_TUNE_TRIGGER",
}

environment_variables: Dict[str, Callable[[], Any]] = {
    "ASTRAI_BATCH_INVARIANT": lambda: _env_bool("ASTRAI_BATCH_INVARIANT", False),
    "ASTRAI_RANK_CHILD": lambda: _env_bool("ASTRAI_RANK_CHILD", False),
    "ASTRAI_LOG_LEVEL": lambda: _env_str(
        "ASTRAI_LOG_LEVEL", "", legacy="ASTR_LOG_LEVEL"
    ).upper(),
    "ASTRAI_OPS": lambda: _env_str("ASTRAI_OPS", "", legacy="ASTR_OPS"),
    "ASTRAI_GEMM_AUTOTUNE": lambda: _env_bool(
        "ASTRAI_GEMM_AUTOTUNE", False, legacy="ASTR_GEMM_AUTOTUNE"
    ),
    "ASTRAI_GEMM_TUNE_DIR": lambda: _env_str(
        "ASTRAI_GEMM_TUNE_DIR",
        "~/.astrai/cache/gemm_plans",
        legacy="ASTR_GEMM_TUNE_DIR",
    ),
    "ASTRAI_GEMM_TUNE_MAX_SHAPES": lambda: _env_int(
        "ASTRAI_GEMM_TUNE_MAX_SHAPES", 32, legacy="ASTR_GEMM_TUNE_MAX_SHAPES"
    ),
    "ASTRAI_GEMM_TUNE_TRIGGER": lambda: _env_int(
        "ASTRAI_GEMM_TUNE_TRIGGER", 3, legacy="ASTR_GEMM_TUNE_TRIGGER"
    ),
}


def active_env_vars() -> Dict[str, Any]:
    """Return currently set AstrAI environment variables and their parsed values."""
    active: Dict[str, Any] = {}
    for name, getter in environment_variables.items():
        legacy = _LEGACY_ALIASES.get(name)
        if name in os.environ or (legacy is not None and legacy in os.environ):
            active[name] = getter()
    return active


def __getattr__(name: str) -> Any:
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(environment_variables))
