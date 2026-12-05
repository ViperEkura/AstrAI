"""Thread-local FP8 routing and checkpoint state access."""

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from astrai.extension.policy.quantization.state import (
    _ORIG_F_LINEAR,
    FP8LinearState,
    fp8_linear,
    live_states,
)

__all__ = [
    "FP8LinearState",
    "FP8Recipe",
    "active_fp8_config",
    "fp8_autocast",
    "fp8_format_pair",
    "fp8_linear",
    "fp8_linear_enable",
    "fp8_linear_enabled",
    "fp8_load_state_dict",
    "fp8_reset",
    "fp8_state_dict",
]


def fp8_format_pair(fmt: Union[str, torch.dtype]) -> Tuple[torch.dtype, torch.dtype]:
    """Return forward/backward dtypes; hybrid uses E4M3/E5M2."""
    if fmt == "hybrid":
        return (torch.float8_e4m3fn, torch.float8_e5m2)
    return (fmt, fmt)


@dataclass
class FP8Recipe:
    """Delayed scaling uses prior amax history; dynamic scaling uses current amax."""

    history_len: int = 16
    margin: int = 0
    dynamic: bool = False


@dataclass
class _ActiveConfig:
    enabled: bool
    recipe: FP8Recipe
    fp8_format: Tuple[torch.dtype, torch.dtype]


_ACTIVE_CTX: ContextVar[Optional[_ActiveConfig]] = ContextVar(
    "astrai_fp8_active_cfg", default=None
)
_active_config = _ACTIVE_CTX
_GLOBAL_ENABLED: bool = False
_GLOBAL_CFG: _ActiveConfig = _ActiveConfig(
    enabled=False,
    recipe=FP8Recipe(),
    fp8_format=fp8_format_pair("hybrid"),
)


def active_fp8_config() -> Optional[_ActiveConfig]:
    """Return the active FP8 config for the current thread/context."""
    ctx = _ACTIVE_CTX.get()
    if ctx is not None:
        return ctx if ctx.enabled else None
    return _GLOBAL_CFG if _GLOBAL_ENABLED else None


def fp8_linear_enabled() -> bool:
    """Return True if FP8 linear execution is active in this context."""
    return active_fp8_config() is not None


def fp8_linear_enable(
    enabled: bool = True,
    *,
    recipe: Optional[FP8Recipe] = None,
    fp8_format: Union[str, torch.dtype] = "hybrid",
) -> None:
    """Globally enable or disable FP8 linear execution."""
    global _GLOBAL_ENABLED, _GLOBAL_CFG
    _GLOBAL_ENABLED = bool(enabled)
    _GLOBAL_CFG = _ActiveConfig(
        enabled=bool(enabled),
        recipe=recipe if recipe is not None else FP8Recipe(),
        fp8_format=fp8_format_pair(fp8_format),
    )


@contextmanager
def fp8_autocast(
    enabled: bool = True,
    fp8_format: Union[str, torch.dtype] = "hybrid",
    recipe: Optional[FP8Recipe] = None,
    update_interval: Optional[int] = None,
):
    """Context manager enabling FP8 linear execution for the current thread/task."""
    if recipe is None:
        recipe = FP8Recipe(
            history_len=update_interval if update_interval is not None else 16
        )
    cfg = _ActiveConfig(
        enabled=bool(enabled),
        recipe=recipe,
        fp8_format=fp8_format_pair(fp8_format),
    )
    tok: Token = _ACTIVE_CTX.set(cfg)
    try:
        yield
    finally:
        _ACTIVE_CTX.reset(tok)


def fp8_reset() -> None:
    """Reset all live FP8 module states."""
    for st in live_states():
        st.reset()


def fp8_state_dict() -> Dict:
    """Serialize all initialized FP8 scaling rings."""
    entries: Dict[str, Dict] = {}
    for i, st in enumerate(live_states()):
        sd = st.state_dict()
        if sd is not None:
            key = st.name if st.name is not None else f"_{i}"
            entries[key] = sd
    return {"version": 2, "entries": entries}


def fp8_load_state_dict(sd: Dict) -> None:
    """Restore FP8 scaling rings from a checkpoint state dict."""
    entries = sd.get("entries", {}) if sd else {}
    if not entries:
        return
    states = live_states()
    by_name = {
        (st.name if st.name is not None else f"_{i}"): st for i, st in enumerate(states)
    }
    for key, val in entries.items():
        if key in by_name:
            by_name[key].load_state_dict(val)


def _fp8_f_linear_wrapper(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    cfg = active_fp8_config()
    if cfg is not None and cfg.enabled:
        return fp8_linear(
            input,
            weight,
            bias,
            recipe=cfg.recipe,
            fp8_format=cfg.fp8_format,
        )
    return _ORIG_F_LINEAR(input, weight, bias)


F.linear = _fp8_f_linear_wrapper
