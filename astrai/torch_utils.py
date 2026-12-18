"""Shared, cycle-free PyTorch helpers for dtype resolution and wrapper unwrapping."""

from typing import Dict

import torch
import torch.nn as nn

_DTYPE_NAMES = (
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "complex64",
    "complex128",
)

_DTYPE_MAP: Dict[str, torch.dtype] = {}
for _name in _DTYPE_NAMES:
    _val = getattr(torch, _name, None)
    if isinstance(_val, torch.dtype):
        _DTYPE_MAP[_name] = _val


def resolve_dtype(name: str) -> torch.dtype:
    """Resolve a whitelisted dtype name (e.g. ``"bfloat16"`` or ``"torch.float32"``)."""
    key = name.removeprefix("torch.")
    dtype = _DTYPE_MAP.get(key)
    if dtype is None:
        raise ValueError(f"Unsupported torch dtype: {name!r}")
    return dtype


def unwrap_model(model: nn.Module, *, strip_ddp: bool = False) -> nn.Module:
    """Strip ``torch.compile`` (``_orig_mod``) and optionally wrapper ``.module`` layers."""
    while True:
        inner = getattr(model, "_orig_mod", None)
        if inner is not None:
            model = inner
            continue
        if strip_ddp:
            wrapped = getattr(model, "module", None)
            if isinstance(wrapped, nn.Module):
                model = wrapped
                continue
        return model
