"""Discover and load compiled TORCH_LIBRARY modules from extension.

Each shared library registers its operators directly into ``torch.ops.astrai``
via ``TORCH_LIBRARY_FRAGMENT`` when loaded with ``torch.ops.load_library``.
"""

import glob
import logging
import os
from typing import Dict, List, Optional

import torch

from astrai.extension.runtime.context import invalidate_selection_cache

logger = logging.getLogger(__name__)

_LIB_DIR = os.path.dirname(os.path.dirname(__file__))

_REQUIRED_OPS: Dict[str, tuple[str, ...]] = {
    "attention": ("attention", "attention_varlen", "attention_with_kvcache"),
    "rotary_emb": ("rotary_emb", "rotary_emb_backward"),
    "swiglu": ("swiglu", "swiglu_backward"),
    "cross_entropy": ("linear_ce_forward", "linear_ce_backward"),
    "gated_deltanet": (
        "gated_deltanet_fwd",
        "gated_deltanet_step",
        "gated_deltanet_bwd",
    ),
    "mla": ("mla_absorb_step",),
    "quantize": ("quantize", "quantize_scaled", "quantize_mxfp8"),
    "newton_schulz": (
        "ns_iterate",
        "ns_syrk_out",
        "ns_symm_out",
        "ns_plan",
        "ns_tiles",
    ),
    "gemm": ("gemm", "gemm_config", "gemm_info", "gemm_probe"),
}


def _discover_kernel_names() -> List[str]:
    """Return the module names of compiled kernel extension files."""
    names: List[str] = []
    for suffix in (".so", ".pyd"):
        for path in glob.glob(os.path.join(_LIB_DIR, f"_C_*{suffix}")):
            names.append(os.path.basename(path).split(".", 1)[0].removeprefix("_C_"))
    return sorted(set(names))


def _find_library_path(name: str) -> Optional[str]:
    for suffix in (".so", ".pyd"):
        matches = sorted(glob.glob(os.path.join(_LIB_DIR, f"_C_{name}.*{suffix}")))
        if matches:
            return matches[0]
        direct = os.path.join(_LIB_DIR, f"_C_{name}{suffix}")
        if os.path.isfile(direct):
            return direct
    return None


KERNEL_NAMES = _discover_kernel_names()
_available: Dict[str, bool] = {}


def _try_load(name: str) -> bool:
    """Load the compiled TORCH_LIBRARY ``name`` once and verify its ops."""
    if name not in _available:
        lib_path = _find_library_path(name)
        if lib_path is None:
            logger.warning("kernel '%s' library not found; marking unavailable", name)
            _available[name] = False
            return False
        try:
            torch.ops.load_library(lib_path)
            ops = torch.ops.astrai
            missing = [
                sym for sym in _REQUIRED_OPS.get(name, ()) if not hasattr(ops, sym)
            ]
            if missing:
                logger.warning(
                    "kernel '%s' has no torch.ops.astrai.%s op; marking unavailable",
                    name,
                    missing[0],
                )
                _available[name] = False
            else:
                _available[name] = True
                invalidate_selection_cache()
        except OSError as exc:
            logger.warning(
                "kernel '%s' failed to load (%s); marking unavailable", name, exc
            )
            _available[name] = False
    return _available[name]


def is_available(name: str) -> bool:
    """Return ``True`` if the compiled kernel ``name`` could be loaded."""
    if name not in _available:
        _try_load(name)
    return _available.get(name, False)


def require_op(name: str, op_name: str):
    """Return ``torch.ops.astrai.<op_name>`` if built, else a stub raising RuntimeError."""
    if is_available(name):
        return getattr(torch.ops.astrai, op_name)

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError(
            f"CUDA kernel '{name}' is not available. "
            "Build with CSRC_KERNELS=true (or use the torch-native fallback)."
        )

    return _unavailable


for _name in KERNEL_NAMES:
    _try_load(_name)


__all__ = [
    "KERNEL_NAMES",
    "is_available",
    "require_op",
]
