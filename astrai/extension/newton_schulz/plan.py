"""Optional measured plans and native Newton-Schulz matrix planning."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

import torch
from torch import Tensor

from astrai.extension.newton_schulz.binding import is_available, tiles
from astrai.extension.newton_schulz.binding import plan as heuristic_plan


@dataclass(frozen=True)
class Plan:
    backend: str = "torch"
    tile: Optional[str] = None
    raster: int = 1


Key = Tuple[str, int, int, int, bool, str, str, int]


def _key(row: Mapping[str, Any]) -> Key:
    return (
        row["operation"],
        int(row["cc"]),
        int(row["rows"]),
        int(row["cols"]),
        bool(row.get("addend", False)),
        row.get("input_layout", "row"),
        row.get("output_layout", "row"),
        int(row.get("batch_size", 1)),
    )


@dataclass
class _PlanStore:
    revision: int = 0
    heuristic: bool = True
    rows: List[Dict[str, Any]] = field(default_factory=list)
    plans: Dict[Key, Plan] = field(default_factory=dict)


_store = _PlanStore()


def configure(
    rows: Optional[Iterable[Mapping[str, Any]]] = None,
    *,
    heuristic: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Replace measured rows atomically; no argument reads the current table."""
    if heuristic is not None and not isinstance(heuristic, bool):
        raise ValueError("heuristic must be bool")
    if rows is not None:
        copied = [dict(row) for row in rows]
        plans: Dict[Key, Plan] = {}
        vocabulary: Dict[str, Dict[str, Any]] = {}
        for row in copied:
            operation, cc, m, n, addend, input_layout, output_layout, batch_size = _key(
                row
            )
            backend = row["backend"]
            raster = row.get("raster", 1)
            if (
                operation not in ("syrk", "symm")
                or backend not in ("torch", "cuda")
                or input_layout not in ("row", "column")
                or output_layout not in ("row", "column")
            ):
                raise ValueError("invalid symmetric operation or backend")
            if (
                m < 1
                or n < 1
                or not 1 <= batch_size <= 65535
                or cc < 0
                or not isinstance(raster, int)
                or abs(raster) > 32
            ):
                raise ValueError("invalid geometry, capability or raster")
            key = (operation, cc, m, n, addend, input_layout, output_layout, batch_size)
            if key in plans:
                raise ValueError("duplicate symmetric plan key")
            if backend == "cuda":
                if m % 64 or n % 64:
                    raise ValueError("CUDA plan dimensions must be multiples of 64")
                if operation not in vocabulary:
                    vocabulary[operation] = {
                        tile["name"]: tile for tile in tiles(operation)
                    }
                if row.get("tile") not in vocabulary[operation]:
                    raise ValueError("unknown symmetric tile")
                if (
                    input_layout
                    not in vocabulary[operation][row["tile"]]["input_layouts"]
                ):
                    raise ValueError("tile does not support input layout")
            plans[key] = Plan(backend, row.get("tile"), raster)
        _store.rows, _store.plans = copied, plans
        _store.heuristic = heuristic if heuristic is not None else False
        _store.revision += 1
    elif heuristic is not None:
        _store.heuristic = heuristic
        _store.revision += 1
    return [dict(row) for row in _store.rows]


@contextmanager
def override(
    rows: Iterable[Mapping[str, Any]], *, heuristic: bool = False
) -> Iterator[None]:
    """Scope table-only rows or a hybrid plan, restoring both after errors."""
    saved = (_store.rows, _store.plans, _store.heuristic)
    configure(rows, heuristic=heuristic)
    try:
        yield
    finally:
        _store.rows, _store.plans, _store.heuristic = saved
        _store.revision += 1


def revision() -> int:
    """Version of the measured table, including scoped restoration."""
    return _store.revision


def cuda_enabled() -> bool:
    """Return whether heuristic or explicit CUDA plans are active."""
    return _store.heuristic or bool(_store.plans)


def uses_fused_small_m(matrix: Tensor, steps: int) -> bool:
    """Return whether default automatic planning selects the single-launch small-M kernel."""
    return (
        _store.heuristic
        and not _store.plans
        and steps > 0
        and matrix.ndim in (2, 3)
        and matrix.is_cuda
        and matrix.dtype in (torch.bfloat16, torch.float32)
        and matrix.is_contiguous()
        and matrix.data_ptr() % 16 == 0
        and matrix.size(-2) <= matrix.size(-1)
        and 64 <= matrix.size(-2) <= 512
        and matrix.size(-2) % 64 == 0
        and matrix.size(-1) % 64 == 0
        and (matrix.ndim == 2 or 1 <= matrix.size(0) <= 65535)
        and _capability(matrix.device)[0] >= 8
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.are_deterministic_algorithms_enabled()
        and not matrix.requires_grad
        and is_available()
    )


def layout(x: Tensor) -> Optional[str]:
    """Recognize dense BLAS layouts without materializing a transpose."""
    if x.ndim not in (2, 3):
        return None
    if x.ndim == 3 and (
        not 1 <= x.size(0) <= 65535 or x.stride(0) != x.size(-2) * x.size(-1)
    ):
        return None
    if x.is_contiguous():
        return "row"
    if x.stride(-2) == 1 and x.stride(-1) == x.size(-2):
        return "column"
    return None


@lru_cache(maxsize=None)
def _capability(device: torch.device) -> Tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def supports(x: Tensor) -> bool:
    """Common CUDA matrix capability for dense row/column-major matrices."""
    return (
        x.ndim in (2, 3)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and (layout(x) is not None)
        and x.data_ptr() % 16 == 0
        and min(x.shape[-2:]) >= 64
        and x.size(-2) % 64 == 0
        and x.size(-1) % 64 == 0
        and x.numel() <= 2147483647
        and x.size(-2) ** 2 <= 2147483647
        and _capability(x.device)[0] >= 8
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.are_deterministic_algorithms_enabled()
        and not x.requires_grad
        and is_available()
    )


@lru_cache(maxsize=256)
def _heuristic_decision(
    operation: str,
    rows: int,
    cols: int,
    batch_size: int,
    input_layout: str,
    output_layout: str,
    addend: bool,
    device: int,
) -> Plan:
    # Stage 3 (SYMM) is an asymmetric output GEMM where cuBLAS saturates Tensor Cores;
    # keep default heuristic on torch unless an explicit override/backend selects CUDA.
    if operation == "symm":
        return Plan()
    metadata = heuristic_plan(
        operation, rows, cols, batch_size, input_layout, output_layout, addend, device
    )
    if not metadata:
        return Plan()
    return Plan("cuda", metadata["tile"], metadata["raster"])


def probe(
    operation: str,
    x: Tensor,
    *,
    output: Optional[Tensor] = None,
    addend: bool = False,
    input_layout: Optional[str] = None,
    output_layout: Optional[str] = None,
) -> Plan:
    """Inspect a measured or modeled decision without launching a kernel."""
    if operation not in ("syrk", "symm"):
        raise ValueError("operation must be syrk or symm")
    if not supports(x) or (output is not None and not supports(output)):
        return Plan()
    major, minor = _capability(x.device)
    rows, cols = x.size(-2), x.size(-1)
    batch_size = x.size(0) if x.ndim == 3 else 1
    input_layout = input_layout or layout(x)
    output_layout = output_layout or (layout(output) if output is not None else "row")
    key = (
        operation,
        major * 10 + minor,
        rows,
        cols,
        addend,
        input_layout,
        output_layout,
        batch_size,
    )
    if key in _store.plans:
        return _store.plans[key]
    if not _store.heuristic:
        return Plan()
    return _heuristic_decision(
        operation,
        rows,
        cols,
        batch_size,
        input_layout,
        output_layout,
        addend,
        x.device.index,
    )
