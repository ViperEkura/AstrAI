"""CUDA adapters for Newton-Schulz matrix operations and iteration over ``torch.ops.astrai``."""

from copy import deepcopy
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from torch import Tensor

from astrai.extension.runtime import is_available as _available
from astrai.extension.runtime import require_op

_ns_tiles_op = require_op("newton_schulz", "ns_tiles")
_ns_plan_op = require_op("newton_schulz", "ns_plan")
_ns_syrk_out_op = require_op("newton_schulz", "ns_syrk_out")
_ns_symm_out_op = require_op("newton_schulz", "ns_symm_out")
_ns_iterate_op = require_op("newton_schulz", "ns_iterate")
_ns_normalize_op = require_op("newton_schulz", "ns_normalize")


def is_available() -> bool:
    return _available("newton_schulz")


def normalize(x: Tensor, eps: float = 1e-7) -> Tensor:
    """Fused vectorized Frobenius normalization (BF16 in-place or FP32 -> BF16)."""
    return _ns_normalize_op(x, float(eps))


def tiles(operation: str) -> List[Dict[str, Any]]:
    """Enumerate compiled GEMM recipes available to a symmetric operation."""
    names, layouts_list, dims_list = _ns_tiles_op(operation)
    return [
        {
            "name": name,
            "input_layouts": tuple(layouts),
            "block_m": dims[0],
            "block_n": dims[1],
            "block_k": dims[2],
            "warp_m": dims[3],
            "warp_n": dims[4],
            "stages": dims[5],
            "threads": dims[6],
            "shared_memory": dims[7],
        }
        for name, layouts, dims in zip(names, layouts_list, dims_list)
    ]


@lru_cache(maxsize=256)
def _plan(
    operation: str,
    rows: int,
    cols: int,
    batch_size: int,
    input_layout: str,
    output_layout: str,
    addend: bool,
    device: int,
    mode: str,
) -> Dict[str, Any]:
    tile_names, sources, ints_list, floats_list = _ns_plan_op(
        operation,
        rows,
        cols,
        batch_size,
        input_layout,
        output_layout,
        addend,
        device,
        mode,
    )
    if not tile_names:
        return {}
    candidates = [
        {
            "tile": tile,
            "raster": ints[0],
            "score": flts[0],
            "blocks": flts[1],
            "source": src,
            "geometry_score": flts[2],
            "model_score": flts[3],
            "waves": flts[4],
            "k_steps": flts[5],
            "load_bytes": flts[6],
            "mma_instructions": flts[7],
            "epilogue_bytes": flts[8],
            "local_traffic_bytes": flts[9],
            "resident_ctas": ints[1],
            "registers": ints[2],
            "local_bytes": ints[3],
            "shared_memory": ints[4],
        }
        for tile, src, ints, flts in zip(tile_names, sources, ints_list, floats_list)
    ]
    result = dict(candidates[0])
    result["candidates"] = candidates
    return result


def plan(
    operation: str,
    rows: int,
    cols: int,
    batch_size: int = 1,
    input_layout: str = "row",
    output_layout: str = "row",
    addend: bool = False,
    device: int = 0,
    mode: str = "model",
) -> Dict[str, Any]:
    """Inspect a cached native tile decision without allocating or launching tensors."""
    return deepcopy(
        _plan(
            operation,
            rows,
            cols,
            batch_size,
            input_layout,
            output_layout,
            addend,
            device,
            mode,
        )
    )


def syrk_out(
    x: Tensor,
    output: Tensor,
    *,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    tile: Optional[str] = None,
) -> None:
    """Write alpha * X X.T + beta * C; C must be fully symmetric."""
    options = {} if tile is None else {"tile": tile}
    _ns_syrk_out_op(x, output, addend, alpha, beta, **options)


def symm_out(
    symmetric: Tensor,
    x: Tensor,
    output: Tensor,
    *,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    tile: Optional[str] = None,
    raster: int = 1,
) -> None:
    """Write alpha * S X + beta * C; S must be fully symmetric."""
    options = {"raster": raster}
    if tile is not None:
        options["tile"] = tile
    _ns_symm_out_op(symmetric, x, output, addend, alpha, beta, **options)


def iterate(
    x: Tensor,
    gram: Tensor,
    polynomial: Tensor,
    work: Tensor,
    spare: Tensor,
    final: Optional[Tensor],
    steps: int,
    a: float,
    b: float,
    c: float,
    choices: Tuple[Tuple[bool, str, int], ...],
    *,
    fused: bool = False,
    norm_eps: float = -1.0,
) -> Tensor:
    """Launch the selected SYRK and SYMM stages (or fused small-M path) of an NS recurrence."""
    trans = [1 if item[0] else 0 for item in choices]
    tile_names = [item[1] for item in choices]
    rasters = [int(item[2]) for item in choices]
    return _ns_iterate_op(
        x,
        gram,
        polynomial,
        work,
        spare,
        final,
        steps,
        a,
        b,
        c,
        trans,
        tile_names,
        rasters,
        fused,
        float(norm_eps),
    )
