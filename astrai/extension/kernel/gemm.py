"""GEMM-kernel interface adapter over ``torch.ops.astrai``."""

from pathlib import Path
from typing import Dict, List, Optional

import torch

from astrai.extension.policy.gemm.plan import PLANNER_MODES, Rows, note_launch
from astrai.extension.runtime.loader import require_op

_gemm_op = require_op("gemm", "gemm")
_gemm_config_op = require_op("gemm", "gemm_config")
_gemm_info_op = require_op("gemm", "gemm_info")
_gemm_probe_op = require_op("gemm", "gemm_probe")


def _config_dict(raw) -> Dict:
    (
        planner,
        planner_mode,
        log,
        table_off,
        override_rows,
        override_source,
        injected_rows,
        injected_source,
        tma,
        mx,
    ) = raw
    return {
        "planner": planner,
        "planner_mode": planner_mode,
        "log": log,
        "table": {
            "off": table_off,
            "override_rows": override_rows,
            "override_source": override_source,
            "injected_rows": injected_rows,
            "injected_source": injected_source,
        },
        "staging": {"tma": tma, "mx": mx},
    }


def _probe_dict(raw) -> Dict:
    source, cta, k_stages, k_tile, raster, perf_class, crosswise, tma, resources = raw
    return {
        "source": source,
        "cta": cta,
        "k_stages": k_stages,
        "k_tile": k_tile,
        "raster": raster,
        "perf_class": perf_class,
        "crosswise": crosswise,
        "tma": tma,
        "resources": resources,
    }


def gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    a_scale: Optional[torch.Tensor] = None,
    b_scale: Optional[torch.Tensor] = None,
    trans_a: bool = False,
    trans_b: bool = True,
    split_k: int = 0,
) -> torch.Tensor:
    """GEMM: ``(a @ b) * a_scale * b_scale (+ bias)``."""
    note_launch(a, b, a_scale, b_scale, trans_a, trans_b, bias)
    return _gemm_op(a, b, bias, a_scale, b_scale, trans_a, trans_b, split_k)


def set_table(rows: Rows) -> int:
    """Install the override plan rows (the experiment tier)."""
    source = str(rows) if isinstance(rows, Path) else rows
    kwargs = {"tier": "override", "table_off": source == "-"}
    if source != "-":
        kwargs["rows"] = source
    return int(_config_dict(_gemm_config_op(**kwargs))["table"]["override_rows"])


def set_planner(mode: str) -> Dict:
    """Select traffic scoring (``model``) or geometry scoring (``heuristic``)."""
    if mode and mode not in PLANNER_MODES:
        raise ValueError(f"planner must be one of {PLANNER_MODES}, got {mode!r}")
    return _config_dict(_gemm_config_op(planner=mode))


def set_log(enabled: bool = True) -> Dict:
    """Toggle the read-only ``[gemm-plan]`` launch log on stderr."""
    return _config_dict(_gemm_config_op(log=enabled))


def set_staging(tma: Optional[bool] = None, mx: Optional[bool] = None) -> Dict:
    """Toggle the staging A/B switches (both default to enabled)."""
    kwargs = {}
    if tma is not None:
        kwargs["tma"] = tma
    if mx is not None:
        kwargs["mx"] = mx
    return _config_dict(_gemm_config_op(**kwargs))


def state() -> Dict:
    """The effective configuration (planner, log, table tiers, staging)."""
    return _config_dict(_gemm_config_op())


def probe(
    m: int,
    n: int,
    k: int,
    dt_a: torch.dtype = torch.bfloat16,
    dt_b: torch.dtype = torch.bfloat16,
    trans_a: bool = False,
    trans_b: bool = True,
    batch: int = 1,
) -> Dict:
    """The dispatch decision for one problem."""
    return _probe_dict(
        _gemm_probe_op(
            m, n, k, dt_a, dt_b, trans_a=trans_a, trans_b=trans_b, batch=batch
        )
    )


def capabilities() -> Dict:
    """Compiled GEMM implementations available on the current CUDA device."""
    cc, targets, mma, fp8, tma, mx = _gemm_info_op()[1]
    return {"cc": cc, "targets": targets, "mma": mma, "fp8": fp8, "tma": tma, "mx": mx}


def facts() -> Dict:
    """The device facts the planner prices against (SMs, smem, L2, cc)."""
    return dict(_gemm_info_op()[0])


def tile_class_names() -> List[str]:
    """The TileClass spellings, in enum order."""
    return list(_gemm_info_op()[2])


def tile_vocabulary() -> List:
    """Every (crosswise, ba, bb, cta, k_stages, k_tile) recipe the ladders instantiate."""
    return _gemm_info_op()[3]


__all__ = [
    "gemm",
    "PLANNER_MODES",
    "set_table",
    "set_planner",
    "set_log",
    "set_staging",
    "state",
    "probe",
    "facts",
    "capabilities",
    "tile_class_names",
    "tile_vocabulary",
]
