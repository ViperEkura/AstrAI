"""Shared FP8/int8 and MXFP8 quantization kernel wrappers over ``torch.ops.astrai``."""

from typing import Optional, Tuple

import torch

from astrai.extension.runtime.loader import require_op

_quantize_op = require_op("quantize", "quantize")
_quantize_scaled_op = require_op("quantize", "quantize_scaled")
_quantize_mxfp8_op = require_op("quantize", "quantize_mxfp8")


def quantize(
    x: torch.Tensor,
    inv_scale: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
    tdtype: Optional[torch.dtype] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Quantize requested orientations without measuring amax."""
    return _quantize_op(x, inv_scale, dtype=dtype, tdtype=tdtype)


def quantize_scaled(
    x: torch.Tensor,
    inv_scale: torch.Tensor,
    ring_state: torch.Tensor,
    *,
    hist_len: int,
    hist_idx: int,
    dtype: Optional[torch.dtype] = None,
    tdtype: Optional[torch.dtype] = None,
    margin: int = 0,
    quant_max: Optional[float] = None,
    next_scale: Optional[torch.Tensor] = None,
    next_inv_scale: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Quantize, fold raw amax into history, and publish the next scale."""
    return _quantize_scaled_op(
        x,
        inv_scale,
        ring_state,
        hist_len=hist_len,
        hist_idx=hist_idx,
        dtype=dtype,
        tdtype=tdtype,
        margin=margin,
        quant_max=quant_max,
        next_scale=next_scale,
        next_inv_scale=next_inv_scale,
    )


def quantize_mxfp8(
    x: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """OCP MXFP8 per-32-element block quantization along the last dim."""
    return _quantize_mxfp8_op(x, dtype=dtype)


__all__ = ["quantize", "quantize_scaled", "quantize_mxfp8"]
