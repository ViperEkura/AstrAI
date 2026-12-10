"""FP8 quantization kernels, scaling state, and thread-local autocast."""

from astrai.extension.float8 import autocast, state
from astrai.extension.float8.autocast import (
    FP8Recipe,
    active_fp8_config,
    fp8_autocast,
    fp8_format_pair,
    fp8_linear_enable,
    fp8_linear_enabled,
    fp8_load_state_dict,
    fp8_reset,
    fp8_state_dict,
)
from astrai.extension.float8.quantize import quantize, quantize_mxfp8, quantize_scaled
from astrai.extension.float8.state import FP8LinearState, fp8_linear

__all__ = [
    "FP8LinearState",
    "FP8Recipe",
    "active_fp8_config",
    "autocast",
    "fp8_autocast",
    "fp8_format_pair",
    "fp8_linear",
    "fp8_linear_enable",
    "fp8_linear_enabled",
    "fp8_load_state_dict",
    "fp8_reset",
    "fp8_state_dict",
    "quantize",
    "quantize_mxfp8",
    "quantize_scaled",
    "state",
]
