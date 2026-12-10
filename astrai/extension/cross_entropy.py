"""Opt-in CUDA linear cross entropy; autograd is implemented in C++/CUDA.

The entry point returns a sum. The trainer owns token/global normalization.
Only first-order gradients are supported. Chunked linear CE projects gradients
in forward and scales them in backward;
GEMM tiling and reduction order can change rounding.
"""

import torch
from torch import Tensor

from astrai.extension.runtime import is_available as _available
from astrai.extension.runtime import require_op

_linear_ce_op = require_op("cross_entropy", "linear_cross_entropy")


def is_available() -> bool:
    return _available("cross_entropy")


def _check(logits, targets, label_smoothing):
    if (
        not logits.is_cuda
        or logits.ndim != 2
        or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        raise ValueError("input must be a CUDA BF16/FP16/FP32 matrix")
    if (
        targets.device != logits.device
        or targets.dtype != torch.int64
        or targets.shape != logits.shape[:1]
    ):
        raise ValueError("targets must be a matching CUDA int64 vector")
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError("label_smoothing must be in [0, 1]")


def linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    chunk_size: int = 512,
) -> Tensor:
    """CUDA bias-free linear + CE sum, using bounded logits scratch storage.

    ``hidden`` is [tokens, hidden], ``weight`` is [vocab, hidden]. Each chunk
    computes logits, loss and projected gradients once.
    FP32 gradient buffers are scaled and cast in backward without recomputing
    logits or modifying the saved buffers. No external kernel package.
    """
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        hidden, weight = hidden.to(dtype), weight.to(dtype)
    _check(hidden, targets, label_smoothing)
    if (
        weight.device != hidden.device
        or weight.dtype != hidden.dtype
        or weight.ndim != 2
        or weight.shape[1] != hidden.shape[1]
    ):
        raise ValueError("weight must be a matching [vocab, hidden] matrix")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")
    return _linear_ce_op(
        hidden.contiguous(),
        weight.contiguous(),
        targets.contiguous(),
        int(ignore_index),
        float(label_smoothing),
        chunk_size,
    )


__all__ = ["linear_cross_entropy", "is_available"]
