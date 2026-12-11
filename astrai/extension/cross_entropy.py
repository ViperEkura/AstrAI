"""Opt-in CUDA linear cross entropy and per-token logprobs; autograd lives in C++/CUDA.

``linear_cross_entropy`` returns a scalar sum (the trainer owns normalization).
``linear_logprobs`` returns FP32 per-token target log-probabilities ``[tokens]``
without retaining full ``[tokens, vocab]`` logits for RL objectives.
Only first-order gradients are supported; GEMM tiling and reduction order can
change rounding.
"""

import math

import torch
from torch import Tensor

from astrai.extension.runtime import is_available as _available
from astrai.extension.runtime import require_op

_linear_ce_op = require_op("cross_entropy", "linear_cross_entropy")
_linear_logprobs_op = require_op("cross_entropy", "linear_logprobs")


def is_available() -> bool:
    return _available("cross_entropy")


def _prepare_head_inputs(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    chunk_size: int,
    *,
    allow_empty_rows: bool = False,
):
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        hidden, weight = hidden.to(dtype), weight.to(dtype)
    if (
        not hidden.is_cuda
        or hidden.ndim != 2
        or hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        raise ValueError("input must be a CUDA BF16/FP16/FP32 matrix")
    if (not allow_empty_rows and hidden.shape[0] <= 0) or hidden.shape[1] <= 0:
        raise ValueError("input must be nonempty")
    if (
        targets.device != hidden.device
        or targets.dtype != torch.int64
        or targets.shape != hidden.shape[:1]
    ):
        raise ValueError("targets must be a matching CUDA int64 vector")
    if (
        weight.device != hidden.device
        or weight.dtype != hidden.dtype
        or weight.ndim != 2
        or weight.shape[0] <= 0
        or weight.shape[1] != hidden.shape[1]
    ):
        raise ValueError("weight must be a matching [vocab, hidden] matrix")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")
    return hidden.contiguous(), weight.contiguous(), targets.contiguous()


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
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError("label_smoothing must be in [0, 1]")
    hidden, weight, targets = _prepare_head_inputs(hidden, weight, targets, chunk_size)
    return _linear_ce_op(
        hidden,
        weight,
        targets,
        int(ignore_index),
        float(label_smoothing),
        chunk_size,
    )


def linear_logprobs(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    temperature: float = 1.0,
    chunk_size: int = 512,
) -> Tensor:
    """CUDA bias-free linear + per-token target log-probabilities ``[tokens]``.

    Forward computes FP32 log-probs and saves only ``[tokens]`` log-sum-exp;
    backward recomputes one logit chunk at a time without retaining ``[tokens, vocab]``
    logits or FP32 softmax buffers.
    """
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise ValueError("temperature must be a finite positive number")
    hidden, weight, targets = _prepare_head_inputs(
        hidden, weight, targets, chunk_size, allow_empty_rows=True
    )
    return _linear_logprobs_op(
        hidden,
        weight,
        targets,
        float(temperature),
        chunk_size,
    )


__all__ = ["linear_cross_entropy", "linear_logprobs", "is_available"]
