"""Newton-Schulz orthogonalization and symmetric rank-k update (SYRK)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor

from astrai.extension.runtime import (
    Backend,
    Dispatcher,
    require_op,
)
from astrai.extension.runtime import (
    is_available as _available,
)

_newton_schulz_op = require_op("newton_schulz", "newton_schulz")
_ns_normalize_op = require_op("newton_schulz", "ns_normalize")
_ns_syrk_out_op = require_op("newton_schulz", "ns_syrk_out")


def is_available() -> bool:
    return _available("newton_schulz")


def normalize(x: Tensor, eps: float = 1e-7) -> Tensor:
    """Deterministic vectorized Frobenius normalization (BF16 in-place or FP32 -> BF16)."""
    return _ns_normalize_op(x, float(eps))


def _dense_matrix(x: Tensor) -> bool:
    if x.ndim not in (2, 3):
        return False
    if x.ndim == 3 and (
        not 1 <= x.size(0) <= 65535 or x.stride(0) != x.size(-2) * x.size(-1)
    ):
        return False
    return x.is_contiguous() or (x.stride(-2) == 1 and x.stride(-1) == x.size(-2))


def _syrk_tensor_eligible(x: Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and _dense_matrix(x)
        and x.data_ptr() % 16 == 0
        and min(x.shape[-2:]) >= 64
        and x.size(-2) % 64 == 0
        and x.size(-1) % 64 == 0
        and x.numel() <= 2147483647
        and x.size(-2) ** 2 <= 2147483647
        and torch.cuda.get_device_capability(x.device)[0] >= 8
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.are_deterministic_algorithms_enabled()
        and not x.requires_grad
        and is_available()
    )


def _cuda_syrk_eligible(
    x: Tensor,
    output: Tensor,
    *,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    tile: Optional[str] = None,
) -> bool:
    operands = (x, output) + ((addend,) if beta != 0 and addend is not None else ())
    return all(_syrk_tensor_eligible(t) for t in operands)


def _cuda_syrk(
    x: Tensor,
    output: Tensor,
    *,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    tile: Optional[str] = None,
) -> None:
    _ns_syrk_out_op(x, output, addend, float(alpha), float(beta), tile or "")


def _torch_syrk(
    x: Tensor,
    output: Tensor,
    *,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    tile: Optional[str] = None,
) -> None:
    if beta == 0:
        (torch.mm if x.ndim == 2 else torch.bmm)(x, x.transpose(-2, -1), out=output)
        if alpha != 1:
            output.mul_(alpha)
    else:
        (torch.addmm if x.ndim == 2 else torch.baddbmm)(
            addend, x, x.transpose(-2, -1), alpha=alpha, beta=beta, out=output
        )


syrk_dispatcher = Dispatcher(
    "syrk",
    (
        Backend("cuda", _cuda_syrk, _cuda_syrk_eligible),
        Backend("torch", _torch_syrk),
    ),
)


def syrk_out(
    x: Tensor,
    output: Tensor,
    *,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    backend: Optional[str] = None,
    tile: Optional[str] = None,
) -> None:
    """Compute alpha * X X.T + beta * C into output; C must be symmetric."""
    if x.ndim not in (2, 3):
        raise ValueError("expected a matrix or matrix batch")
    expected_shape = (*x.shape[:-2], x.size(-2), x.size(-2))
    if output.ndim != x.ndim or tuple(output.shape) != expected_shape:
        raise ValueError("matrix shape mismatch")
    if not math.isfinite(alpha) or not math.isfinite(beta):
        raise ValueError("coefficients must be finite")
    if beta != 0 and addend is None:
        raise ValueError("nonzero beta requires an addend")
    operands = (x,)
    if beta != 0:
        if addend.shape != output.shape:
            raise ValueError("addend shape mismatch")
        operands = (x, addend)
    for tensor in operands:
        if tensor.device != output.device or tensor.dtype != output.dtype:
            raise ValueError("matrix device or dtype mismatch")
        if torch._C._is_alias_of(output, tensor):
            raise ValueError("output must not alias inputs")
    fn = syrk_dispatcher.select(
        x,
        output,
        explicit=backend,
        addend=addend,
        alpha=alpha,
        beta=beta,
        tile=tile,
    )
    fn(x, output, addend=addend, alpha=alpha, beta=beta, tile=tile)


def _torch_newton_schulz(
    matrix: Tensor,
    coefficients: Tuple[float, float, float],
    steps: int,
    eps: float,
) -> Tensor:
    a, b, c = coefficients
    x = matrix.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.transpose(-2, -1)
    norm = x.norm() if x.ndim == 2 else x.norm(dim=(-2, -1), keepdim=True)
    x.div_(norm.clamp(min=eps))
    if steps == 0:
        return x.transpose(-2, -1) if tall else x
    gram = torch.empty(
        (*x.shape[:-2], x.size(-2), x.size(-2)), dtype=x.dtype, device=x.device
    )
    polynomial = torch.empty_like(gram)
    work = torch.empty_like(x)
    spare = torch.empty_like(work) if steps > 1 else work
    mm = torch.mm if x.ndim == 2 else torch.bmm
    addmm = torch.addmm if x.ndim == 2 else torch.baddbmm
    for iteration in range(steps):
        mm(x, x.transpose(-2, -1), out=gram)
        addmm(gram, gram, gram, alpha=c, beta=b, out=polynomial)
        out = work if iteration % 2 == 0 else spare
        addmm(x, polynomial, x, alpha=1.0, beta=a, out=out)
        x = out
    return x.transpose(-2, -1) if tall else x


def _cuda_ns_eligible(
    matrix: Tensor,
    coefficients: Tuple[float, float, float],
    steps: int,
    eps: float,
) -> bool:
    return (
        matrix.is_cuda
        and matrix.dtype in (torch.bfloat16, torch.float32)
        and not matrix.requires_grad
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.are_deterministic_algorithms_enabled()
        and is_available()
    )


def _cuda_newton_schulz(
    matrix: Tensor,
    coefficients: Tuple[float, float, float],
    steps: int,
    eps: float,
) -> Tensor:
    a, b, c = coefficients
    return _newton_schulz_op(
        matrix, int(steps), float(a), float(b), float(c), float(eps)
    )


newton_schulz_dispatcher = Dispatcher(
    "newton_schulz",
    (
        Backend("cuda", _cuda_newton_schulz, _cuda_ns_eligible),
        Backend("torch", _torch_newton_schulz),
    ),
)


def newton_schulz(
    matrix: Tensor,
    coefficients: Tuple[float, float, float],
    steps: int = 5,
    eps: float = 1e-7,
    *,
    backend: str = "torch",
) -> Tensor:
    """Orthogonalize a matrix or independent matrix batch with BF16 Newton-Schulz."""
    if matrix.ndim not in (2, 3) or len(coefficients) != 3 or not 0 <= steps < 100:
        raise ValueError("invalid Newton-Schulz matrix, coefficients or steps")
    if backend not in ("torch", "auto"):
        raise ValueError("backend must be torch or auto")
    if backend == "torch":
        return _torch_newton_schulz(matrix, coefficients, steps, eps)
    fn = newton_schulz_dispatcher.select(matrix, coefficients, steps, eps)
    return fn(matrix, coefficients, steps, eps)


__all__ = [
    "is_available",
    "newton_schulz",
    "newton_schulz_dispatcher",
    "normalize",
    "syrk_dispatcher",
    "syrk_out",
]
