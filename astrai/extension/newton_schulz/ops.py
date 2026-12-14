"""Newton-Schulz matrix primitives, concrete dispatch, and recurrence."""

from __future__ import annotations

import math
from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch import Tensor

from astrai.extension.newton_schulz import binding as cuda
from astrai.extension.newton_schulz import plan
from astrai.extension.runtime import Backend, Dispatcher, selection_cache_token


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


def _torch_symm(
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
    if beta == 0:
        (torch.mm if x.ndim == 2 else torch.bmm)(symmetric, x, out=output)
        if alpha != 1:
            output.mul_(alpha)
    else:
        (torch.addmm if x.ndim == 2 else torch.baddbmm)(
            addend, symmetric, x, alpha=alpha, beta=beta, out=output
        )


def _cuda_eligible(
    operation: str,
    *matrices: Tensor,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    tile: Optional[str] = None,
    raster: int = 1,
) -> bool:
    x = matrices[-2]
    operands = matrices + ((addend,) if beta != 0 and addend is not None else ())
    return all(plan.supports(matrix) for matrix in operands) and (
        tile is None
        or any(
            candidate["name"] == tile and plan.layout(x) in candidate["input_layouts"]
            for candidate in cuda.tiles(operation)
        )
    )


def _cuda_measured(
    operation: str,
    *matrices: Tensor,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    tile: Optional[str] = None,
    raster: int = 1,
) -> bool:
    if not _cuda_eligible(
        operation,
        *matrices,
        addend=addend,
        alpha=alpha,
        beta=beta,
        tile=tile,
        raster=raster,
    ):
        return False
    return (
        plan.probe(
            operation, matrices[-2], output=matrices[-1], addend=beta != 0
        ).backend
        == "cuda"
    )


syrk_dispatcher = Dispatcher(
    "syrk",
    (
        Backend("cuda", cuda.syrk_out, partial(_cuda_eligible, "syrk"), auto=False),
        Backend("measured", cuda.syrk_out, partial(_cuda_measured, "syrk")),
        Backend("torch", _torch_syrk),
    ),
)

symm_dispatcher = Dispatcher(
    "symm",
    (
        Backend("cuda", cuda.symm_out, partial(_cuda_eligible, "symm"), auto=False),
        Backend("measured", cuda.symm_out, partial(_cuda_measured, "symm")),
        Backend("torch", _torch_symm),
    ),
)

_selection_cache: Dict[Tuple[Any, ...], Callable[..., None]] = {}


def _selection_key(operation: str, matrices, kwargs) -> Optional[Tuple[Any, ...]]:
    token = selection_cache_token(operation)
    if token is None:
        return None
    addend = kwargs.get("addend")
    beta = kwargs.get("beta", 0) != 0
    operands = matrices + ((addend,) if beta and addend is not None else ())
    metadata = tuple(
        (
            tuple(x.shape),
            x.stride(),
            x.dtype,
            x.device,
            x.requires_grad,
            x.data_ptr() % 16,
        )
        for x in operands
    )
    return (
        token,
        plan.revision(),
        operation,
        metadata,
        beta,
        kwargs.get("tile"),
        kwargs.get("raster"),
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.are_deterministic_algorithms_enabled(),
    )


def select(
    operation: str, *matrices: Tensor, backend: Optional[str] = None, **kwargs: Any
) -> Callable[..., None]:
    """Resolve once; callers can reuse the selected function inside a recurrence."""
    if operation not in ("syrk", "symm"):
        raise ValueError("operation must be syrk or symm")
    dispatcher = syrk_dispatcher if operation == "syrk" else symm_dispatcher
    if backend == "torch":
        return dispatcher.select(*matrices, explicit="torch", **kwargs)
    key = _selection_key(operation, matrices, kwargs) if backend is None else None
    cached = _selection_cache.get(key) if key is not None else None
    if cached is not None:
        return cached
    selected = dispatcher.select(*matrices, explicit=backend, **kwargs)
    decision = plan.probe(
        operation, matrices[-2], output=matrices[-1], addend=kwargs.get("beta", 0) != 0
    )
    options = {"tile": kwargs.get("tile") or decision.tile}
    if operation == "symm":
        options["raster"] = kwargs.get("raster", decision.raster)
    function = partial(selected, **options)
    if key is not None:
        if len(_selection_cache) >= 128:
            _selection_cache.clear()
        _selection_cache[key] = function
    return function


def _validate(
    x: Tensor,
    output: Tensor,
    shape,
    operands,
    addend: Optional[Tensor],
    alpha: float,
    beta: float,
) -> None:
    if any(t.ndim != x.ndim for t in operands) or tuple(output.shape) != tuple(shape):
        raise ValueError("matrix shape mismatch")
    if not math.isfinite(alpha) or not math.isfinite(beta):
        raise ValueError("coefficients must be finite")
    if beta != 0 and addend is None:
        raise ValueError("nonzero beta requires an addend")
    if beta != 0:
        if addend.shape != output.shape:
            raise ValueError("addend shape mismatch")
        operands = (*operands, addend)
    for tensor in operands:
        if tensor.device != output.device or tensor.dtype != output.dtype:
            raise ValueError("matrix device or dtype mismatch")
        if torch._C._is_alias_of(output, tensor):
            raise ValueError("output must not alias inputs")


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
    """Compute alpha * X X.T + beta * C into output."""
    if x.ndim not in (2, 3):
        raise ValueError("expected a matrix or matrix batch")
    _validate(
        x, output, (*x.shape[:-2], x.size(-2), x.size(-2)), (x,), addend, alpha, beta
    )
    select(
        "syrk",
        x,
        output,
        backend=backend,
        addend=addend,
        alpha=alpha,
        beta=beta,
        tile=tile,
    )(x, output, addend=addend, alpha=alpha, beta=beta)


def symm_out(
    symmetric: Tensor,
    x: Tensor,
    output: Tensor,
    *,
    addend: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    backend: Optional[str] = None,
    tile: Optional[str] = None,
    raster: Optional[int] = None,
) -> None:
    """Compute alpha * S X + beta * C into output."""
    _validate(x, output, x.shape, (symmetric, x), addend, alpha, beta)
    if x.ndim not in (2, 3) or symmetric.shape != (
        *x.shape[:-2],
        x.size(-2),
        x.size(-2),
    ):
        raise ValueError("symmetric matrix shape mismatch")
    options = {"tile": tile}
    if raster is not None:
        options["raster"] = raster
    select(
        "symm",
        symmetric,
        x,
        output,
        backend=backend,
        addend=addend,
        alpha=alpha,
        beta=beta,
        **options,
    )(symmetric, x, output, addend=addend, alpha=alpha, beta=beta)


def _use_row_work(x: Tensor, steps: int, backend: str) -> bool:
    if backend != "auto" or x.is_contiguous() or steps <= 1:
        return False
    return (
        plan.probe("syrk", x).backend != "cuda"
        and plan.probe("syrk", x, input_layout="row").backend == "cuda"
    )


def _choice(operation: str, selected) -> Optional[Tuple[bool, str, int]]:
    if not isinstance(selected, partial):
        return None
    kernel_op = cuda.syrk_out if operation == "syrk" else cuda.symm_out
    torch_op = _torch_syrk if operation == "syrk" else _torch_symm
    if selected.func is kernel_op:
        return True, selected.keywords["tile"], selected.keywords.get("raster", 1)
    if selected.func is torch_op:
        return False, "", 1
    return None


def _normalize_input(matrix: Tensor, eps: float, backend: str) -> Tuple[Tensor, bool]:
    use_cuda = (
        backend == "auto"
        and matrix.is_cuda
        and not matrix.requires_grad
        and not torch.are_deterministic_algorithms_enabled()
        and plan.cuda_enabled()
        and cuda.is_available()
    )
    if use_cuda:
        x = cuda.normalize(matrix, eps)
        tall = x.size(-2) > x.size(-1)
        return (x.transpose(-2, -1) if tall else x), tall
    x = matrix.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.transpose(-2, -1)
    x.div_(
        (x.norm() if x.ndim == 2 else x.norm(dim=(-2, -1), keepdim=True)).clamp(min=eps)
    )
    return x, tall


def newton_schulz(
    matrix: Tensor,
    coefficients: Tuple[float, float, float],
    steps: int = 5,
    eps: float = 1e-7,
    *,
    backend: str = "torch",
) -> Tensor:
    """Orthogonalize a matrix or independent matrix batch with BF16 NS."""
    if matrix.ndim not in (2, 3) or len(coefficients) != 3 or not 0 <= steps < 100:
        raise ValueError("invalid Newton-Schulz matrix, coefficients or steps")
    if backend not in ("torch", "auto"):
        raise ValueError("backend must be torch or auto")
    a, b, c = coefficients

    # Single-launch fused small-M path (Pass 0 normalize + all steps, zero cuBLAS).
    if backend == "auto" and plan.uses_fused_small_m(matrix, steps):
        m = matrix.size(-2)
        gram = torch.empty(
            (*matrix.shape[:-2], m, m), dtype=torch.bfloat16, device=matrix.device
        )
        polynomial = torch.empty_like(gram)
        work = torch.empty(matrix.shape, dtype=torch.bfloat16, device=matrix.device)
        spare = (
            torch.empty_like(work)
            if (steps > 1 or matrix.dtype != torch.bfloat16)
            else work
        )
        first_gram = select("syrk", work, gram)
        polynomial_op = select("syrk", gram, polynomial, addend=gram, alpha=c, beta=b)
        update_op = select("symm", polynomial, work, spare, addend=work, beta=a)
        choices = (
            _choice("syrk", first_gram),
            _choice("syrk", first_gram),
            _choice("syrk", polynomial_op),
            _choice("symm", update_op),
            _choice("symm", update_op),
            _choice("symm", update_op),
        )
        if all(choice is not None for choice in choices) and choices[0][0]:
            return cuda.iterate(
                matrix,
                gram,
                polynomial,
                work,
                spare,
                None,
                steps,
                a,
                b,
                c,
                choices,
                fused=True,
                norm_eps=eps,
            )

    x, tall = _normalize_input(matrix, eps, backend)
    if steps == 0:
        return x.transpose(-2, -1) if tall else x
    gram = torch.empty(
        (*x.shape[:-2], x.size(-2), x.size(-2)), dtype=x.dtype, device=x.device
    )
    polynomial = torch.empty_like(gram)
    explicit = "torch" if backend == "torch" else None
    row_work = _use_row_work(x, steps, backend)
    work = (
        torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if row_work
        else torch.empty_like(x)
    )
    spare = torch.empty_like(work) if steps > 1 else work
    final = torch.empty_like(x) if row_work else None
    first_gram = select("syrk", x, gram, backend=explicit)
    gram_op = select("syrk", work, gram, backend=explicit) if row_work else first_gram
    polynomial_op = select(
        "syrk", gram, polynomial, backend=explicit, addend=gram, alpha=c, beta=b
    )
    first_update = select(
        "symm", polynomial, x, work, backend=explicit, addend=x, beta=a
    )
    update_op = (
        select("symm", polynomial, work, spare, backend=explicit, addend=work, beta=a)
        if row_work
        else first_update
    )
    final_update = (
        select("symm", polynomial, work, final, backend=explicit, addend=work, beta=a)
        if final is not None
        else update_op
    )
    if backend == "auto" and x.is_cuda and cuda.is_available():
        choices = (
            _choice("syrk", first_gram),
            _choice("syrk", gram_op),
            _choice("syrk", polynomial_op),
            _choice("symm", first_update),
            _choice("symm", update_op),
            _choice("symm", final_update),
        )
        if all(choice is not None for choice in choices):
            x = cuda.iterate(
                x, gram, polynomial, work, spare, final, steps, a, b, c, choices
            )
            return x.transpose(-2, -1) if tall else x
    for iteration in range(steps):
        (first_gram if iteration == 0 else gram_op)(x, gram)
        polynomial_op(gram, polynomial, addend=gram, alpha=c, beta=b)
        output = (
            final
            if final is not None and iteration == steps - 1
            else (work if iteration % 2 == 0 else spare)
        )
        operation = (
            first_update
            if iteration == 0
            else final_update
            if output is final
            else update_op
        )
        operation(polynomial, x, output, addend=x, beta=a)
        x = output
    return x.transpose(-2, -1) if tall else x


__all__ = [
    "newton_schulz",
    "select",
    "symm_dispatcher",
    "symm_out",
    "syrk_dispatcher",
    "syrk_out",
]
