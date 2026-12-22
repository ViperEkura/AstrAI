"""Muon matrix optimizer supporting plain tensors, N-D DTensors, and CPU offload."""

from typing import List, Optional, Tuple

import torch
from torch import Tensor, optim
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

from astrai.extension.newton_schulz import newton_schulz
from astrai.parallel.sharding import local_view, map_full_2d, validate_sharded_2d

__all__ = ["Muon"]


def _resolve_backend(use_ns_kernels: bool, ns_backend: Optional[str]) -> str:
    if ns_backend is None:
        return "auto" if use_ns_kernels else "torch"
    if ns_backend == "cuda":
        return "auto"
    if ns_backend not in ("torch", "auto"):
        raise ValueError("ns_backend must be torch, cuda or auto")
    return ns_backend


def _orthogonalize(
    matrix: Tensor,
    *,
    nesterov: bool,
    coefficients: Tuple[float, float, float],
    steps: int,
    eps: float,
    backend: str,
    reuse_ns_buffers: bool,
) -> Tensor:
    if not nesterov and matrix.dtype == torch.bfloat16:
        # Both PyTorch's _zeropower_via_newtonschulz and newton_schulz normalize
        # BF16 inputs in place; clone so raw EMA momentum buffers stay untouched.
        matrix = matrix.clone()
    if backend == "auto" or reuse_ns_buffers:
        return newton_schulz(matrix, coefficients, steps, eps, backend=backend)
    if matrix.ndim == 2:
        return _zeropower_via_newtonschulz(matrix, coefficients, steps, eps)
    return torch.stack(
        [
            _zeropower_via_newtonschulz(item, coefficients, steps, eps)
            for item in matrix.unbind(0)
        ]
    )


class Muon(optim.Muon):
    """Muon optimizer with unified local/N-D DTensor Newton-Schulz orthogonalization."""

    def __init__(
        self,
        params,
        *,
        reuse_ns_buffers: bool = False,
        use_ns_kernels: bool = False,
        ns_batch_size: int = 4,
        ns_backend: Optional[str] = None,
        batch_ns_updates: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(params, **kwargs)
        if not isinstance(ns_batch_size, int) or ns_batch_size < 1:
            raise ValueError("ns_batch_size must be a positive integer")
        if batch_ns_updates is not None and not isinstance(batch_ns_updates, bool):
            raise ValueError("batch_ns_updates must be a boolean or None")
        for group in self.param_groups:
            for param in group["params"]:
                validate_sharded_2d(param, "Muon")
        self.reuse_ns_buffers = reuse_ns_buffers
        self.ns_batch_size = ns_batch_size
        self.ns_backend = _resolve_backend(use_ns_kernels, ns_backend)
        self.batch_ns_updates = (
            use_ns_kernels if batch_ns_updates is None else batch_ns_updates
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        batch_size = self.ns_batch_size if self.batch_ns_updates else 1
        for group in self.param_groups:
            params: List[Tensor] = []
            grads: List[Tensor] = []
            bufs: List[Tensor] = []
            self._init_group(group, params, grads, bufs)
            if not params:
                continue
            for param in params:
                validate_sharded_2d(param, "Muon")

            lr = group["lr"].item() if isinstance(group["lr"], Tensor) else group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            coefficients = group["ns_coefficients"]
            steps = group["ns_steps"]
            eps = group["eps"]
            adjust_lr_fn = group["adjust_lr_fn"]

            items = []
            for param, grad, buf in zip(params, grads, bufs):
                local_grad = local_view(grad)
                local_buf = local_view(buf)
                local_buf.lerp_(local_grad, 1 - momentum)
                local_upd = (
                    local_grad.lerp(local_buf, momentum) if nesterov else local_buf
                )
                items.append((param, local_upd))

            directions = map_full_2d(
                items,
                lambda full: _orthogonalize(
                    full,
                    nesterov=nesterov,
                    coefficients=coefficients,
                    steps=steps,
                    eps=eps,
                    backend=self.ns_backend,
                    reuse_ns_buffers=self.reuse_ns_buffers,
                ),
                batch_size=batch_size,
            )
            for param, local_dir in zip(params, directions):
                local_p = local_view(param)
                adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)
                local_p.mul_(1 - lr * weight_decay)
                local_p.add_(local_dir, alpha=-adjusted_lr)

        return loss
