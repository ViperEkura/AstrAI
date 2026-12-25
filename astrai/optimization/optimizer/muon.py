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
            by_dev_dtype: dict[
                tuple[torch.device, torch.dtype, torch.dtype],
                list[tuple[Tensor, Tensor]],
            ] = {}
            for param, grad, buf in zip(params, grads, bufs):
                local_grad = local_view(grad)
                local_buf = local_view(buf)
                by_dev_dtype.setdefault(
                    (local_buf.device, local_buf.dtype, local_grad.dtype), []
                ).append((local_buf, local_grad))
            nesterov_upd: dict[int, Tensor] = {}
            for (dev, buf_dt, grad_dt), pairs in by_dev_dtype.items():
                buf_list = [b for b, _ in pairs]
                grad_list = [g for _, g in pairs]
                if dev.type == "cuda" and buf_dt == grad_dt:
                    torch._foreach_lerp_(buf_list, grad_list, 1 - momentum)
                    if nesterov:
                        upds = torch._foreach_lerp(grad_list, buf_list, momentum)
                        for b, u in zip(buf_list, upds):
                            nesterov_upd[id(b)] = u
                else:
                    for b, g in pairs:
                        b.lerp_(g, 1 - momentum)
                        if nesterov:
                            nesterov_upd[id(b)] = g.lerp(b, momentum)
            if nesterov:
                for param, buf in zip(params, bufs):
                    items.append((param, nesterov_upd[id(local_view(buf))]))
            else:
                for param, buf in zip(params, bufs):
                    items.append((param, local_view(buf)))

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
            upd_groups: dict[
                tuple[torch.device, torch.dtype, torch.dtype, float],
                tuple[list[Tensor], list[Tensor]],
            ] = {}
            for param, local_dir in zip(params, directions):
                local_p = local_view(param)
                adjusted_lr = float(_adjust_lr(lr, adjust_lr_fn, param.shape))
                p_list, d_list = upd_groups.setdefault(
                    (local_p.device, local_p.dtype, local_dir.dtype, adjusted_lr),
                    ([], []),
                )
                p_list.append(local_p)
                d_list.append(local_dir)
            decay_factor = 1 - lr * weight_decay
            for (dev, p_dt, d_dt, adjusted_lr), (p_list, d_list) in upd_groups.items():
                if dev.type == "cuda" and p_dt == d_dt:
                    if weight_decay != 0.0:
                        torch._foreach_mul_(p_list, decay_factor)
                    torch._foreach_add_(p_list, d_list, alpha=-adjusted_lr)
                else:
                    for p_t, d_t in zip(p_list, d_list):
                        if weight_decay != 0.0:
                            p_t.mul_(decay_factor)
                        p_t.add_(d_t, alpha=-adjusted_lr)

        return loss
