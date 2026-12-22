"""Nora (Normalized Orthogonal Row Alignment) matrix optimizer."""

import math
from typing import List, Tuple

import torch
from torch import Tensor
from torch.optim import Optimizer

from astrai.parallel.sharding import local_view, map_full_2d, validate_sharded_2d

__all__ = ["NORA_EPS", "Nora", "nora_direction", "nora_lr_scale"]

NORA_EPS = 1e-10


def _row_normalize(tensor: Tensor, eps: float) -> Tensor:
    return tensor / tensor.norm(dim=-1, keepdim=True).clamp(min=eps)


def nora_direction(update: Tensor, param: Tensor, eps: float = NORA_EPS) -> Tensor:
    """Project an update onto each parameter row's tangent space and normalize."""
    theta_hat = _row_normalize(param.to(torch.float32), eps)
    update_fp32 = update.to(torch.float32)
    radial = (update_fp32 * theta_hat).sum(dim=-1, keepdim=True) * theta_hat
    direction = _row_normalize(update_fp32 - radial, eps)
    return direction.to(update.dtype)


def nora_lr_scale(lr: float, shape: torch.Size) -> float:
    """Scale Nora's LR for tall ``[d_out, d_in]`` linear weights."""
    return lr * math.sqrt(max(1.0, shape[-2] / shape[-1]))


class Nora(Optimizer):
    """Normalized Orthogonal Row Alignment for two-dimensional matrices."""

    def __init__(
        self,
        params,
        lr: float = 5e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        beta: float = 0.95,
        nesterov: bool = True,
        eps: float = NORA_EPS,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        if not 0 <= momentum <= 1:
            raise ValueError(f"Invalid momentum: {momentum}")
        if not 0 <= beta < 1:
            raise ValueError(f"Invalid beta: {beta}")
        if eps <= 0:
            raise ValueError(f"Invalid epsilon: {eps}")

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "beta": beta,
            "nesterov": nesterov,
            "eps": eps,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for param in group["params"]:
                validate_sharded_2d(param, "Nora")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            beta = group["beta"]
            nesterov = group["nesterov"]
            eps = group["eps"]

            items: List[Tuple[Tensor, Tensor]] = []
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("Nora does not support sparse gradients")

                grad = param.grad
                state = self.state[param]
                momentum_buffer = state.get("momentum_buffer")
                if momentum_buffer is None:
                    momentum_buffer = torch.zeros_like(grad)
                    state["momentum_buffer"] = momentum_buffer
                local_buf = local_view(momentum_buffer)
                local_grad = local_view(grad)
                local_buf.lerp_(local_grad, 1 - beta)
                local_upd = (
                    local_grad.lerp(local_buf, momentum) if nesterov else local_buf
                )
                items.append((param, local_upd))

            directions = map_full_2d(
                items,
                lambda upd, full_p: nora_direction(upd, full_p, eps),
                include_param=True,
            )
            for (param, _), local_dir in zip(items, directions):
                local_p = local_view(param)
                if weight_decay != 0:
                    local_p.mul_(1 - lr * weight_decay)
                local_p.add_(local_dir, alpha=-nora_lr_scale(lr, param.shape))

        return loss
