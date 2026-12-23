"""Mano manifold optimizer for two-dimensional matrices.

Projects momentum onto the tangent space of the Oblique manifold (alternating
axis-wise tangent projection) and normalizes it.

Reference: https://arxiv.org/abs/2601.23000
"""

import math
from typing import List, Tuple

import torch
from torch import Tensor
from torch.optim import Optimizer

from astrai.parallel.sharding import local_view, map_full_2d, validate_sharded_2d

__all__ = ["Mano"]


def _mano_direction(update: Tensor, param: Tensor, dim: int, eps: float) -> Tensor:
    tangent = update - (torch.sum(update * param, dim=dim, keepdim=True) * param)
    return tangent / (torch.norm(tangent, p=2, dim=dim, keepdim=True) + eps)


class Mano(Optimizer):
    """Manifold Normalized Optimizer for two-dimensional matrices."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        eps: float = 1e-8,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        if not 0 <= momentum <= 1:
            raise ValueError(f"Invalid momentum: {momentum}")
        if eps <= 0:
            raise ValueError(f"Invalid epsilon: {eps}")

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "eps": eps,
            "steps": 0,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for param in group["params"]:
                validate_sharded_2d(param, "Mano")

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
            nesterov = group["nesterov"]
            eps = group["eps"]
            dim = group["steps"] % 2

            items: List[Tuple[Tensor, Tensor]] = []
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("Mano does not support sparse gradients")

                grad = param.grad
                state = self.state[param]
                momentum_buffer = state.get("momentum_buffer")
                if momentum_buffer is None:
                    momentum_buffer = torch.zeros_like(grad)
                    state["momentum_buffer"] = momentum_buffer
                local_buf = local_view(momentum_buffer)
                local_grad = local_view(grad)
                local_buf.mul_(momentum).add_(local_grad)
                local_upd = (
                    local_grad.add(local_buf, alpha=momentum) if nesterov else local_buf
                )
                items.append((param, local_upd))

            directions = map_full_2d(
                items,
                lambda upd, full_p: _mano_direction(upd, full_p, dim, eps),
                include_param=True,
            )
            for (param, _), local_dir in zip(items, directions):
                local_p = local_view(param)
                if weight_decay != 0:
                    local_p.mul_(1 - lr * weight_decay)
                adjusted_lr = lr * 0.2 * math.sqrt(param.shape[dim])
                local_p.add_(local_dir, alpha=-adjusted_lr)

            group["steps"] += 1

        return loss
