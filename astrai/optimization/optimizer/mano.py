"""Mano manifold optimizer for two-dimensional matrices (plain & 1D/2D+ DTensor)."""

import math
from typing import List

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard
from torch.optim import Optimizer


def _shard_groups_for_dim(param: Tensor, dim: int) -> List[dist.ProcessGroup]:
    """Return process groups along every mesh axis that shards logical axis *dim*."""
    if not isinstance(param, DTensor):
        return []
    target = dim % param.ndim
    groups: List[dist.ProcessGroup] = []
    mesh = param.device_mesh
    for mesh_dim, placement in enumerate(param.placements):
        if isinstance(placement, Shard) and (placement.dim % param.ndim) == target:
            if mesh.size(mesh_dim) > 1:
                groups.append(mesh.get_group(mesh_dim))
    return groups


def _reduce_sum(tensor: Tensor, groups: List[dist.ProcessGroup]) -> Tensor:
    for group in groups:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    return tensor


class Mano(Optimizer):
    """Manifold Normalized Optimizer for two-dimensional matrices.

    Projects momentum onto the tangent space of the Oblique manifold (alternating
    axis-wise tangent projection) and normalizes it. Supports arbitrary 1D/2D+
    ``DTensor`` sharding via lightweight vector ``all_reduce`` along whichever
    mesh dimension(s) shard the active axis—no full-matrix gather is required.
    """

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
                if param.ndim != 2:
                    raise ValueError(
                        f"Mano only supports 2D matrices, got shape {tuple(param.shape)}"
                    )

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

                if isinstance(param, DTensor):
                    local_param = param.to_local()
                    local_grad = grad.to_local() if isinstance(grad, DTensor) else grad
                    local_buf = (
                        momentum_buffer.to_local()
                        if isinstance(momentum_buffer, DTensor)
                        else momentum_buffer
                    )
                    reduce_groups = _shard_groups_for_dim(param, dim)
                    local_buf.mul_(momentum).add_(local_grad)
                    local_update = (
                        local_grad.add(local_buf, alpha=momentum)
                        if nesterov
                        else local_buf
                    )
                    dot = torch.sum(local_update * local_param, dim=dim, keepdim=True)
                    _reduce_sum(dot, reduce_groups)
                    local_tangent = local_update - dot * local_param
                    sq_norm = torch.sum(
                        local_tangent * local_tangent, dim=dim, keepdim=True
                    )
                    _reduce_sum(sq_norm, reduce_groups)
                    if local_param.numel() > 0:
                        local_direction = local_tangent / (sq_norm.sqrt() + eps)
                        if weight_decay != 0:
                            local_param.mul_(1 - lr * weight_decay)
                        adjusted_lr = lr * 0.2 * math.sqrt(param.shape[dim])
                        local_param.add_(local_direction, alpha=-adjusted_lr)
                    state["momentum_buffer"] = momentum_buffer
                    continue

                momentum_buffer.mul_(momentum).add_(grad)
                update = (
                    grad.add(momentum_buffer, alpha=momentum)
                    if nesterov
                    else momentum_buffer
                )

                tangent = update - (
                    torch.sum(update * param.data, dim=dim, keepdim=True) * param.data
                )
                direction = tangent / (
                    torch.norm(tangent, p=2, dim=dim, keepdim=True) + eps
                )

                if weight_decay != 0:
                    param.mul_(1 - lr * weight_decay)
                adjusted_lr = lr * 0.2 * math.sqrt(direction.shape[dim])
                param.add_(direction, alpha=-adjusted_lr)
                state["momentum_buffer"] = momentum_buffer

            group["steps"] += 1

        return loss
