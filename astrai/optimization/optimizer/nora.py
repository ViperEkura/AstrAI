"""Nora (Normalized Orthogonal Row Alignment) matrix optimizer (plain & 1D/2D+ DTensor)."""

import math
from typing import List

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard
from torch.optim import Optimizer

NORA_EPS = 1e-10


def _col_shard_groups(param: Tensor) -> List[dist.ProcessGroup]:
    """Return process groups along every mesh axis that shards the last (row) dim."""
    if not isinstance(param, DTensor):
        return []
    last_dim = param.ndim - 1
    groups: List[dist.ProcessGroup] = []
    mesh = param.device_mesh
    for mesh_dim, placement in enumerate(param.placements):
        if isinstance(placement, Shard) and (placement.dim % param.ndim) == last_dim:
            if mesh.size(mesh_dim) > 1:
                groups.append(mesh.get_group(mesh_dim))
    return groups


def _reduce_sum(tensor: Tensor, groups: List[dist.ProcessGroup]) -> Tensor:
    for group in groups:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    return tensor


def _row_normalize(
    tensor: Tensor, eps: float, groups: List[dist.ProcessGroup] = ()
) -> Tensor:
    sq = (tensor * tensor).sum(dim=-1, keepdim=True)
    if groups:
        _reduce_sum(sq, groups)
    return tensor / sq.sqrt().clamp(min=eps)


def nora_direction(
    update: Tensor,
    param: Tensor,
    eps: float = NORA_EPS,
    *,
    col_groups: List[dist.ProcessGroup] = (),
) -> Tensor:
    """Project an update onto each parameter row's tangent space and normalize.

    When *col_groups* is non-empty (e.g. TP Rowwise ``Shard(1)`` or 2D
    ``(Shard(0), Shard(1))``), partial row norms and dot products are reduced
    over *col_groups* with ``O(rows_local)`` communication—no matrix gather.
    """
    theta_hat = _row_normalize(param.to(torch.float32), eps, col_groups)
    update_fp32 = update.to(torch.float32)
    dot = (update_fp32 * theta_hat).sum(dim=-1, keepdim=True)
    if col_groups:
        _reduce_sum(dot, col_groups)
    radial = dot * theta_hat
    direction = _row_normalize(update_fp32 - radial, eps, col_groups)
    return direction.to(update.dtype)


def nora_lr_scale(lr: float, shape: torch.Size) -> float:
    """Scale Nora's LR for tall ``[d_out, d_in]`` linear weights."""
    return lr * math.sqrt(max(1.0, shape[-2] / shape[-1]))


class Nora(Optimizer):
    """Normalized Orthogonal Row Alignment for two-dimensional matrices.

    Natively supports plain tensors and arbitrary 1D/2D+ ``DTensor`` placements
    (including FSDP ``Shard(0)``, TP Colwise ``Shard(0)``, and TP Rowwise
    ``Shard(1)``) without full-matrix gathers.
    """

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
                if param.ndim != 2:
                    raise ValueError(
                        f"Nora only supports 2D matrices, got shape {tuple(param.shape)}"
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
            beta = group["beta"]
            nesterov = group["nesterov"]
            eps = group["eps"]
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

                if isinstance(param, DTensor):
                    local_param = param.to_local()
                    local_grad = grad.to_local() if isinstance(grad, DTensor) else grad
                    local_buf = (
                        momentum_buffer.to_local()
                        if isinstance(momentum_buffer, DTensor)
                        else momentum_buffer
                    )
                    col_groups = _col_shard_groups(param)
                    local_buf.lerp_(local_grad, 1 - beta)
                    local_update = (
                        local_grad.lerp(local_buf, momentum) if nesterov else local_buf
                    )
                    local_dir = nora_direction(
                        local_update, local_param, eps, col_groups=col_groups
                    )
                    if local_param.numel() > 0:
                        if weight_decay != 0:
                            local_param.mul_(1 - lr * weight_decay)
                        local_param.add_(
                            local_dir, alpha=-nora_lr_scale(lr, param.shape)
                        )
                    state["momentum_buffer"] = momentum_buffer
                    continue

                momentum_buffer.lerp_(grad, 1 - beta)
                update = (
                    grad.lerp(momentum_buffer, momentum)
                    if nesterov
                    else momentum_buffer
                )
                direction = nora_direction(update, param, eps)

                if weight_decay != 0:
                    param.mul_(1 - lr * weight_decay)
                param.add_(direction, alpha=-nora_lr_scale(lr, param.shape))
                state["momentum_buffer"] = momentum_buffer

        return loss
