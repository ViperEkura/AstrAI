"""Nora (Normalized Orthogonal Row Alignment) matrix optimizer."""

import math

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard
from torch.optim import Optimizer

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


def _validate_complete_rows(param: Tensor) -> None:
    if not isinstance(param, DTensor):
        return
    last_dim = param.ndim - 1
    for placement in param.placements:
        if isinstance(placement, Shard) and placement.dim % param.ndim == last_dim:
            raise ValueError(
                "Nora requires complete parameter rows, but this DTensor is sharded "
                "along its last dimension"
            )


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
                if param.ndim != 2:
                    raise ValueError(
                        f"Nora only supports 2D matrices, got shape {tuple(param.shape)}"
                    )
                _validate_complete_rows(param)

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
