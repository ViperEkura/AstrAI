"""Nesterov AdamW scalar optimizer (plain & 1D/2D+ DTensor)."""

from typing import Tuple

import torch
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer


class NAdamW(Optimizer):
    """AdamW using the reference Nesterov first-moment update."""

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ):
        beta1, beta2 = betas
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError(f"Invalid betas: {betas}")
        if eps <= 0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("NAdamW does not support sparse gradients")

                grad = param.grad
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(param)
                    state["v"] = torch.zeros_like(param)

                state["step"] += 1
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]

                if isinstance(param, DTensor):
                    local_p = param.to_local()
                    if local_p.numel() == 0:
                        continue
                    local_g = grad.to_local() if isinstance(grad, DTensor) else grad
                    local_m = (
                        state["m"].to_local()
                        if isinstance(state["m"], DTensor)
                        else state["m"]
                    )
                    local_v = (
                        state["v"].to_local()
                        if isinstance(state["v"], DTensor)
                        else state["v"]
                    )
                    local_m.mul_(beta1).add_(local_g, alpha=1 - beta1)
                    local_v.mul_(beta2).addcmul_(local_g, local_g, value=1 - beta2)
                    nesterov_moment = (
                        beta1 * local_m + (1 - beta1) * local_g
                    ) / bias_correction1
                    corrected_v = local_v / bias_correction2
                    if weight_decay != 0:
                        local_p.mul_(1 - lr * weight_decay)
                    local_p.addcdiv_(
                        nesterov_moment,
                        corrected_v.sqrt().add_(eps),
                        value=-lr,
                    )
                    continue

                first_moment = state["m"]
                second_moment = state["v"]
                first_moment.mul_(beta1).add_(grad, alpha=1 - beta1)
                second_moment.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                nesterov_moment = (
                    beta1 * first_moment + (1 - beta1) * grad
                ) / bias_correction1
                corrected_second_moment = second_moment / bias_correction2

                if weight_decay != 0:
                    param.mul_(1 - lr * weight_decay)
                param.addcdiv_(
                    nesterov_moment,
                    corrected_second_moment.sqrt().add_(eps),
                    value=-lr,
                )

        return loss
