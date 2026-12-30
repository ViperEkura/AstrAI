from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.cross_entropy import is_available, linear_cross_entropy
from astrai.extension.float8.autocast import active_fp8_config
from astrai.extension.float8.state import FP8LinearState, fp8_linear
from astrai.extension.gemm import gemm as _native_gemm
from astrai.extension.runtime import is_available as _ext_available
from astrai.extension.runtime import snapshot_op_selection
from astrai.model.components.initialization import should_initialize


class _ConsistentBF16Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Optional[Tensor]) -> Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        x2d = x.reshape(-1, x.shape[-1])
        out = _native_gemm(x2d, weight, bias, split_k=-1)
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, weight = ctx.saved_tensors
        g2d = grad_output.reshape(-1, grad_output.shape[-1])
        x2d = x.reshape(-1, x.shape[-1])
        grad_x = (g2d @ weight).reshape_as(x) if ctx.needs_input_grad[0] else None
        grad_w = g2d.t() @ x2d if ctx.needs_input_grad[1] else None
        grad_b = g2d.sum(0) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return grad_x, grad_w, grad_b


def consistent_linear(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    *,
    consistent: Optional[bool] = None,
) -> Tensor:
    """Linear projection that routes BF16 CUDA to batch-invariant gemm in consistent mode."""
    use_consistent = (
        snapshot_op_selection().choice("attention")[0] == "cuda_consistent"
        if consistent is None
        else consistent
    )
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and use_consistent
        and _ext_available("gemm")
    ):
        if torch.is_grad_enabled() and (
            x.requires_grad
            or weight.requires_grad
            or (bias is not None and bias.requires_grad)
        ):
            return _ConsistentBF16Linear.apply(x, weight, bias)
        x2d = x.reshape(-1, x.shape[-1])
        return _native_gemm(x2d, weight, bias, split_k=-1).reshape(
            *x.shape[:-1], weight.shape[0]
        )
    return F.linear(x, weight, bias)


class Linear(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, bias: bool = False, init_std: float = 0.02
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_dim, in_dim)))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        self.init_std = init_std
        self._fp8_state = FP8LinearState()
        # A module must never hand out the bytes torch.empty left behind;
        # models built through AutoRegressiveLM re-init via apply(), but
        # standalone components have no such pass.
        self.reset_parameters()

    def reset_parameters(self):
        if not should_initialize():
            return
        nn.init.normal_(self.weight, mean=0.0, std=self.init_std)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / (fan_in**0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        cfg = active_fp8_config()
        if cfg is not None and cfg.enabled:
            return fp8_linear(
                x,
                self.weight,
                self.bias,
                state=self._fp8_state,
                recipe=cfg.recipe,
                fp8_format=cfg.fp8_format,
            )
        return consistent_linear(x, self.weight, self.bias)


class LinearCrossEntropyHead(Linear):
    """Language-model head that can compute CE inside its FSDP forward."""

    def forward(
        self,
        x: Tensor,
        targets: Optional[Tensor] = None,
        *,
        label_smoothing: float = 0.0,
        chunk_size: int = 512,
        loss_fn: Optional[Callable[[Tensor, Tensor, Optional[Tensor]], Any]] = None,
    ) -> Any:
        if loss_fn is not None:
            return loss_fn(x, self.weight, self.bias)
        if targets is None:
            return super().forward(x)
        if targets.shape != x.shape[:-1]:
            raise ValueError("targets must match the training token shape")

        if self.bias is None and x.is_cuda and is_available():
            return linear_cross_entropy(
                x.reshape(-1, x.shape[-1]),
                self.weight,
                targets.reshape(-1),
                label_smoothing=label_smoothing,
                chunk_size=chunk_size,
            )
        logits = super().forward(x)
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            targets.reshape(-1),
            label_smoothing=label_smoothing,
            reduction="sum",
        )
