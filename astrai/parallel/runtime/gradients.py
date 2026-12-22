"""Local FP32 main-gradient accumulation for single-device BF16 compute models."""

from functools import partial
from typing import Dict, List, Optional

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from astrai.parallel.tensor_ops import global_grad_norm


def parameter_gradient(parameter: nn.Parameter) -> Optional[torch.Tensor]:
    """Return the accumulated main gradient, or the native autograd gradient."""
    main_grad = getattr(parameter, "main_grad", None)
    return main_grad if main_grad is not None else parameter.grad


def clip_model_gradients(model, max_norm):
    gradients = [
        g for p in model.parameters() if (g := parameter_gradient(p)) is not None
    ]
    return global_grad_norm(gradients, max_norm=max_norm)


def _accumulate_gradient(
    accumulator: "MainGradientAccumulator", parameter: nn.Parameter
) -> None:
    gradient = parameter.grad
    if gradient is None:
        return
    if gradient.is_sparse:
        raise NotImplementedError("Main gradients require dense gradients")
    target = accumulator.views[parameter]
    if parameter.main_grad is None:
        target.copy_(gradient)
        parameter.main_grad = target
    else:
        target.add_(gradient)
    parameter.grad = None


class MainGradientAccumulator:
    """Accumulate local backward gradients in contiguous FP32 storage.

    Used on single-device ``dp.mode="none"`` (and PPO critic / standalone PP
    tests) when compute weights are BF16 while master weights stay FP32.
    Distributed data parallelism uses PyTorch FSDP2 ``MixedPrecisionPolicy``
    instead.
    """

    def __init__(self, model: nn.Module, dtype: torch.dtype = torch.float32):
        if dtype != torch.float32:
            raise ValueError("MainGradientAccumulator supports float32 only")
        self.dtype = dtype
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        if any(isinstance(p, DTensor) for p in self.parameters):
            raise NotImplementedError("Main gradients do not support DTensor")
        if any(p.dtype not in (torch.float32, torch.bfloat16) for p in self.parameters):
            raise ValueError("Main gradients support FP32 and BF16 parameters")
        if any(hasattr(p, "main_grad") for p in self.parameters):
            raise ValueError("Model already has a main-gradient owner")
        self.views: Dict[nn.Parameter, torch.Tensor] = {}
        self.buffers: List[torch.Tensor] = []
        by_device: Dict[torch.device, List[nn.Parameter]] = {}
        for parameter in self.parameters:
            by_device.setdefault(parameter.device, []).append(parameter)
        for device, group in by_device.items():
            storage = torch.empty(
                sum(p.numel() for p in group), device=device, dtype=self.dtype
            )
            self.buffers.append(storage)
            offset = 0
            for parameter in group:
                self.views[parameter] = storage[
                    offset : offset + parameter.numel()
                ].view_as(parameter)
                parameter.main_grad = None
                offset += parameter.numel()
        self.handles = [
            p.register_post_accumulate_grad_hook(partial(_accumulate_gradient, self))
            for p in self.parameters
        ]

    def close(self) -> None:
        if not self.handles:
            return
        for handle in self.handles:
            handle.remove()
        for parameter in self.parameters:
            del parameter.main_grad
        self.handles.clear()
        self.views.clear()
        self.buffers.clear()
