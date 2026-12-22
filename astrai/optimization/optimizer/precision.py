"""Single-device FP32-master precision wrapper and DTensor optimizer state re-exports."""

from typing import Any, Dict, Iterable, List, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from astrai.optimization.optimizer.composite import CompositeOptimizer
from astrai.parallel.runtime.gradients import parameter_gradient
from astrai.parallel.tensor_ops import (
    gather_optimizer_state_dict,
    local_view,
    slice_optimizer_state_dict,
    transform_optimizer_state_dict,
)

__all__ = [
    "PrecisionOptimizer",
    "gather_optimizer_state_dict",
    "slice_optimizer_state_dict",
    "transform_optimizer_state_dict",
]


class PrecisionOptimizer(Optimizer):
    """Thin single-device FP32 master wrapper for BF16 compute models.

    Distributed runs (DDP / FSDP) store master weights natively via PyTorch
    FSDP2 ``MixedPrecisionPolicy`` and use unwrapped native optimizers.
    """

    supports_main_grad = True

    def __init__(self, optimizer: Optimizer):
        groups = optimizer.param_groups
        parameters = [p for group in groups for p in group["params"]]
        if any(local_view(p) is not p for p in parameters):
            raise ValueError(
                "PrecisionOptimizer is single-device only; use FSDP2/replicate "
                "MixedPrecisionPolicy for distributed runs"
            )
        if any(p.dtype not in (torch.float32, torch.bfloat16) for p in parameters):
            raise ValueError(
                "PrecisionOptimizer supports FP32 and BF16 compute parameters"
            )

        sub_optimizers = (
            optimizer.sub_optimizers
            if isinstance(optimizer, CompositeOptimizer)
            else (optimizer,)
        )
        if any(child.state for child in sub_optimizers):
            raise ValueError("Wrap the optimizer before its first update")

        self._model_params: List[nn.Parameter] = list(parameters)
        self._master_params: List[nn.Parameter] = [
            model
            if model.dtype == torch.float32
            else nn.Parameter(
                model.detach().to(dtype=torch.float32, copy=True),
                requires_grad=model.requires_grad,
            )
            for model in self._model_params
        ]

        masters = dict(zip(self._model_params, self._master_params))
        for group in groups:
            group["params"] = [masters.get(p, p) for p in group["params"]]

        super().__init__(groups, optimizer.defaults)
        self.optimizer = optimizer
        self.param_groups = optimizer.param_groups
        self.state = optimizer.state

    def master_state_dict(
        self, named_parameters: Iterable[Tuple[str, nn.Parameter]]
    ) -> Dict[str, torch.Tensor]:
        masters = dict(zip(self._model_params, self._master_params))
        return {
            name: masters[p].detach() for name, p in named_parameters if p in masters
        }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for model, master in zip(self._model_params, self._master_params):
            grad = parameter_gradient(model)
            if grad is None:
                master.grad = None
            elif grad.dtype == torch.float32:
                master.grad = grad.detach()
            else:
                master.grad = grad.detach().float()
        result = self.optimizer.step()
        for model, master in zip(self._model_params, self._master_params):
            if model is not master:
                model.data.copy_(master.data)
        return loss if closure is not None else result

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for p in self._model_params:
            if getattr(p, "main_grad", None) is not None:
                if set_to_none:
                    p.main_grad = None
                else:
                    p.main_grad.zero_()
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    if p.grad.grad_fn is not None:
                        p.grad.detach_()
                    else:
                        p.grad.requires_grad_(False)
                    p.grad.zero_()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "master_params": [p.detach() for p in self._master_params],
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: Dict[str, Any]):
        if "master_params" not in state_dict or "optimizer" not in state_dict:
            raise ValueError(
                "Checkpoint has no master weights. Start a new run from "
                "its model weights with load_state_dict.optimizer=False; "
                "previously rounded updates cannot be recovered."
            )
        saved_masters = state_dict["master_params"]
        if len(saved_masters) != len(self._model_params) or any(
            v.dtype != torch.float32 or v.shape != m.shape
            for v, m in zip(saved_masters, self._model_params)
        ):
            raise ValueError("Checkpoint master weights do not match the model")

        self.optimizer.load_state_dict(state_dict["optimizer"])
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state

        for model, master, value in zip(
            self._model_params, self._master_params, saved_masters
        ):
            master.data.copy_(value.to(device=master.device, dtype=torch.float32))
            if model is not master:
                model.data.copy_(master.data)
