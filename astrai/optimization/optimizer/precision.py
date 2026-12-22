"""Optimizer state helpers for DTensor checkpoints and single-device FP32 masters."""

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from astrai.optimization.optimizer.composite import CompositeOptimizer
from astrai.parallel.runtime.gradients import parameter_gradient
from astrai.parallel.tensor_ops import full_tensor, local_view, slice_into_local


def transform_optimizer_state_dict(
    optimizer: Optimizer,
    saved: Dict[str, Any],
    tensor_fn: Callable[
        [torch.Tensor, Optional[nn.Parameter], Optional[nn.Parameter]], torch.Tensor
    ],
    *,
    templates: Optional[Dict[nn.Parameter, nn.Parameter]] = None,
    scalar_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Recursively transform state tensors in an optimizer or ``CompositeOptimizer``."""
    if isinstance(optimizer, CompositeOptimizer):
        return {
            name: (
                transform_optimizer_state_dict(
                    sub,
                    saved[name],
                    tensor_fn,
                    templates=templates,
                    scalar_fn=scalar_fn,
                )
                if sub is not None and saved.get(name) is not None
                else saved.get(name)
            )
            for name, sub in optimizer._sub_optimizers.items()
        }

    params_by_idx = {
        idx: param
        for saved_g, live_g in zip(saved["param_groups"], optimizer.param_groups)
        for idx, param in zip(saved_g["params"], live_g["params"])
    }
    new_state: Dict[int, Dict[str, Any]] = {}
    for idx, state in saved["state"].items():
        param = params_by_idx.get(idx)
        tmpl = (
            templates.get(param)
            if (templates is not None and param is not None)
            else param
        )
        entry: Dict[str, Any] = {}
        for name, value in state.items():
            if not isinstance(value, torch.Tensor):
                entry[name] = value
            elif value.ndim > 0 and name != "step":
                entry[name] = tensor_fn(value, param, tmpl)
            elif scalar_fn is not None:
                entry[name] = scalar_fn(value)
            else:
                entry[name] = value
        new_state[idx] = entry
    return {**saved, "state": new_state}


def gather_optimizer_state_dict(
    optimizer: Optimizer,
    *,
    templates: Optional[Dict[nn.Parameter, nn.Parameter]] = None,
) -> Dict[str, Any]:
    """Collectively stream-gather an optimizer's state_dict to logical full CPU tensors."""
    return transform_optimizer_state_dict(
        optimizer,
        optimizer.state_dict(),
        lambda v, _p, tmpl: full_tensor(v, device="cpu", copy=True, template=tmpl),
        templates=templates,
        scalar_fn=lambda v: v.detach().to(device="cpu", copy=True),
    )


def slice_optimizer_state_dict(
    optimizer: Optimizer,
    saved: Dict[str, Any],
    *,
    templates: Optional[Dict[nn.Parameter, nn.Parameter]] = None,
    target_device: Optional[torch.device] = None,
    pin_memory: bool = False,
    wrap_dtensor: bool = True,
) -> Dict[str, Any]:
    """Slice logical full CPU tensors in *saved* to match *optimizer*'s local shards."""
    return transform_optimizer_state_dict(
        optimizer,
        saved,
        lambda v, p, tmpl: slice_into_local(
            v,
            tmpl,
            device=target_device
            if target_device is not None
            else (local_view(p).device if p is not None else v.device),
            dtype=v.dtype,
            pin_memory=pin_memory or (p is not None and local_view(p).is_pinned()),
            wrap=wrap_dtensor,
        ),
        templates=templates,
    )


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
