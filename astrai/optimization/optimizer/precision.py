"""Composable FP32 update precision with unified DTensor and bucketed staging."""

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from astrai.optimization.optimizer.composite import CompositeOptimizer
from astrai.optimization.optimizer.offload import (
    DEFAULT_BUCKET_CAP_MB,
    BucketedStaging,
    state_dtype,
)
from astrai.parallel.runtime.gradients import parameter_gradient
from astrai.parallel.tensor_ops import (
    full_tensor,
    local_view,
    slice_into_local,
    wrap_like,
)
from astrai.torch_utils import resolve_dtype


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
            pin_memory=pin_memory,
            wrap=wrap_dtensor,
        ),
        templates=templates,
    )


class PrecisionOptimizer(Optimizer):
    """Compute updates in FP32 and persist configured master/state precision or CPU offload."""

    supports_main_grad = True

    def __init__(
        self,
        optimizer: Optimizer,
        cpu_offload: bool = False,
        master_dtype: torch.dtype = torch.float32,
        state_dtype: torch.dtype = torch.float32,
        bucket_cap_mb: float = DEFAULT_BUCKET_CAP_MB,
    ):
        if master_dtype not in (torch.float32, torch.bfloat16) or state_dtype not in (
            torch.float32,
            torch.bfloat16,
        ):
            raise ValueError("Master/state storage supports float32 and bfloat16")

        self.master_dtype = master_dtype
        self.state_dtype = state_dtype
        self.cpu_offload = bool(cpu_offload)

        groups = optimizer.param_groups
        parameters = [p for group in groups for p in group["params"]]
        if any(p.dtype not in (torch.float32, torch.bfloat16) for p in parameters):
            raise ValueError(
                "PrecisionOptimizer supports FP32 and BF16 compute parameters"
            )

        self._optimizers = (
            optimizer.sub_optimizers
            if isinstance(optimizer, CompositeOptimizer)
            else (optimizer,)
        )
        if any(child.state for child in self._optimizers):
            raise ValueError("Wrap the optimizer before its first update")

        self._model_params = list(parameters)
        self._has_sharded = any(local_view(p) is not p for p in self._model_params)
        self._checkpoint_state: Optional[Dict[str, Any]] = None

        cuda_offload = self.cpu_offload and any(
            local_view(p).is_cuda for p in parameters
        )
        if cuda_offload and len({local_view(p).device for p in parameters}) != 1:
            raise ValueError("CPU state offload requires one CUDA model device")

        self._master_params: List[nn.Parameter] = []
        for model in self._model_params:
            if not self.cpu_offload and model.dtype == master_dtype:
                self._master_params.append(model)
                continue
            local = (
                local_view(model)
                .detach()
                .to(
                    device="cpu" if self.cpu_offload else local_view(model).device,
                    dtype=master_dtype,
                    copy=True,
                )
            )
            if cuda_offload:
                local = local.pin_memory()
            if master_dtype == torch.bfloat16 and model.dtype == torch.float32:
                with torch.no_grad():
                    local_view(model).copy_(local)
            if not self.cpu_offload:
                local = wrap_like(local, model)
            self._master_params.append(
                nn.Parameter(local, requires_grad=model.requires_grad)
            )

        masters = dict(zip(self._model_params, self._master_params))
        for group in groups:
            group["params"] = [masters.get(p, p) for p in group["params"]]

        super().__init__(groups, optimizer.defaults)
        self.optimizer = optimizer
        self.param_groups = optimizer.param_groups
        self.state = optimizer.state

        self._templates: Dict[nn.Parameter, nn.Parameter] = dict(
            zip(self._master_params, self._model_params)
        )
        needs_staging = (
            self.cpu_offload
            or self.master_dtype != torch.float32
            or self.state_dtype != torch.float32
        )
        self._staging: Optional[BucketedStaging] = (
            BucketedStaging(
                self._model_params,
                self._master_params,
                self._optimizers,
                state_dtype=self.state_dtype,
                cpu_offload=self.cpu_offload,
                bucket_cap_mb=bucket_cap_mb,
            )
            if needs_staging
            else None
        )

    def master_state_dict(
        self, named_parameters: Iterable[Tuple[str, nn.Parameter]]
    ) -> Dict[str, torch.Tensor]:
        if self._has_sharded:
            if self._checkpoint_state is not None:
                masters = dict(
                    zip(self._model_params, self._checkpoint_state["master_params"])
                )
                return {
                    name: masters[p].detach()
                    for name, p in named_parameters
                    if p in masters
                }
            masters = dict(zip(self._model_params, self._master_params))
            return {
                name: full_tensor(masters[p], device="cpu", copy=True, template=p)
                for name, p in named_parameters
                if p in masters
            }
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
        self._checkpoint_state = None
        if self._staging is not None:
            self._staging.step()
            return loss
        for model, master in zip(self._model_params, self._master_params):
            grad = parameter_gradient(model)
            if grad is None:
                master.grad = None
            elif grad.dtype == torch.float32:
                master.grad = grad.detach()
            else:
                master.grad = wrap_like(local_view(grad).detach().float(), model)
        result = self.optimizer.step()
        for model, master in zip(self._model_params, self._master_params):
            if model is not master:
                local_view(model.data).copy_(local_view(master.data))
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

    @contextmanager
    def checkpoint_context(self):
        if not self._has_sharded:
            yield
            return
        self._checkpoint_state = {
            "optimizer": gather_optimizer_state_dict(
                self.optimizer, templates=self._templates
            ),
            "master_params": [
                full_tensor(m, device="cpu", copy=True, template=self._templates[m])
                for m in self._master_params
            ],
            "precision": {
                "master_dtype": str(self.master_dtype).removeprefix("torch."),
                "optimizer_state_dtype": str(self.state_dtype).removeprefix("torch."),
            },
        }
        try:
            yield
        finally:
            self._checkpoint_state = None

    def state_dict(self) -> Dict[str, Any]:
        if self._has_sharded:
            if self._checkpoint_state is not None:
                return self._checkpoint_state
            with self.checkpoint_context():
                return self._checkpoint_state
        return {
            "optimizer": self.optimizer.state_dict(),
            "master_params": [p.detach() for p in self._master_params],
            "precision": {
                "master_dtype": str(self.master_dtype).removeprefix("torch."),
                "optimizer_state_dtype": str(self.state_dtype).removeprefix("torch."),
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: Dict[str, Any]):
        if "master_params" not in state_dict or "optimizer" not in state_dict:
            raise ValueError(
                "Checkpoint has no master weights. Start a new run from "
                "its model weights with load_state_dict.optimizer=False; "
                "previously rounded updates cannot be recovered."
            )
        if (
            "precision" not in state_dict
            or "master_dtype" not in state_dict["precision"]
        ):
            raise ValueError("Checkpoint is missing explicit optimizer precision")
        saved_dtype = state_dict["precision"]["master_dtype"]
        if saved_dtype not in ("float32", "bfloat16"):
            raise ValueError("Checkpoint master precision is unsupported")
        saved_masters = state_dict["master_params"]
        if len(saved_masters) != len(self._model_params) or any(
            v.dtype != resolve_dtype(saved_dtype) or v.shape != m.shape
            for v, m in zip(saved_masters, self._model_params)
        ):
            raise ValueError("Checkpoint master weights do not match the model")

        opt_state = state_dict["optimizer"]
        if self._has_sharded:
            opt_state = slice_optimizer_state_dict(
                self.optimizer,
                opt_state,
                templates=self._templates,
                target_device=torch.device("cpu") if self.cpu_offload else None,
                pin_memory=self.cpu_offload
                and any(local_view(p).is_cuda for p in self._model_params),
                wrap_dtensor=not self.cpu_offload,
            )

        self._checkpoint_state = None
        # Stage fresh FP32 work parameters so native loaders preserve FP32
        # moments without mutating BF16 or DTensor master.data in place.
        m2w: Dict[nn.Parameter, nn.Parameter] = {}
        w2m: Dict[nn.Parameter, nn.Parameter] = {}
        for master in self._master_params:
            local_fp32 = local_view(master.data).float()
            val = (
                local_fp32
                if self.cpu_offload
                else wrap_like(local_fp32, self._templates[master])
            )
            work = nn.Parameter(val, requires_grad=False)
            m2w[master] = work
            w2m[work] = master

        for child in self._optimizers:
            for group in child.param_groups:
                group["params"] = [m2w.get(p, p) for p in group["params"]]
        try:
            self.optimizer.load_state_dict(opt_state)
        finally:
            for child in self._optimizers:
                for group in child.param_groups:
                    group["params"] = [w2m.get(p, p) for p in group["params"]]
                for work, master in w2m.items():
                    if work in child.state:
                        child.state[master] = child.state.pop(work)
            if isinstance(self.optimizer, CompositeOptimizer):
                self.optimizer._refresh_param_groups()

        for child in self._optimizers:
            for master, state in child.state.items():
                tmpl = None if self.cpu_offload else self._templates.get(master)
                child.state[master] = {
                    name: (
                        wrap_like(
                            local_view(v).to(
                                dtype=state_dtype(name, v, self.state_dtype)
                            ),
                            None if (v.ndim == 0 or name == "step") else tmpl,
                        )
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for name, v in state.items()
                }
        if self._staging is not None:
            self._staging.pin_state()
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state

        for model, master, value in zip(
            self._model_params, self._master_params, saved_masters
        ):
            dst = local_view(master.data)
            dst.copy_(
                slice_into_local(value, model, device=dst.device, dtype=dst.dtype)
            )
            if model is not master:
                local_view(model.data).copy_(dst)
