"""Composable FP32 update precision with unified DTensor and bucketed staging support."""

from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.optim import Optimizer

from astrai.optimization.optimizer.composite import CompositeOptimizer
from astrai.optimization.optimizer.offload import (
    DEFAULT_BUCKET_CAP_MB,
    BucketedStagingEngine,
    restore_state_precision,
    to_local_view,
    wrap_like_dtensor,
)
from astrai.parallel.runtime.gradients import parameter_gradient
from astrai.torch_utils import resolve_dtype


def _gather_tensor_to_cpu(
    tensor: torch.Tensor,
    template: Optional[DTensor] = None,
) -> torch.Tensor:
    """Collectively gather a DTensor (or its offloaded local shard) onto CPU."""
    if isinstance(tensor, DTensor):
        full = tensor.full_tensor()
        cpu = full.detach().to(device="cpu", copy=True)
        del full
        return cpu
    if template is not None and tensor.ndim > 0:
        dev = to_local_view(template).device
        local_on_dev = tensor.detach().to(device=dev, copy=False)
        dt = wrap_like_dtensor(local_on_dev, template)
        full = dt.full_tensor()
        cpu = full.detach().to(device="cpu", copy=True)
        del full, dt, local_on_dev
        return cpu
    return tensor.detach().to(device="cpu", copy=True)


def _slice_full_tensor_for_dtensor(
    full_tensor: torch.Tensor,
    template: DTensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    pin_memory: bool = False,
) -> torch.Tensor:
    """Slice a logical full CPU tensor to match *template*'s local shard."""
    local_shape, global_offset = compute_local_shape_and_global_offset(
        template.shape, template.device_mesh, template.placements
    )
    slices = tuple(
        slice(offset, offset + length)
        for offset, length in zip(global_offset, local_shape)
    )
    sliced = full_tensor[slices].to(device=device, dtype=dtype, copy=True)
    if pin_memory and device.type == "cpu" and not sliced.is_pinned():
        sliced = sliced.pin_memory()
    return sliced


def gather_dtensor_optimizer_state_dict(
    optimizer: Optimizer,
    *,
    templates: Optional[Dict[nn.Parameter, Optional[DTensor]]] = None,
) -> Dict[str, Any]:
    """Stream-gather an optimizer's state_dict to logical full CPU tensors.

    Works for both plain and ``CompositeOptimizer`` instances, as well as
    offloaded local shards when *templates* maps each optimizer param to its
    corresponding model ``DTensor``.
    """
    if isinstance(optimizer, CompositeOptimizer):
        return {
            name: (
                gather_dtensor_optimizer_state_dict(sub, templates=templates)
                if sub is not None
                else None
            )
            for name, sub in optimizer._sub_optimizers.items()
        }

    saved = optimizer.state_dict()
    params_by_index: Dict[int, nn.Parameter] = {}
    for saved_group, live_group in zip(saved["param_groups"], optimizer.param_groups):
        for idx, param in zip(saved_group["params"], live_group["params"]):
            params_by_index[idx] = param

    gathered_state: Dict[int, Dict[str, Any]] = {}
    for idx, state in saved["state"].items():
        param = params_by_index.get(idx)
        template = (
            templates.get(param)
            if templates is not None and param is not None
            else (param if isinstance(param, DTensor) else None)
        )
        entry: Dict[str, Any] = {}
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                if value.ndim > 0 and name != "step":
                    entry[name] = _gather_tensor_to_cpu(value, template)
                else:
                    entry[name] = value.detach().to(device="cpu", copy=True)
            else:
                entry[name] = value
        gathered_state[idx] = entry
    return {**saved, "state": gathered_state}


def slice_dtensor_optimizer_state_dict(
    optimizer: Optimizer,
    saved: Dict[str, Any],
    *,
    templates: Optional[Dict[nn.Parameter, Optional[DTensor]]] = None,
    target_device: Optional[torch.device] = None,
    pin_memory: bool = False,
    wrap_dtensor: bool = True,
) -> Dict[str, Any]:
    """Slice logical full CPU tensors in *saved* into local shards matching *optimizer*."""
    if isinstance(optimizer, CompositeOptimizer):
        return {
            name: (
                slice_dtensor_optimizer_state_dict(
                    sub,
                    saved[name],
                    templates=templates,
                    target_device=target_device,
                    pin_memory=pin_memory,
                    wrap_dtensor=wrap_dtensor,
                )
                if sub is not None and saved.get(name) is not None
                else saved.get(name)
            )
            for name, sub in optimizer._sub_optimizers.items()
        }

    params_by_index: Dict[int, nn.Parameter] = {}
    for saved_group, live_group in zip(saved["param_groups"], optimizer.param_groups):
        for idx, param in zip(saved_group["params"], live_group["params"]):
            params_by_index[idx] = param

    sliced_state: Dict[int, Dict[str, Any]] = {}
    for idx, state in saved["state"].items():
        param = params_by_index.get(idx)
        template = (
            templates.get(param)
            if templates is not None and param is not None
            else (param if isinstance(param, DTensor) else None)
        )
        entry: Dict[str, Any] = {}
        for name, value in state.items():
            if isinstance(value, torch.Tensor) and value.ndim > 0 and name != "step":
                if template is not None:
                    dev = (
                        target_device
                        if target_device is not None
                        else to_local_view(param).device
                    )
                    local_slice = _slice_full_tensor_for_dtensor(
                        value,
                        template,
                        device=dev,
                        dtype=value.dtype,
                        pin_memory=pin_memory,
                    )
                    entry[name] = (
                        wrap_like_dtensor(local_slice, template)
                        if wrap_dtensor
                        else local_slice
                    )
                else:
                    entry[name] = value
            else:
                entry[name] = value
        sliced_state[idx] = entry
    return {**saved, "state": sliced_state}


class PrecisionOptimizer(Optimizer):
    """Compute updates in FP32 and persist configured master/state formats.

    Unifies plain (replicated none/DDP) and ``DTensor`` (FSDP2 / ``replicate`` /
    TP / 4D) parameters under one bounded-memory bucketed staging engine:

    - **Fast resident FP32 path**: when ``cpu_offload=False`` and
      ``master_dtype == state_dtype == float32`` with FP32 model parameters,
      masters alias the model parameters directly with zero staging copies.
    - **Bucketed low-precision / CPU offload path**: when persistent masters or
      moments use BF16, or ``cpu_offload=True``, updates execute in deterministic
      byte-bounded GPU FP32 buckets, eliminating full-model FP32 memory spikes
      while preserving ``fused=True`` and batched matrix-optimizer kernels across
      all built-in optimizers (AdamW, NAdamW, SGD, Muon, Mano, Nora).
    """

    supports_main_grad = True

    def __init__(
        self,
        optimizer: Optimizer,
        cpu_offload: bool = False,
        master_dtype: torch.dtype = torch.float32,
        state_dtype: torch.dtype = torch.float32,
        shard_state: bool = False,
        process_group=None,
        bucket_cap_mb: float = DEFAULT_BUCKET_CAP_MB,
    ):
        if shard_state:
            raise ValueError(
                "PrecisionOptimizer(shard_state=True) has been removed; use "
                "parallel.dp.mode='fsdp' for sharded parameters, gradients, and states"
            )
        if master_dtype not in (torch.float32, torch.bfloat16) or state_dtype not in (
            torch.float32,
            torch.bfloat16,
        ):
            raise ValueError("Master/state storage supports float32 and bfloat16")

        self.master_dtype = master_dtype
        self.state_dtype = state_dtype
        self.cpu_offload = bool(cpu_offload)
        self.process_group = process_group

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

        self._has_dtensor = any(isinstance(p, DTensor) for p in parameters)
        self._model_params = list(parameters)
        self._all_model_params = self._model_params
        self._checkpoint_state: Optional[Dict[str, Any]] = None

        stage_on_gpu = self.cpu_offload and any(
            to_local_view(p).is_cuda for p in parameters
        )
        if stage_on_gpu and len({to_local_view(p).device for p in parameters}) != 1:
            raise ValueError("CPU state offload requires one CUDA model device")

        self._master_params: List[nn.Parameter] = []
        for model in self._model_params:
            local_model = to_local_view(model)
            if not self.cpu_offload and model.dtype == master_dtype:
                # Reuse the parameter directly as persistent master (works for
                # both FP32 resident and FSDP2 BF16-master parameters with zero
                # extra weight copy).
                self._master_params.append(model)
                continue

            value = local_model.detach().to(
                device="cpu" if self.cpu_offload else local_model.device,
                dtype=master_dtype,
                copy=True,
            )
            if stage_on_gpu:
                value = value.pin_memory()
            if master_dtype == torch.bfloat16 and model.dtype == torch.float32:
                with torch.no_grad():
                    local_model.copy_(value)
            if not self.cpu_offload and isinstance(model, DTensor):
                value = wrap_like_dtensor(value, model)
            self._master_params.append(
                nn.Parameter(value, requires_grad=model.requires_grad)
            )

        masters = dict(zip(self._model_params, self._master_params))
        # Composite optimizers share these group objects with their children.
        for group in groups:
            group["params"] = [masters.get(p, p) for p in group["params"]]

        super().__init__(groups, optimizer.defaults)
        self.optimizer = optimizer
        self.param_groups = optimizer.param_groups
        self.state = optimizer.state

        self._master_templates: Dict[nn.Parameter, Optional[DTensor]] = {
            master: model if isinstance(model, DTensor) else None
            for model, master in zip(self._model_params, self._master_params)
        }
        self._needs_staging = (
            self.cpu_offload
            or self.master_dtype != torch.float32
            or self.state_dtype != torch.float32
        )
        self._staging: Optional[BucketedStagingEngine] = (
            BucketedStagingEngine(
                self._model_params,
                self._master_params,
                self._optimizers,
                master_dtype=self.master_dtype,
                state_dtype=self.state_dtype,
                cpu_offload=self.cpu_offload,
                bucket_cap_mb=bucket_cap_mb,
            )
            if self._needs_staging
            else None
        )

    def master_state_dict(
        self, named_parameters: Iterable[Tuple[str, nn.Parameter]]
    ) -> Dict[str, torch.Tensor]:
        """Expose managed master views under the caller's canonical parameter names."""
        if self._has_dtensor:
            if self._checkpoint_state is not None:
                masters = dict(
                    zip(self._model_params, self._checkpoint_state["master_params"])
                )
                return {
                    name: masters[parameter].detach()
                    for name, parameter in named_parameters
                    if parameter in masters
                }
            masters = dict(zip(self._model_params, self._master_params))
            return {
                name: _gather_tensor_to_cpu(
                    masters[parameter],
                    parameter if isinstance(parameter, DTensor) else None,
                )
                for name, parameter in named_parameters
                if parameter in masters
            }
        masters = dict(zip(self._model_params, self._master_params))
        return {
            name: masters[parameter].detach()
            for name, parameter in named_parameters
            if parameter in masters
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
        result = self._step_fast_fp32()
        return loss if closure is not None else result

    @torch.no_grad()
    def _step_fast_fp32(self):
        """Zero-overhead FP32 resident update when masters & states are already FP32."""
        for model, master in zip(self._model_params, self._master_params):
            gradient = parameter_gradient(model)
            if gradient is None:
                master.grad = None
            elif isinstance(gradient, DTensor):
                if gradient.dtype == torch.float32:
                    master.grad = gradient.detach()
                else:
                    master.grad = wrap_like_dtensor(
                        gradient.to_local().detach().float(), gradient
                    )
            else:
                master.grad = (
                    gradient.detach()
                    if gradient.dtype == torch.float32
                    else gradient.detach().float()
                )
        result = self.optimizer.step()
        for model, master in zip(self._model_params, self._master_params):
            if model is not master:
                to_local_view(model.data).copy_(to_local_view(master.data))
        return result

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for parameter in self._model_params:
            if getattr(parameter, "main_grad", None) is not None:
                if set_to_none:
                    parameter.main_grad = None
                else:
                    parameter.main_grad.zero_()
            if parameter.grad is not None:
                if set_to_none:
                    parameter.grad = None
                else:
                    if parameter.grad.grad_fn is not None:
                        parameter.grad.detach_()
                    else:
                        parameter.grad.requires_grad_(False)
                    parameter.grad.zero_()

    @contextmanager
    def checkpoint_context(self):
        """Collectively stream-gather DTensor masters & moments onto CPU."""
        if not self._has_dtensor:
            yield
            return
        full_masters = [
            _gather_tensor_to_cpu(master, self._master_templates[master])
            for master in self._master_params
        ]
        full_optimizer = gather_dtensor_optimizer_state_dict(
            self.optimizer, templates=self._master_templates
        )
        self._checkpoint_state = {
            "optimizer": full_optimizer,
            "master_params": full_masters,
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
        if self._has_dtensor:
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
        saved = state_dict["master_params"]
        if (
            "precision" not in state_dict
            or "master_dtype" not in state_dict["precision"]
        ):
            raise ValueError("Checkpoint is missing explicit optimizer precision")
        saved_dtype = state_dict["precision"]["master_dtype"]
        if saved_dtype not in ("float32", "bfloat16"):
            raise ValueError("Checkpoint master precision is unsupported")
        if len(saved) != len(self._model_params) or any(
            value.dtype != resolve_dtype(saved_dtype) or value.shape != model.shape
            for value, model in zip(saved, self._model_params)
        ):
            raise ValueError("Checkpoint master weights do not match the model")

        optimizer_state = state_dict["optimizer"]
        if self._has_dtensor:
            optimizer_state = slice_dtensor_optimizer_state_dict(
                self.optimizer,
                optimizer_state,
                templates=self._master_templates,
                target_device=torch.device("cpu") if self.cpu_offload else None,
                pin_memory=self.cpu_offload
                and any(to_local_view(p).is_cuda for p in self._model_params),
                wrap_dtensor=not self.cpu_offload,
            )

        self._checkpoint_state = None
        # Native loaders cast moments to parameter dtype. Present fresh FP32
        # parameters (preserving DTensor specs when resident) while loading so
        # BF16 masters never round FP32 moments and DTensor _spec stays valid.
        master_to_work: Dict[nn.Parameter, nn.Parameter] = {}
        work_to_master: Dict[nn.Parameter, nn.Parameter] = {}
        for master in self._master_params:
            template = self._master_templates[master]
            local_fp32 = to_local_view(master.data).float()
            fp32_val = (
                wrap_like_dtensor(local_fp32, template)
                if (not self.cpu_offload and template is not None)
                else local_fp32
            )
            work = nn.Parameter(fp32_val, requires_grad=False)
            master_to_work[master] = work
            work_to_master[work] = master

        for child in self._optimizers:
            for group in child.param_groups:
                group["params"] = [master_to_work.get(p, p) for p in group["params"]]
        try:
            self.optimizer.load_state_dict(optimizer_state)
        finally:
            for child in self._optimizers:
                for group in child.param_groups:
                    group["params"] = [
                        work_to_master.get(p, p) for p in group["params"]
                    ]
                for work, master in work_to_master.items():
                    if work in child.state:
                        child.state[master] = child.state.pop(work)
            if isinstance(self.optimizer, CompositeOptimizer):
                self.optimizer._refresh_param_groups()

        restore_state_precision(self._optimizers, self.state_dtype)
        if self._staging is not None:
            self._staging.pin_state()
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state

        for model, master, value in zip(self._model_params, self._master_params, saved):
            template = self._master_templates[master]
            master_local = to_local_view(master.data)
            if template is not None:
                local_val = _slice_full_tensor_for_dtensor(
                    value,
                    template,
                    device=master_local.device,
                    dtype=master_local.dtype,
                    pin_memory=False,
                )
                master_local.copy_(local_val)
            else:
                master_local.copy_(value)
            if model is not master:
                to_local_view(model.data).copy_(master_local)
