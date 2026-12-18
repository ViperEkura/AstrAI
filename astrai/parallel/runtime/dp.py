"""Data-parallel executors: DDP and FSDP2 (``fully_shard``)."""

import contextlib
import logging
import os
from contextlib import contextmanager
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel as DDP

from astrai.parallel.comm.dist import get_rank, get_world_size
from astrai.parallel.runtime.engine import (
    _COMPILE_PREFIX,
    BaseExecutor,
    ExecutorFactory,
    RolloutCapabilities,
    strip_compile_prefix,
)
from astrai.parallel.runtime.gradients import GradientDataParallel

logger = logging.getLogger(__name__)


@ExecutorFactory.register("ddp")
class DDPExecutor(BaseExecutor):
    """Sync initial state, with separate control of runtime buffer sync."""

    def __init__(
        self,
        grad_accum_steps: int = 1,
        dim: int = 0,
        init_sync: bool = True,
        process_group=None,
        bucket_cap_mb: int = 25,
        find_unused_parameters: bool = False,
        check_reduction: bool = False,
        gradient_as_bucket_view: bool = False,
        static_graph: bool = False,
        delay_all_reduce_named_params=None,
        param_to_hook_all_reduce=None,
        mixed_precision=None,
        device_mesh=None,
        forward_sync_buffers: bool = True,
        grad_accum_dtype: str = "float32",
    ):
        super().__init__(
            grad_accum_steps=grad_accum_steps, grad_accum_dtype=grad_accum_dtype
        )
        self._ddp_kwargs = dict(
            dim=dim,
            init_sync=init_sync,
            process_group=process_group,
            bucket_cap_mb=bucket_cap_mb,
            find_unused_parameters=find_unused_parameters,
            check_reduction=check_reduction,
            gradient_as_bucket_view=gradient_as_bucket_view,
            static_graph=static_graph,
            delay_all_reduce_named_params=delay_all_reduce_named_params,
            param_to_hook_all_reduce=param_to_hook_all_reduce,
            mixed_precision=mixed_precision,
            device_mesh=device_mesh,
            forward_sync_buffers=forward_sync_buffers,
        )

    @property
    def checkpoint_group(self):
        return self._ddp_kwargs["process_group"]

    def _prepare_model(self, model: nn.Module) -> nn.Module:
        uses_main_gradients = self._uses_main_gradients(model)
        if uses_main_gradients and (
            self._ddp_kwargs["mixed_precision"] is not None
            or self._ddp_kwargs["delay_all_reduce_named_params"] is not None
            or self._ddp_kwargs["param_to_hook_all_reduce"] is not None
            or self._ddp_kwargs["device_mesh"] is not None
            or getattr(model, "_ddp_params_and_buffers_to_ignore", None)
        ):
            raise NotImplementedError(
                "FP32 main gradients cannot combine with DDP mixed_precision, "
                "delayed/ignored parameters or device_mesh"
            )
        self._prepare_gradients(model, self._ddp_kwargs["bucket_cap_mb"])
        if not self.use_distributed:
            logger.warning("DDP backend selected but world_size=1, model not wrapped")
            return model
        if self._grad_accumulator is not None:
            model = GradientDataParallel(
                model,
                self._grad_accumulator,
                **{
                    name: self._ddp_kwargs[name]
                    for name in (
                        "process_group",
                        "forward_sync_buffers",
                        "init_sync",
                        "find_unused_parameters",
                    )
                },
            )
        else:
            local_rank = int(os.environ.get("LOCAL_RANK", get_rank()))
            cpu_model = next(model.parameters()).device.type == "cpu"
            model = DDP(
                model,
                device_ids=None if cpu_model else [local_rank],
                output_device=None if cpu_model else local_rank,
                **self._ddp_kwargs,
            )
        logger.info(
            "Model wrapped with %s (world_size=%d)",
            type(model).__name__,
            get_world_size(),
        )
        return model

    def _no_sync(self, model: nn.Module):
        if isinstance(model, (DDP, GradientDataParallel)):
            return model.no_sync()
        return contextlib.nullcontext()

    def model_for_inference(self, model: nn.Module) -> nn.Module:
        model = super().model_for_inference(model)
        if isinstance(model, (DDP, GradientDataParallel)):
            return model.module
        return model

    def model_state_dict(self, model: nn.Module):
        if isinstance(model, (DDP, GradientDataParallel)):
            return strip_compile_prefix(model.module.state_dict())
        return strip_compile_prefix(model.state_dict())


@ExecutorFactory.register("fsdp")
class FSDPExecutor(BaseExecutor):
    """FSDP executor using `torch.distributed.fsdp.fully_shard` (per-module API).

    Wraps decoder layers before their parent to overlap parameter gathers
    with compute. Set ``layerwise=False`` to retain coarse child wrapping
    when minimizing FSDP overhead matters more (for example, short sequences).
    Accumulation keeps full parameters between microbatches to avoid
    repeated all-gathers; disable this if memory is constrained.
    Wraps decoder layers and direct children before the root model so FSDP2
    overlaps parameter gathers and manages top-level prefetching uniformly.
    Original ``Parameter`` objects are preserved (as DTensors) — no
    ``FlatParameter``, no ``use_orig_params=True`` hack.
    """

    def __init__(
        self,
        grad_accum_steps: int = 1,
        mesh: Optional[Any] = None,
        mp_policy: Optional[Any] = None,
        reshard_after_forward: bool = False,
        layerwise: bool = True,
        keep_unsharded_during_accumulation: bool = True,
    ):
        super().__init__(grad_accum_steps=grad_accum_steps)
        if not isinstance(layerwise, bool):
            raise ValueError("layerwise must be a boolean")
        if not isinstance(keep_unsharded_during_accumulation, bool):
            raise ValueError("keep_unsharded_during_accumulation must be a boolean")
        self._mesh = mesh
        self._mp_policy = mp_policy
        self._reshard_after_forward = reshard_after_forward
        self._layerwise = layerwise
        self._keep_unsharded_during_accumulation = keep_unsharded_during_accumulation

    def _prepare_model(self, model: nn.Module) -> nn.Module:
        if not self.use_distributed:
            logger.warning("FSDP backend selected but world_size=1, model not wrapped")
            return model

        kwargs = dict(
            mesh=self._mesh,
            mp_policy=self._mp_policy,
            reshard_after_forward=self._reshard_after_forward,
        )
        kwargs = {k: v for k, v in kwargs.items() if v is not None}

        layer_count = 0
        for child in model.children():
            if self._layerwise:
                layers = getattr(child, "layers", None)
                if isinstance(layers, nn.ModuleList):
                    for layer in layers:
                        fully_shard(layer, **kwargs)
                        layer_count += 1
            if isinstance(child, nn.ModuleList):
                for sub in child:
                    fully_shard(sub, **kwargs)
            else:
                fully_shard(child, **kwargs)
        fully_shard(model, **kwargs)

        logger.info(
            "FSDP wrapping applied to %d layers and %d direct children",
            layer_count,
            len(list(model.children())),
        )
        return model

    @property
    def checkpoint_group(self):
        if self._mesh is None:
            return None
        return self._mesh.get_group()

    def sync_gradients_now(self, model: nn.Module, dp_group=None) -> float:
        # FSDP2 already reduced and averaged gradients by 1 / dp_size on the
        # final backward op when requires_gradient_sync is re-enabled.
        if self._mesh is not None:
            return float(self._mesh.size())
        if dp_group is not None and dist.is_initialized():
            return float(dist.get_world_size(dp_group))
        return 1.0

    def rollout_capabilities(self):
        if self.use_distributed:
            return RolloutCapabilities(
                supports_in_process=False,
                reason=(
                    "Distributed FSDP online rollout is not supported: inference "
                    "requires a replicated model view, but parameters are sharded"
                ),
            )
        return super().rollout_capabilities()

    @contextmanager
    def _no_sync(self, model: nn.Module):
        fsdp_modules = [m for m in model.modules() if isinstance(m, FSDPModule)]
        if not fsdp_modules:
            yield
            return
        for module in fsdp_modules:
            if self._keep_unsharded_during_accumulation:
                module.set_reshard_after_backward(False, recurse=False)
            module.set_requires_gradient_sync(False, recurse=False)
        try:
            yield
        finally:
            for module in fsdp_modules:
                module.set_requires_gradient_sync(True, recurse=False)
                if self._keep_unsharded_during_accumulation:
                    module.set_reshard_after_backward(True, recurse=False)

    def clip_local_grad_norm(self, model: nn.Module, max_norm: float) -> float:
        if not self.use_distributed:
            return super().clip_grad_norm(model, max_norm)

        # FSDP params are DTensors (sharded across ranks), and
        # get_total_norm reduces them to a globally-reduced replicated
        # DTensor — no extra all-reduce is needed. Manually summing the
        # local slice again would inflate the norm by sqrt(world_size)
        # and over-clip every step.
        total_norm = torch.nn.utils.get_total_norm(
            [p.grad for p in model.parameters() if p.grad is not None],
        )
        if isinstance(total_norm, DTensor):
            total_norm = total_norm.full_tensor()

        clip_coef = max_norm / (total_norm + 1e-6)
        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(clip_coef_clamped)

        return total_norm.item()

    def model_state_dict(self, model: nn.Module):
        if not self.use_distributed:
            return model.state_dict()

        # unshard() and full_tensor() are collective ops — all ranks must
        # participate. Non-rank-0 ranks still call them but discard results.
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.unshard()

        state_dict = model.state_dict()
        result = {}
        for k, v in state_dict.items():
            k = k.removeprefix(_COMPILE_PREFIX)
            if isinstance(v, DTensor):
                full = v.full_tensor()
                if self.writes_checkpoints:
                    result[k] = full
            elif self.writes_checkpoints:
                result[k] = v

        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

        if not self.writes_checkpoints:
            return None

        return result
