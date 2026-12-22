"""Data-parallel executors: DDP, DTensor ``replicate``, and FSDP2 (``fully_shard``)."""

import contextlib
import logging
import os
from contextlib import contextmanager
from typing import Any, Callable, Optional

import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    from torch.distributed.fsdp import replicate as _fsdp_replicate
except ImportError:  # pragma: no cover - PyTorch 2.13 exposes FSDP2 replicate here
    from torch.distributed._composable.replicate_with_fsdp import (
        replicate as _fsdp_replicate,
    )

from astrai.parallel.comm.dist import get_rank, get_world_size
from astrai.parallel.runtime.engine import (
    _COMPILE_PREFIX,
    BaseExecutor,
    ExecutorFactory,
    RolloutCapabilities,
    strip_compile_prefix,
)
from astrai.parallel.runtime.gradients import GradientDataParallel
from astrai.parallel.tensor_ops import full_tensor, local_view
from astrai.torch_utils import resolve_dtype

logger = logging.getLogger(__name__)


def build_fsdp_mp_policy(
    compute_dtype: Optional[str],
    gradient_dtype: str = "float32",
) -> Optional[MixedPrecisionPolicy]:
    """Map ``PrecisionConfig`` dtypes to PyTorch's ``MixedPrecisionPolicy``."""
    param_dtype = resolve_dtype(compute_dtype) if compute_dtype is not None else None
    reduce_dtype = (
        param_dtype if gradient_dtype == "model" else resolve_dtype(gradient_dtype)
    )
    if param_dtype is None and reduce_dtype is None:
        return None
    return MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )


def _apply_fsdp2_wrapping(
    model: nn.Module,
    wrap_fn: Callable[..., Any],
    *,
    layerwise: bool,
    kwargs: dict[str, Any],
) -> tuple[nn.Module, int]:
    """Apply ``fully_shard`` or ``replicate`` bottom-up across blocks and children."""
    layer_count = 0
    containers = (nn.ModuleList, nn.Sequential)
    for child in model.children():
        if layerwise:
            layers = getattr(child, "layers", None)
            if isinstance(layers, containers):
                for layer in layers:
                    wrap_fn(layer, **kwargs)
                    layer_count += 1
        if isinstance(child, containers):
            for sub in child:
                wrap_fn(sub, **kwargs)
        else:
            wrap_fn(child, **kwargs)
    wrap_fn(model, **kwargs)
    return model, layer_count


def _stream_state_dict(
    model: nn.Module, writes_checkpoints: bool
) -> Optional[dict[str, Any]]:
    """Stream-gather parameters one tensor at a time without GPU OOM."""
    result = {}
    for k, v in model.state_dict().items():
        if writes_checkpoints:
            result[k.removeprefix(_COMPILE_PREFIX)] = full_tensor(
                v, device="cpu", copy=True
            )
        else:
            gathered = full_tensor(v)
            del gathered
    return result if writes_checkpoints else None


@contextmanager
def _fsdp_no_sync(model: nn.Module, *, keep_unsharded: bool = False):
    modules = [m for m in model.modules() if isinstance(m, FSDPModule)]
    if not modules:
        yield
        return
    for module in modules:
        if keep_unsharded:
            module.set_reshard_after_backward(False, recurse=False)
        module.set_requires_gradient_sync(False, recurse=False)
    try:
        yield
    finally:
        for module in modules:
            module.set_requires_gradient_sync(True, recurse=False)
            if keep_unsharded:
                module.set_reshard_after_backward(True, recurse=False)


@ExecutorFactory.register("ddp")
class DDPExecutor(BaseExecutor):
    """Data-parallel replication via DDP (``tp=1``) or DTensor ``replicate`` (``tp>1``)."""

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
        mp_policy: Optional[Any] = None,
        layerwise: bool = True,
    ):
        super().__init__(
            grad_accum_steps=grad_accum_steps, grad_accum_dtype=grad_accum_dtype
        )
        self._mp_policy = mp_policy
        self._layerwise = layerwise
        self._uses_replicate = False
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
        mesh = self._ddp_kwargs["device_mesh"]
        if self._uses_replicate and mesh is not None:
            return mesh.get_group()
        return self._ddp_kwargs["process_group"]

    def _prepare_model(self, model: nn.Module) -> nn.Module:
        has_dtensor = any(local_view(p) is not p for p in model.parameters())
        if self.use_distributed and (has_dtensor or self._mp_policy is not None):
            kwargs = {
                k: v
                for k, v in dict(
                    mesh=self._ddp_kwargs["device_mesh"],
                    mp_policy=self._mp_policy,
                ).items()
                if v is not None
            }
            model, layer_count = _apply_fsdp2_wrapping(
                model, _fsdp_replicate, layerwise=self._layerwise, kwargs=kwargs
            )
            self._uses_replicate = True
            logger.info(
                "Model wrapped with replicate (layers=%d, world_size=%d)",
                layer_count,
                get_world_size(),
            )
            return model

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
        pg = self._ddp_kwargs["process_group"]
        dp_world = (
            dist.get_world_size(pg)
            if (pg is not None and dist.is_initialized())
            else get_world_size()
        )
        if dp_world <= 1:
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

    def sync_gradients_now(self, model: nn.Module, dp_group=None) -> float:
        if self._uses_replicate:
            mesh = self._ddp_kwargs["device_mesh"]
            if mesh is not None:
                return float(mesh.size())
            if dp_group is not None and dist.is_initialized():
                return float(dist.get_world_size(dp_group))
            return 1.0
        return super().sync_gradients_now(model, dp_group=dp_group)

    def _no_sync(self, model: nn.Module):
        if self._uses_replicate:
            return _fsdp_no_sync(model)
        if isinstance(model, (DDP, GradientDataParallel)):
            return model.no_sync()
        return contextlib.nullcontext()

    def model_for_inference(self, model: nn.Module) -> nn.Module:
        model = super().model_for_inference(model)
        if isinstance(model, (DDP, GradientDataParallel)):
            return model.module
        return model

    def model_state_dict(self, model: nn.Module):
        if self._uses_replicate and self.use_distributed:
            return _stream_state_dict(model, self.writes_checkpoints)
        if isinstance(model, (DDP, GradientDataParallel)):
            return strip_compile_prefix(model.module.state_dict())
        return strip_compile_prefix(model.state_dict())


@ExecutorFactory.register("fsdp")
class FSDPExecutor(BaseExecutor):
    """FSDP executor using ``torch.distributed.fsdp.fully_shard`` (per-module API)."""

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

        kwargs = {
            k: v
            for k, v in dict(
                mesh=self._mesh,
                mp_policy=self._mp_policy,
                reshard_after_forward=self._reshard_after_forward,
            ).items()
            if v is not None
        }
        model, layer_count = _apply_fsdp2_wrapping(
            model, fully_shard, layerwise=self._layerwise, kwargs=kwargs
        )
        logger.info(
            "FSDP wrapping applied to %d layers and %d direct children",
            layer_count,
            len(list(model.children())),
        )
        return model

    @property
    def checkpoint_group(self):
        return self._mesh.get_group() if self._mesh is not None else None

    def sync_gradients_now(self, model: nn.Module, dp_group=None) -> float:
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
        with _fsdp_no_sync(
            model, keep_unsharded=self._keep_unsharded_during_accumulation
        ):
            yield

    def model_state_dict(self, model: nn.Module):
        if not self.use_distributed:
            return strip_compile_prefix(model.state_dict())
        return _stream_state_dict(model, self.writes_checkpoints)
