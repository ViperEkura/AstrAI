"""Data-parallel executors backed by PyTorch FSDP2 (``replicate`` and ``fully_shard``)."""

import logging
from contextlib import contextmanager
from typing import Any, Callable, Optional

import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    fully_shard,
)

try:
    from torch.distributed.fsdp import replicate as _fsdp_replicate
except ImportError:  # pragma: no cover - PyTorch 2.13 exposes FSDP2 replicate here
    from torch.distributed._composable.replicate_with_fsdp import (
        replicate as _fsdp_replicate,
    )

from astrai.parallel.comm.dist import get_world_size
from astrai.parallel.runtime.engine import (
    _COMPILE_PREFIX,
    BaseExecutor,
    ExecutorFactory,
    RolloutCapabilities,
    strip_compile_prefix,
)
from astrai.parallel.sharding import full_tensor
from astrai.torch_utils import resolve_dtype

logger = logging.getLogger(__name__)


def build_fsdp_mp_policy(
    compute_dtype: Optional[str],
    master_dtype: str = "float32",
    reduce_dtype: Optional[str] = None,
) -> Optional[MixedPrecisionPolicy]:
    """Map ``(compute_dtype, master_dtype, reduce_dtype)`` to ``MixedPrecisionPolicy``."""
    param_dt = resolve_dtype(compute_dtype) if compute_dtype is not None else None
    master_dt = resolve_dtype(master_dtype)
    reduce_dt = resolve_dtype(reduce_dtype) if reduce_dtype is not None else master_dt
    if param_dt is None or (param_dt == master_dt and reduce_dt == master_dt):
        return None
    return MixedPrecisionPolicy(
        param_dtype=param_dt,
        reduce_dtype=reduce_dt,
        cast_forward_inputs=False,
    )


def _apply_fsdp2_wrapping(
    model: nn.Module,
    wrap_fn: Callable[..., Any],
    *,
    layerwise: bool,
    kwargs: dict[str, Any],
    configure_prefetch: bool = False,
) -> tuple[nn.Module, int]:
    """Apply ``fully_shard`` or ``replicate`` bottom-up across blocks and children."""
    wrapped_layers: list[nn.Module] = []
    containers = (nn.ModuleList, nn.Sequential)
    for child in model.children():
        if layerwise:
            layers = getattr(child, "layers", None)
            if isinstance(layers, containers):
                for layer in layers:
                    wrap_fn(layer, **kwargs)
                    wrapped_layers.append(layer)
        if isinstance(child, containers):
            for sub in child:
                wrap_fn(sub, **kwargs)
        else:
            wrap_fn(child, **kwargs)
    wrap_fn(model, **kwargs)
    if configure_prefetch and len(wrapped_layers) > 1:
        num_prefetch = 2
        for idx, layer in enumerate(wrapped_layers):
            nxt = wrapped_layers[idx + 1 : idx + 1 + num_prefetch]
            if nxt and hasattr(layer, "set_modules_to_forward_prefetch"):
                layer.set_modules_to_forward_prefetch(nxt)
        for idx in range(len(wrapped_layers) - 1, -1, -1):
            prv = wrapped_layers[max(0, idx - num_prefetch) : idx][::-1]
            if prv and hasattr(wrapped_layers[idx], "set_modules_to_backward_prefetch"):
                wrapped_layers[idx].set_modules_to_backward_prefetch(prv)
    return model, len(wrapped_layers)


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
def _fsdp_no_sync(
    model: nn.Module,
    *,
    keep_unsharded: bool = False,
    restore_reshard_after_forward: bool = False,
):
    modules = [m for m in model.modules() if isinstance(m, FSDPModule)]
    if not modules:
        yield
        return
    for module in modules:
        if keep_unsharded:
            module.set_reshard_after_forward(False, recurse=False)
            module.set_reshard_after_backward(False, recurse=False)
        module.set_requires_gradient_sync(False, recurse=False)
    try:
        yield
    finally:
        for module in modules:
            module.set_requires_gradient_sync(True, recurse=False)
            if keep_unsharded:
                module.set_reshard_after_forward(
                    restore_reshard_after_forward, recurse=False
                )
                module.set_reshard_after_backward(True, recurse=False)


class _FSDP2Executor(BaseExecutor):
    """Shared FSDP2 runtime base for replicated (DDP) and sharded (FSDP) execution."""

    _wrap_fn: Callable[..., Any]
    _backend_name: str
    _configure_prefetch: bool = False

    def __init__(
        self,
        grad_accum_steps: int = 1,
        mesh: Optional[Any] = None,
        mp_policy: Optional[Any] = None,
        cpu_offload: bool = False,
        layerwise: bool = True,
    ):
        super().__init__(grad_accum_steps=grad_accum_steps, grad_accum_dtype="model")
        if not isinstance(layerwise, bool):
            raise ValueError("layerwise must be a boolean")
        if not isinstance(cpu_offload, bool):
            raise ValueError("cpu_offload must be a boolean")
        self._mesh = mesh
        self._mp_policy = mp_policy
        self._cpu_offload = cpu_offload
        self._layerwise = layerwise
        if (
            mp_policy is not None
            and getattr(mp_policy, "param_dtype", None) is not None
        ):
            self.compute_dtype = mp_policy.param_dtype

    def _extra_wrap_kwargs(self) -> dict[str, Any]:
        return {}

    def _prepare_model(self, model: nn.Module) -> nn.Module:
        if not self.use_distributed:
            logger.warning(
                "%s backend selected but world_size=1, model not wrapped",
                self._backend_name,
            )
            return model

        mesh = self._mesh
        if mesh is None and dist.is_initialized() and dist.get_backend() == "gloo":
            mesh = DeviceMesh("cpu", list(range(get_world_size())))
        offload_policy = (
            CPUOffloadPolicy(pin_memory=True) if self._cpu_offload else None
        )
        raw = dict(
            mesh=mesh,
            mp_policy=self._mp_policy,
            offload_policy=offload_policy,
            **self._extra_wrap_kwargs(),
        )
        kwargs = {k: v for k, v in raw.items() if v is not None}
        model, layer_count = _apply_fsdp2_wrapping(
            model,
            self._wrap_fn,
            layerwise=self._layerwise,
            kwargs=kwargs,
            configure_prefetch=self._configure_prefetch,
        )
        logger.info(
            "%s wrapping applied to %d layers and %d direct children (world_size=%d, cpu_offload=%s)",
            self._backend_name,
            layer_count,
            len(list(model.children())),
            get_world_size(),
            self._cpu_offload,
        )
        return model

    @property
    def checkpoint_group(self):
        return self._mesh.get_group() if self._mesh is not None else None

    def sync_gradients_now(self, model: nn.Module, dp_group=None) -> float:
        if not self.use_distributed:
            return 1.0
        if self._mesh is not None:
            return float(self._mesh.size())
        if dp_group is not None and dist.is_initialized():
            return float(dist.get_world_size(dp_group))
        return float(get_world_size())

    def model_state_dict(self, model: nn.Module):
        if not self.use_distributed:
            return strip_compile_prefix(model.state_dict())
        return _stream_state_dict(model, self.writes_checkpoints)


@ExecutorFactory.register("ddp")
class DDPExecutor(_FSDP2Executor):
    """Data-parallel replication via PyTorch FSDP2 ``replicate``."""

    _wrap_fn = staticmethod(_fsdp_replicate)
    _backend_name = "DDP (replicate)"

    def rollout_capabilities(self):
        if self._cpu_offload:
            return RolloutCapabilities(
                supports_in_process=False,
                reason=(
                    "In-process rollout is unsupported with dp.cpu_offload=True: "
                    "parameters are offloaded to CPU"
                ),
            )
        return super().rollout_capabilities()

    @contextmanager
    def _no_sync(self, model: nn.Module):
        with _fsdp_no_sync(model):
            yield


@ExecutorFactory.register("fsdp")
class FSDPExecutor(_FSDP2Executor):
    """FSDP executor using ``torch.distributed.fsdp.fully_shard`` (per-module API)."""

    _wrap_fn = staticmethod(fully_shard)
    _backend_name = "FSDP"
    _configure_prefetch = True

    def __init__(
        self,
        grad_accum_steps: int = 1,
        mesh: Optional[Any] = None,
        mp_policy: Optional[Any] = None,
        cpu_offload: bool = False,
        reshard_after_forward: bool = False,
        layerwise: bool = True,
        keep_unsharded_during_accumulation: bool = True,
    ):
        super().__init__(
            grad_accum_steps=grad_accum_steps,
            mesh=mesh,
            mp_policy=mp_policy,
            cpu_offload=cpu_offload,
            layerwise=layerwise,
        )
        if not isinstance(keep_unsharded_during_accumulation, bool):
            raise ValueError("keep_unsharded_during_accumulation must be a boolean")
        self._reshard_after_forward = reshard_after_forward
        self._keep_unsharded_during_accumulation = keep_unsharded_during_accumulation

    def _extra_wrap_kwargs(self) -> dict[str, Any]:
        return {"reshard_after_forward": self._reshard_after_forward}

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
            model,
            keep_unsharded=self._keep_unsharded_during_accumulation,
            restore_reshard_after_forward=self._reshard_after_forward,
        ):
            yield
