"""Executor base: parallel-agnostic training surface and checkpoint ownership."""

import contextlib
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from astrai.factory import BaseFactory
from astrai.parallel.executor.gradients import (
    MainGradientAccumulator,
    clip_model_gradients,
    parameter_gradient,
)
from astrai.parallel.setup import get_world_size
from astrai.parallel.tp import gather_tp_state_dict, tp_process_group

logger = logging.getLogger(__name__)

_COMPILE_PREFIX = "_orig_mod."


def strip_compile_prefix(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Drop the ``_orig_mod.`` key prefix ``torch.compile`` adds.

    ``OptimizedModule.state_dict()`` prefixes every key, so checkpoints or
    reference-model copies taken from a compiled model fail to load into a
    plain module (strict) or silently load nothing (non-strict).  Stripping
    here, at the single source every consumer reads from, keeps saved keys
    canonical regardless of compile mode.
    """
    if any(key.startswith(_COMPILE_PREFIX) for key in state_dict):
        state_dict = {
            key.removeprefix(_COMPILE_PREFIX): value
            for key, value in state_dict.items()
        }
    return state_dict


@dataclass(frozen=True)
class RolloutCapabilities:
    """Executor support for sharing its training model with inference."""

    supports_in_process: bool
    reason: Optional[str] = None


def broadcast_state_dict(
    state_dict: Optional[Dict[str, torch.Tensor]],
    src: int = 0,
) -> Optional[Dict[str, torch.Tensor]]:
    """Broadcast a state_dict from *src* rank to all ranks.

    CPU tensors stay on CPU. Accelerator tensors are mapped to each rank's
    current local device before the broadcast, so rank-local model copies do
    not accidentally allocate on the source rank's GPU. All ranks must call
    this collectively.

    On non-distributed runs, returns *state_dict* unchanged.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return state_dict

    rank = dist.get_rank()

    # Broadcast metadata (keys, shapes, dtypes, device kind) so non-src
    # ranks can allocate matching empty tensors on their own device.
    if rank == src:
        metadata = [
            (k, tuple(v.shape), v.dtype, str(v.device)) for k, v in state_dict.items()
        ]
    else:
        metadata = None
    metadata_list = [metadata]
    dist.broadcast_object_list(metadata_list, src=src)
    metadata = metadata_list[0]

    # Non-src ranks reuse a compatible local state dict when one is available.
    # This is the common DDP path and, importantly, preserves each rank's local
    # device. FSDP may only materialize the full state dict on src; in that
    # case allocate on the current local accelerator rather than copying the
    # source rank's device index (for example cuda:0 onto rank 1).
    if rank != src:
        can_reuse_local = state_dict is not None and all(
            key in state_dict
            and tuple(state_dict[key].shape) == shape
            and state_dict[key].dtype == dtype
            for key, shape, dtype, _device in metadata
        )
        if can_reuse_local:
            state_dict = {key: state_dict[key] for key, *_rest in metadata}
        else:

            def local_device(source_device: str) -> torch.device:
                device = torch.device(source_device)
                if device.type == "cuda" and torch.cuda.is_available():
                    return torch.device("cuda", torch.cuda.current_device())
                if (
                    device.type == "xpu"
                    and hasattr(torch, "xpu")
                    and torch.xpu.is_available()
                ):
                    return torch.device("xpu", torch.xpu.current_device())
                return device

            state_dict = {
                key: torch.empty(shape, dtype=dtype, device=local_device(source_device))
                for key, shape, dtype, source_device in metadata
            }

    # Broadcast each tensor in-place.
    for tensor in state_dict.values():
        dist.broadcast(tensor, src=src)

    return state_dict


class BaseExecutor:
    def __init__(self, grad_accum_steps: int = 1, grad_accum_dtype: str = "float32"):
        self.grad_accum_steps = max(grad_accum_steps, 1)
        self._sync_gradients = True
        if grad_accum_dtype not in ("float32", "bfloat16", "model"):
            raise ValueError("grad_accum_dtype must be float32, bfloat16 or model")
        self.grad_accum_dtype = grad_accum_dtype
        self._grad_accumulator = None

    def prepare(
        self,
        model_fn: Callable[[], nn.Module],
        optimizer_fn: Optional[Callable[[nn.Module], Optimizer]] = None,
        scheduler_fn: Optional[Callable[[Optimizer], LRScheduler]] = None,
        before_wrap: Optional[Callable[[nn.Module], nn.Module]] = None,
        after_wrap: Optional[Callable[[nn.Module], nn.Module]] = None,
    ) -> Tuple[nn.Module, Optional[Optimizer], Optional[LRScheduler]]:
        model = model_fn()
        if before_wrap is not None:
            model = before_wrap(model)
        model = self._prepare_model(model)
        if after_wrap is not None:
            model = after_wrap(model)
        optimizer = None
        scheduler = None
        if optimizer_fn is not None:
            optimizer = optimizer_fn(model)
            if self._grad_accumulator is not None and not getattr(
                optimizer, "supports_main_grad", False
            ):
                self._grad_accumulator.close()
                self._grad_accumulator = None
                raise TypeError(
                    "Main-gradient accumulation requires an optimizer supporting main_grad; "
                    "use PrecisionOptimizer or grad_accum_dtype='model'"
                )
            if scheduler_fn is not None:
                scheduler = scheduler_fn(optimizer)
        return model, optimizer, scheduler

    def _prepare_model(self, model: nn.Module) -> nn.Module:
        self._prepare_gradients(model)
        return model

    def _uses_main_gradients(self, model: nn.Module) -> bool:
        return self.grad_accum_dtype != "model" and any(
            p.requires_grad and p.dtype != getattr(torch, self.grad_accum_dtype)
            for p in model.parameters()
        )

    def _prepare_gradients(self, model: nn.Module, bucket_cap_mb: float = 25) -> None:
        if self._uses_main_gradients(model):
            self._grad_accumulator = MainGradientAccumulator(
                model,
                lambda: self.sync_gradients,
                bucket_cap_mb,
                dtype=getattr(torch, self.grad_accum_dtype),
            )

    def rollout_capabilities(self) -> RolloutCapabilities:
        """Describe whether an in-process rollout may share this model."""
        return RolloutCapabilities(supports_in_process=True)

    def model_for_inference(self, model: nn.Module) -> nn.Module:
        """Return the executor-owned model view supported by inference."""
        capabilities = self.rollout_capabilities()
        if not capabilities.supports_in_process:
            raise RuntimeError(
                capabilities.reason or "In-process rollout is unsupported"
            )
        return model

    def _no_sync(self, model: nn.Module):
        return contextlib.nullcontext()

    @contextmanager
    def accumulate_explicit(self, model: nn.Module, sync: bool):
        """Use an explicit collective boundary for a global data window."""
        self._sync_gradients = sync
        if sync:
            yield
        else:
            with self._no_sync(model):
                yield

    def backward(self, loss: torch.Tensor):
        if self._grad_accumulator is not None:
            self._grad_accumulator.begin_backward()
        loss.backward()
        if self._grad_accumulator is not None:
            self._grad_accumulator.finish_backward()

    def model_state_dict(self, model: nn.Module):
        """The checkpoint payload of *model*, without the compile prefix."""
        raw = getattr(model, "_orig_mod", model)
        state_dict = strip_compile_prefix(raw.state_dict())
        return gather_tp_state_dict(raw, state_dict)

    @property
    def checkpoint_group(self):
        """Communication domain whose leader publishes this model's checkpoint."""
        return None

    @property
    def writes_checkpoints(self) -> bool:
        """Whether this rank owns the published checkpoint payload."""
        return not self.use_distributed or dist.get_rank(self.checkpoint_group) == 0

    @contextmanager
    def checkpoint_context(
        self, model: nn.Module, *, optimizer, export_dtype, extra_optimizers=()
    ):
        """Gather export weights and original training weights at one step boundary."""
        # Compile wraps the parallel module; gather its original public keys.
        model = getattr(model, "_orig_mod", model)
        tp_group = tp_process_group(model) if self.use_distributed else None
        if self.use_distributed:
            dist.barrier(group=self.checkpoint_group)
            if tp_group is not None:
                dist.barrier(group=tp_group)
        with contextlib.ExitStack() as stack:
            for component in dict.fromkeys((optimizer, *extra_optimizers)):
                optimizer_context = getattr(component, "checkpoint_context", None)
                if optimizer_context is not None:
                    stack.enter_context(optimizer_context())
            state_dict = self._gather_state_dict(model)
            weight_extras = {}
            if export_dtype is not None:
                masters = {}
                master_state_dict = getattr(optimizer, "master_state_dict", None)
                if master_state_dict is not None and (
                    state_dict is not None
                    or (tp_group is not None and self.writes_checkpoints)
                ):
                    module = self.model_for_inference(model)
                    named_parameters = strip_compile_prefix(
                        dict(module.named_parameters(remove_duplicate=False))
                    )
                    masters = master_state_dict(named_parameters.items())
                    if tp_group is not None and masters:
                        masters = gather_tp_state_dict(module, masters)
                if state_dict is not None:
                    weight_extras["training_model"] = {
                        name: value.detach().to(device="cpu", copy=True)
                        for name, value in state_dict.items()
                    }
                    target = getattr(torch, export_dtype)
                    exported = {}
                    for name, value in state_dict.items():
                        source = masters.get(name, value)
                        exported[name] = source.to(
                            device="cpu",
                            dtype=target
                            if source.is_floating_point()
                            else source.dtype,
                            copy=True,
                        )
                    state_dict = exported
            yield state_dict, weight_extras
        if self.use_distributed:
            if tp_group is not None:
                dist.barrier(group=tp_group)
            dist.barrier(group=self.checkpoint_group)

    def _gather_state_dict(self, model: nn.Module):
        state_dict = self.model_state_dict(model)
        tp_group = tp_process_group(model) if self.use_distributed else None
        if not self.writes_checkpoints or (
            tp_group is not None and dist.get_rank(tp_group) != 0
        ):
            return None
        return state_dict

    @property
    def use_distributed(self) -> bool:
        return get_world_size() > 1

    @property
    def sync_gradients(self) -> bool:
        """Observe the current explicit boundary; optimizer calls are ungated."""
        return self._sync_gradients

    def scale_gradients(self, model: nn.Module, factor: float) -> None:
        if self._grad_accumulator is None:
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(factor)
            return
        gradients = [
            gradient
            for parameter in model.parameters()
            if (gradient := parameter_gradient(parameter)) is not None
        ]
        if gradients:
            torch._foreach_mul_(gradients, factor)

    def clip_grad_norm(self, model: nn.Module, max_norm: float) -> float:
        return float(clip_model_gradients(model, max_norm))

    @staticmethod
    def _reduce_microbatch_output(
        strategy: Any, batch: Dict[str, Any], real_count: int
    ) -> Dict[str, Any]:
        outputs = list(strategy.loss_outputs(batch))
        if not outputs:
            raise RuntimeError("strategy update produced no loss")
        count = float(outputs[0].get("normalizer", real_count))
        if any(
            float(output.get("normalizer", real_count)) != count for output in outputs
        ):
            raise RuntimeError("losses in one microbatch must share a normalizer")
        metrics: Dict[str, float] = {}
        for output in outputs:
            for name, value in output["metrics"].items():
                metrics[name] = metrics.get(name, 0.0) + float(value)
        return {
            "loss": sum(output["loss"] for output in outputs),
            "metrics": metrics,
            "normalizer": count,
        }

    def forward_backward_step(
        self,
        model: nn.Module,
        strategy: Any,
        chunks: Sequence[Tuple[Dict[str, Any], int]],
        *,
        topology: Any = None,
        cp_size: int = 1,
        on_microbatch_begin: Optional[Callable[[], None]] = None,
        on_microbatch_end: Optional[Callable[[], None]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Run forward/backward across microbatches and normalize gradients."""
        local_count = 0.0
        local_loss = 0.0
        local_metrics: Dict[str, float] = {}
        for index, (batch, real_count) in enumerate(chunks):
            with self.accumulate_explicit(model, sync=index + 1 == len(chunks)):
                if on_microbatch_begin is not None:
                    on_microbatch_begin()
                output = self._reduce_microbatch_output(strategy, batch, real_count)
                count = (
                    float(output.get("normalizer", real_count)) if real_count else 0.0
                )
                self.backward(output["loss"] * count)
                local_count += count
                reported_loss = float(output["loss"].detach().item())
                if cp_size > 1:
                    reported_loss = output["metrics"]["task_loss"]
                local_loss += reported_loss * count
                for name, value in output["metrics"].items():
                    local_metrics[name] = local_metrics.get(name, 0.0) + value * count
                if on_microbatch_end is not None:
                    on_microbatch_end()

        device = next(model.parameters()).device
        totals = torch.tensor(
            [local_count, local_loss, *local_metrics.values()],
            dtype=torch.float64,
            device=device,
        )
        dp_size = 1
        if topology is not None:
            topology.reduce_sum(totals)
            dp_size = topology.dp_size
        denominator = float(totals[0].item())
        if denominator <= 0:
            raise RuntimeError("global update contains no valid training targets")
        self.scale_gradients(model, dp_size / denominator)
        critic = getattr(strategy, "critic", None)
        if critic is not None:
            for parameter in critic.parameters():
                gradient = parameter_gradient(parameter)
                if gradient is not None:
                    if topology is not None:
                        topology.reduce_sum(gradient)
                    gradient.mul_(1.0 / denominator)
        loss = float(totals[1].item()) / denominator
        metrics = {
            name: float(totals[index + 2].item()) / denominator
            for index, name in enumerate(local_metrics)
        }
        metrics["loss"] = loss
        return loss, metrics

    def eval_step(
        self, model: nn.Module, strategy: Any, batch: Dict[str, Any]
    ) -> torch.Tensor:
        """Evaluate one validation batch and return its scalar loss tensor."""
        output = strategy(batch)
        if getattr(strategy, "cp", None) is not None and "task_loss" in output.get(
            "metrics", {}
        ):
            loss = output["loss"]
            return loss.new_tensor(output["metrics"]["task_loss"])
        return output["loss"]


class ExecutorFactory(BaseFactory[BaseExecutor]):
    pass


@ExecutorFactory.register("none")
class NoneExecutor(BaseExecutor):
    pass
