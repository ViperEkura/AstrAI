"""Executor base: parallel-agnostic training surface and checkpoint ownership."""

import contextlib
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from astrai.factory import BaseFactory
from astrai.parallel.comm.dist import get_world_size
from astrai.parallel.comm.topology import ParallelTopology
from astrai.parallel.runtime.cp import CPState, reduce_microbatch_output
from astrai.parallel.runtime.gradients import (
    MainGradientAccumulator,
    clip_model_gradients,
    parameter_gradient,
)
from astrai.parallel.runtime.pipe.engine import PipelineUpdate
from astrai.parallel.runtime.pipe.stage import gather_pp_checkpoint
from astrai.parallel.sharding import gather_optimizer_state_dict, local_view
from astrai.torch_utils import resolve_dtype, unwrap_model

logger = logging.getLogger(__name__)

_COMPILE_PREFIX = "_orig_mod."


@runtime_checkable
class MainGradOptimizer(Protocol):
    """Optimizer that consumes ``param.main_grad`` buffers during ``step()``."""

    supports_main_grad: bool


@runtime_checkable
class CheckpointContextOptimizer(Protocol):
    """Optimizer requiring a context manager around checkpoint state export."""

    def checkpoint_context(self) -> contextlib.AbstractContextManager[Any]: ...


@runtime_checkable
class MasterWeightOptimizer(Protocol):
    """Optimizer exposing master weights keyed by parameter name."""

    def master_state_dict(
        self, named_parameters: Iterable[Tuple[str, nn.Parameter]]
    ) -> Dict[str, torch.Tensor]: ...


def supports_main_grad(optimizer: Any) -> bool:
    """Return whether *optimizer* explicitly opts into ``main_grad`` accumulation."""
    return isinstance(optimizer, MainGradOptimizer) and bool(
        optimizer.supports_main_grad
    )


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

    # Broadcast each tensor in-place, staging CPU tensors through CUDA on NCCL.
    use_cuda_staging = dist.get_backend() == "nccl"
    for tensor in state_dict.values():
        if use_cuda_staging and tensor.device.type != "cuda":
            buf = tensor.to(device=torch.device("cuda", torch.cuda.current_device()))
            dist.broadcast(buf, src=src)
            if rank != src:
                tensor.copy_(buf)
            del buf
        else:
            dist.broadcast(tensor, src=src)

    return state_dict


class BaseExecutor:
    def __init__(self, grad_accum_steps: int = 1, grad_accum_dtype: str = "float32"):
        self.grad_accum_steps = max(grad_accum_steps, 1)
        self._sync_gradients = True
        if grad_accum_dtype not in ("float32", "model"):
            raise ValueError("grad_accum_dtype must be float32 or model")
        self.grad_accum_dtype = grad_accum_dtype
        self._grad_accumulator = None
        self.topology: Optional[Any] = None
        self.boundaries: Optional[list[int]] = None
        self.compute_dtype: Optional[torch.dtype] = None
        self._schedule: Optional[Any] = None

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
            self.validate_optimizer(optimizer)
            if scheduler_fn is not None:
                scheduler = scheduler_fn(optimizer)
        return model, optimizer, scheduler

    def validate_optimizer(self, optimizer: Optimizer) -> None:
        """Verify *optimizer* matches this executor's main-gradient accumulator."""
        if self._grad_accumulator is not None and not supports_main_grad(optimizer):
            self._grad_accumulator.close()
            self._grad_accumulator = None
            raise TypeError(
                "Main-gradient accumulation requires an optimizer supporting main_grad; "
                "use PrecisionOptimizer or grad_accum_dtype='model'"
            )

    def configure_execution(
        self,
        *,
        topology: Optional[Any] = None,
        schedule: Optional[Any] = None,
        boundaries: Optional[list[int]] = None,
    ) -> None:
        """Attach internal topology/schedule/boundaries (invisible to callers)."""
        if topology is not None:
            self.topology = topology
        if schedule is not None:
            self._schedule = schedule
        if boundaries is not None:
            self.boundaries = boundaries

    def wrap_model(self, model: nn.Module) -> nn.Module:
        """Wrap *model* with this executor's data-parallel / gradient-accum layer."""
        return self._prepare_model(model)

    def _prepare_model(self, model: nn.Module) -> nn.Module:
        self._prepare_gradients(model)
        return model

    def sync_gradients_now(self, model: nn.Module, dp_group=None) -> float:
        """Synchronize accumulated gradients after a no-sync schedule (e.g. 1F1B).

        Returns the multiplier needed to convert synced gradients back to a
        global SUM before dividing by the global token denominator:
        ``1.0`` when summed directly, ``dp_size`` when the backend already
        averaged by ``1 / dp_size`` (e.g. FSDP2 reduce-scatter).
        """
        if dp_group is None or not dist.is_initialized():
            return 1.0
        dp_size = dist.get_world_size(dp_group)
        if dp_size <= 1:
            return 1.0
        if self._grad_accumulator is not None:
            works = [
                dist.all_reduce(buf, group=dp_group, async_op=True)
                for buf in self._grad_accumulator.buffers
            ]
            for work in works:
                work.wait()
            return 1.0
        works = []
        for param in model.parameters():
            if param.grad is not None:
                works.append(
                    dist.all_reduce(
                        local_view(param.grad), group=dp_group, async_op=True
                    )
                )
        for work in works:
            work.wait()
        return 1.0

    def _uses_main_gradients(self, model: nn.Module) -> bool:
        return self.grad_accum_dtype == "float32" and any(
            p.requires_grad and p.dtype != torch.float32 for p in model.parameters()
        )

    def _prepare_gradients(self, model: nn.Module) -> None:
        if self._uses_main_gradients(model):
            self._grad_accumulator = MainGradientAccumulator(model, dtype=torch.float32)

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
        loss.backward()

    def model_state_dict(self, model: nn.Module):
        """The checkpoint payload of *model*, without the compile prefix."""
        return strip_compile_prefix(model.state_dict())

    @property
    def checkpoint_group(self):
        """Communication domain whose leader publishes this model's checkpoint."""
        return None

    @property
    def writes_checkpoints(self) -> bool:
        """Whether this rank owns the published checkpoint payload."""
        if not self.use_distributed:
            return True
        if self.topology is not None:
            return (
                getattr(self.topology, "dp_rank", 0) == 0
                and getattr(self.topology, "cp_rank", 0) == 0
                and getattr(self.topology, "tp_rank", 0) == 0
            )
        return dist.get_rank(self.checkpoint_group) == 0

    @contextmanager
    def _local_checkpoint_context(
        self, model: nn.Module, *, optimizer, export_dtype, extra_optimizers=()
    ):
        if self.use_distributed:
            dist.barrier(group=self.checkpoint_group)
        with contextlib.ExitStack() as stack:
            for component in dict.fromkeys((optimizer, *extra_optimizers)):
                if isinstance(component, CheckpointContextOptimizer):
                    stack.enter_context(component.checkpoint_context())

            gathered_opt = None
            if optimizer is not None and not isinstance(
                optimizer, CheckpointContextOptimizer
            ):
                opt_params = [
                    p
                    for group in getattr(optimizer, "param_groups", ())
                    for p in group["params"]
                ]
                if any(local_view(p) is not p for p in opt_params):
                    full_opt = gather_optimizer_state_dict(optimizer)
                    if self.writes_checkpoints:
                        gathered_opt = full_opt
                    else:
                        del full_opt

            # Compile wraps the parallel module; gather its original public keys.
            model = unwrap_model(model)
            state_dict = self._gather_state_dict(model)
            weight_extras: Dict[str, Any] = {}
            if gathered_opt is not None:
                weight_extras["optimizer"] = gathered_opt
            if state_dict is not None and export_dtype is not None:
                masters = {}
                if isinstance(optimizer, MasterWeightOptimizer):
                    module = getattr(model, "module", model)
                    named_parameters = strip_compile_prefix(
                        dict(module.named_parameters(remove_duplicate=False))
                    )
                    masters = optimizer.master_state_dict(named_parameters.items())
                weight_extras["training_model"] = {
                    name: value.detach().to(device="cpu", copy=True)
                    for name, value in state_dict.items()
                }
                target = resolve_dtype(export_dtype)
                exported = {}
                for name, value in state_dict.items():
                    source = masters.get(name, value)
                    exported[name] = source.to(
                        device="cpu",
                        dtype=target if source.is_floating_point() else source.dtype,
                        copy=True,
                    )
                state_dict = exported
            yield state_dict, weight_extras
        if self.use_distributed:
            dist.barrier(group=self.checkpoint_group)

    @contextmanager
    def checkpoint_context(
        self, model: nn.Module, *, optimizer, export_dtype, extra_optimizers=()
    ):
        """Gather export weights and original training weights at one step boundary."""
        if self.topology is not None and self.topology.pp_size > 1:
            with self._local_checkpoint_context(
                model,
                optimizer=optimizer,
                export_dtype=export_dtype,
                extra_optimizers=extra_optimizers,
            ) as (weights, extras):
                yield gather_pp_checkpoint(
                    self.topology,
                    weights,
                    extras,
                    optimizer=optimizer,
                    pp_boundaries=self.boundaries,
                )
            return
        with self._local_checkpoint_context(
            model,
            optimizer=optimizer,
            export_dtype=export_dtype,
            extra_optimizers=extra_optimizers,
        ) as result:
            yield result

    def _gather_state_dict(self, model: nn.Module):
        state_dict = self.model_state_dict(model)
        if not self.writes_checkpoints:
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
        if factor == 1.0:
            return
        if self._grad_accumulator is None:
            by_dev_dtype: Dict[Tuple[torch.device, torch.dtype], list[Tensor]] = {}
            for parameter in model.parameters():
                if parameter.grad is not None:
                    local_grad = local_view(parameter.grad)
                    if local_grad.numel() > 0:
                        by_dev_dtype.setdefault(
                            (local_grad.device, local_grad.dtype), []
                        ).append(local_grad)
            for (dev, _dt), grads in by_dev_dtype.items():
                if dev.type == "cuda":
                    torch._foreach_mul_(grads, factor)
                else:
                    for grad in grads:
                        grad.mul_(factor)
            return
        gradients = [
            gradient
            for parameter in model.parameters()
            if (gradient := parameter_gradient(parameter)) is not None
        ]
        if gradients:
            torch._foreach_mul_(gradients, factor)

    def clip_local_grad_norm(self, model: nn.Module, max_norm: float) -> float:
        return float(clip_model_gradients(model, max_norm))

    def clip_grad_norm(self, model: nn.Module, max_norm: float) -> float:
        if self._schedule is not None:
            return self._schedule.clip_grad_norm(model, max_norm)
        return self.clip_local_grad_norm(model, max_norm)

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
        schedule = self._schedule
        if schedule is None:
            schedule = GradAccumSchedule(self, topology=topology or self.topology)
        return schedule.step(
            model,
            strategy,
            chunks,
            on_microbatch_begin=on_microbatch_begin,
            on_microbatch_end=on_microbatch_end,
        )

    def eval_step(
        self, model: nn.Module, strategy: Any, batch: Dict[str, Any]
    ) -> torch.Tensor:
        """Evaluate one validation batch and return its scalar loss tensor."""
        if self._schedule is not None:
            return self._schedule.eval_step(model, strategy, batch)
        return strategy(batch)["loss"]


class ExecutorFactory(BaseFactory[BaseExecutor]):
    pass


@ExecutorFactory.register("none")
class NoneExecutor(BaseExecutor):
    def __init__(
        self,
        grad_accum_steps: int = 1,
        grad_accum_dtype: str = "float32",
        checkpoint_group=None,
    ):
        super().__init__(
            grad_accum_steps=grad_accum_steps, grad_accum_dtype=grad_accum_dtype
        )
        self._checkpoint_group = checkpoint_group

    @property
    def checkpoint_group(self):
        return self._checkpoint_group


class StepSchedule(Protocol):
    """Owns microbatch execution order, CP scoping, and global grad clipping."""

    def step(
        self,
        model: nn.Module,
        strategy: Any,
        chunks: Sequence[Tuple[Dict[str, Any], int]],
        *,
        on_microbatch_begin: Optional[Callable[[], None]] = None,
        on_microbatch_end: Optional[Callable[[], None]] = None,
    ) -> Tuple[float, Dict[str, float]]: ...

    def eval_step(
        self, model: nn.Module, strategy: Any, batch: Dict[str, Any]
    ) -> Tensor: ...

    def clip_grad_norm(self, model: nn.Module, max_norm: float) -> float: ...


class GradAccumSchedule:
    """Standard sequential gradient accumulation schedule (``pp_size == 1``)."""

    def __init__(
        self,
        executor: BaseExecutor,
        topology: Optional[ParallelTopology] = None,
        cp: Optional[CPState] = None,
    ):
        self.executor = executor
        self.topology = topology
        self.cp = cp

    def _eval_microbatch(
        self, strategy: Any, batch: Dict[str, Any], real_count: int
    ) -> Dict[str, Any]:
        if self.cp is not None:
            return self.cp.evaluate_token_mean(strategy, batch)
        return reduce_microbatch_output(strategy, batch, real_count)

    def step(
        self,
        model: nn.Module,
        strategy: Any,
        chunks: Sequence[Tuple[Dict[str, Any], int]],
        *,
        on_microbatch_begin: Optional[Callable[[], None]] = None,
        on_microbatch_end: Optional[Callable[[], None]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        cp_size = self.cp.size if self.cp is not None else 1
        device = next(model.parameters()).device
        if (
            self.topology is not None
            and dist.is_initialized()
            and dist.get_backend(self.topology.dp_group) == "nccl"
            and device.type != "cuda"
        ):
            device = torch.device("cuda", torch.cuda.current_device())

        def _as_f64(value: Any) -> Tensor:
            if isinstance(value, Tensor):
                return value.detach().to(device=device, dtype=torch.float64).reshape(())
            return torch.tensor(float(value), dtype=torch.float64, device=device)

        local_count = torch.zeros((), dtype=torch.float64, device=device)
        local_loss = torch.zeros((), dtype=torch.float64, device=device)
        local_metrics: Dict[str, Tensor] = {}
        defer_ctx = (
            strategy.defer_metric_sync()
            if hasattr(strategy, "defer_metric_sync")
            else contextlib.nullcontext()
        )
        with defer_ctx:
            for index, (batch, real_count) in enumerate(chunks):
                with self.executor.accumulate_explicit(
                    model, sync=index + 1 == len(chunks)
                ):
                    if on_microbatch_begin is not None:
                        on_microbatch_begin()
                    output = self._eval_microbatch(strategy, batch, real_count)
                    raw_count = (
                        output.get("normalizer", real_count) if real_count else 0.0
                    )
                    count_t = _as_f64(raw_count)
                    scale_for_bwd = (
                        raw_count.to(
                            device=output["loss"].device, dtype=output["loss"].dtype
                        )
                        if isinstance(raw_count, Tensor)
                        else float(raw_count)
                    )
                    self.executor.backward(output["loss"] * scale_for_bwd)
                    local_count = local_count + count_t
                    reported = (
                        output["metrics"]["task_loss"]
                        if cp_size > 1
                        else output["loss"].detach()
                    )
                    local_loss = local_loss + _as_f64(reported) * count_t
                    for name, value in output["metrics"].items():
                        weighted = _as_f64(value) * count_t
                        local_metrics[name] = (
                            local_metrics[name] + weighted
                            if name in local_metrics
                            else weighted
                        )
                    if on_microbatch_end is not None:
                        on_microbatch_end()

        metric_names = list(local_metrics)
        totals = torch.stack(
            [local_count, local_loss, *(local_metrics[name] for name in metric_names)]
        )
        dp_size = 1
        if self.topology is not None:
            self.topology.reduce_sum(totals)
            dp_size = self.topology.dp_size
        reduced = totals.tolist()
        denominator = float(reduced[0])
        if denominator <= 0:
            raise RuntimeError("global update contains no valid training targets")
        self.executor.scale_gradients(model, dp_size / denominator)
        critic = getattr(strategy, "critic", None)
        if critic is not None:
            for parameter in critic.parameters():
                gradient = parameter_gradient(parameter)
                if gradient is not None:
                    if self.topology is not None:
                        self.topology.reduce_sum(gradient)
                    gradient.mul_(1.0 / denominator)
        loss = float(reduced[1]) / denominator
        metrics = {
            name: float(reduced[index + 2]) / denominator
            for index, name in enumerate(metric_names)
        }
        metrics["loss"] = loss
        return loss, metrics

    def eval_step(
        self, model: nn.Module, strategy: Any, batch: Dict[str, Any]
    ) -> Tensor:
        if self.cp is not None:
            return self.cp.evaluate_token_mean(strategy, batch)["loss"]
        return strategy(batch)["loss"]

    def clip_grad_norm(self, model: nn.Module, max_norm: float) -> float:
        return self.executor.clip_local_grad_norm(model, max_norm)


class Pipeline1F1BSchedule:
    """1F1B pipeline schedule delegating DP sync to the shared :class:`BaseExecutor`."""

    def __init__(
        self,
        executor: BaseExecutor,
        topology: ParallelTopology,
        batch_per_device: int = 1,
        grad_accum_steps: int = 1,
        *,
        cp: Optional[CPState] = None,
        moe_aux_loss_coef: float = 0.01,
    ):
        self.executor = executor
        self.topology = topology
        self.batch_per_device = batch_per_device
        self.grad_accum_steps = grad_accum_steps
        self.cp = cp
        self.moe_aux_loss_coef = moe_aux_loss_coef
        self._pipeline: Optional[Any] = None

    def _get_pipeline(self, model: nn.Module):
        if self._pipeline is None or self._pipeline.model is not model:
            self._pipeline = PipelineUpdate(
                model,
                self.topology.mesh,
                batch_size=self.batch_per_device,
                microbatches=self.grad_accum_steps,
                executor=self.executor,
                topology=self.topology,
                cp=self.cp,
                moe_aux_loss_coef=self.moe_aux_loss_coef,
            )
        return self._pipeline

    def step(
        self,
        model: nn.Module,
        strategy: Any,
        chunks: Sequence[Tuple[Dict[str, Any], int]],
        *,
        on_microbatch_begin: Optional[Callable[[], None]] = None,
        on_microbatch_end: Optional[Callable[[], None]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        return self._get_pipeline(model).forward_backward(
            strategy,
            chunks,
            on_microbatch_begin=on_microbatch_begin,
            on_microbatch_end=on_microbatch_end,
        )

    def eval_step(
        self, model: nn.Module, strategy: Any, batch: Dict[str, Any]
    ) -> Tensor:
        return self._get_pipeline(model).eval_step(strategy, batch)

    def clip_grad_norm(self, model: nn.Module, max_norm: float) -> float:
        return float(self._get_pipeline(model).clip_grad_norm(max_norm).item())


def build_step_schedule(
    executor: BaseExecutor,
    topology: Optional[ParallelTopology],
    *,
    batch_per_device: int = 1,
    grad_accum_steps: int = 1,
    cp: Optional[CPState] = None,
    moe_aux_loss_coef: float = 0.01,
) -> StepSchedule:
    """Select the step schedule matching *topology* (1F1B for PP, GradAccum otherwise)."""
    if topology is not None and topology.pp_size > 1:
        return Pipeline1F1BSchedule(
            executor,
            topology,
            batch_per_device=batch_per_device,
            grad_accum_steps=grad_accum_steps,
            cp=cp,
            moe_aux_loss_coef=moe_aux_loss_coef,
        )
    return GradAccumSchedule(executor, topology=topology, cp=cp)
