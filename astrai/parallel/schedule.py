"""Unified single-step execution schedules (GradAccum vs 1F1B Pipeline)."""

from typing import Any, Callable, Dict, Optional, Protocol, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from astrai.parallel.cp import CPState
from astrai.parallel.executor.base import BaseExecutor
from astrai.parallel.executor.gradients import parameter_gradient
from astrai.parallel.topology import ParallelTopology


def reduce_microbatch_output(
    strategy: Any, batch: Dict[str, Any], real_count: int
) -> Dict[str, Any]:
    """Collect and sum ``strategy.loss_outputs(batch)`` for one microbatch."""
    outputs = list(strategy.loss_outputs(batch))
    if not outputs:
        raise RuntimeError("strategy update produced no loss")
    count = float(outputs[0].get("normalizer", real_count))
    if any(float(output.get("normalizer", real_count)) != count for output in outputs):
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
        local_count = 0.0
        local_loss = 0.0
        local_metrics: Dict[str, float] = {}
        for index, (batch, real_count) in enumerate(chunks):
            with self.executor.accumulate_explicit(
                model, sync=index + 1 == len(chunks)
            ):
                if on_microbatch_begin is not None:
                    on_microbatch_begin()
                output = self._eval_microbatch(strategy, batch, real_count)
                count = (
                    float(output.get("normalizer", real_count)) if real_count else 0.0
                )
                self.executor.backward(output["loss"] * count)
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
        if self.topology is not None:
            self.topology.reduce_sum(totals)
            dp_size = self.topology.dp_size
        denominator = float(totals[0].item())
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
        loss = float(totals[1].item()) / denominator
        metrics = {
            name: float(totals[index + 2].item()) / denominator
            for index, name in enumerate(local_metrics)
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
        moe_aux_loss_coef: float = 0.01,
    ):
        self.executor = executor
        self.topology = topology
        self.batch_per_device = batch_per_device
        self.grad_accum_steps = grad_accum_steps
        self.moe_aux_loss_coef = moe_aux_loss_coef
        self._pipeline: Optional[Any] = None

    def _get_pipeline(self, model: nn.Module):
        from astrai.parallel.pipeline.engine import PipelineUpdate

        if self._pipeline is None or self._pipeline.model is not model:
            self._pipeline = PipelineUpdate(
                model,
                self.topology.mesh,
                batch_size=self.batch_per_device,
                microbatches=self.grad_accum_steps,
                executor=self.executor,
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
            moe_aux_loss_coef=moe_aux_loss_coef,
        )
    return GradAccumSchedule(executor, topology=topology, cp=cp)
