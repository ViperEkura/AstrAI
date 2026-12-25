"""Metric logging and validation callback."""

from __future__ import annotations

import math
import time
from functools import partial
from typing import TYPE_CHECKING, Dict, List

import torch
import torch.distributed as dist

from astrai.parallel import only_on_rank
from astrai.parallel.comm import get_current_device
from astrai.trainer.callbacks.base import RolloutMetricTotals, TrainCallback
from astrai.trainer.callbacks.metric_util import (
    ctx_get_grad_norm,
    ctx_get_grad_snr,
    ctx_get_loss,
    ctx_get_lr,
    ctx_get_moe_metric,
    ctx_get_val_loss,
)

if TYPE_CHECKING:
    from astrai.trainer.context import TrainContext


def add_rollout_metric_totals(
    totals: RolloutMetricTotals, values: RolloutMetricTotals
) -> None:
    for name, (numerator, denominator) in values.items():
        if (
            not isinstance(name, str)
            or not name
            or name in {"type", "step", "consumed_samples", "epoch"}
        ):
            raise ValueError(f"Invalid rollout metric name: {name!r}")
        if (
            not math.isfinite(numerator)
            or not math.isfinite(denominator)
            or denominator < 0
        ):
            raise ValueError(f"Invalid rollout metric totals for {name!r}")
        total, count = totals.get(name, (0.0, 0.0))
        totals[name] = (total + float(numerator), count + float(denominator))


def reduce_rollout_metrics(
    context: TrainContext, local: RolloutMetricTotals
) -> Dict[str, float]:
    if context.dp_size > 1 and dist.is_initialized():
        # Experiments can contribute different metric names on different ranks.
        # Gather only scalar totals, once per rollout window.
        shards = [None] * context.dp_size
        dist.all_gather_object(shards, local, group=context.topology.dp_group)
        local = {}
        for shard in shards:
            add_rollout_metric_totals(local, shard)
    return {name: total / count for name, (total, count) in local.items() if count > 0}


class MetricCallback(TrainCallback):
    def __init__(
        self,
        metrics: List[str] = None,
        val_step: int = 0,
        grad_snr_interval: int = 1,
    ):
        if grad_snr_interval <= 0:
            raise ValueError("grad_snr_interval must be positive")
        self.metrics = metrics or ["loss", "lr"]
        self.val_step = val_step
        self.grad_snr_interval = grad_snr_interval
        self._next_val_step = 0

        self._metric_funcs = {
            "loss": ctx_get_loss,
            "lr": ctx_get_lr,
            "val_loss": ctx_get_val_loss,
            "grad_norm": ctx_get_grad_norm,
            "grad_snr": ctx_get_grad_snr,
            "moe_aux_loss": partial(ctx_get_moe_metric, key="aux_loss"),
            "router_entropy": partial(ctx_get_moe_metric, key="router_entropy"),
            "dead_expert_fraction": partial(
                ctx_get_moe_metric, key="dead_expert_fraction"
            ),
            "load_imbalance_mean": partial(
                ctx_get_moe_metric, key="load_imbalance_mean"
            ),
            "load_imbalance_max": partial(ctx_get_moe_metric, key="load_imbalance_max"),
        }

    _PRE_REDUCED_METRICS = frozenset({"loss", "lr", "grad_norm", "grad_snr"})

    def _metrics(self, context: TrainContext, names):
        metrics = dict(context.metrics)
        for name in names:
            metric_fn = self._metric_funcs.get(name)
            if metric_fn is None:
                continue
            value = metric_fn(context)
            if value is not None:
                metrics[name] = value
        selected = set(context.metrics) | set(names)
        selected.discard("*")
        result = {name: metrics[name] for name in selected if name in metrics}
        if result and context.dp_size > 1 and dist.is_initialized():
            # Sync schedules (GradAccum / 1F1B) already reduce context.metrics,
            # loss, and grad_norm globally, and lr/grad_snr are identical across
            # DP ranks. Only rank-local metrics (e.g. MoE stats or async_round
            # rollout updates) need an extra dp-group average.
            pre_reduced = set(self._PRE_REDUCED_METRICS)
            rollout_cfg = getattr(context.config, "rollout", None)
            if getattr(rollout_cfg, "mode", None) != "async_round":
                pre_reduced.update(context.metrics)
            to_reduce = sorted(name for name in result if name not in pre_reduced)
            if to_reduce:
                values = torch.tensor(
                    [result[name] for name in to_reduce],
                    dtype=torch.float32,
                    device=get_current_device(),
                )
                # dp-dimension average only: cp peers hold values derived from
                # the same batch, so summing them in would double-count.
                values = context.topology.reduce_mean(values)
                result.update(zip(to_reduce, values.tolist()))
        return result

    @only_on_rank(0)
    def _append(self, event_type: str, context: TrainContext, **extra):
        entry = {
            "type": event_type,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "epoch": context.epoch,
            "step": context.optimizer_step,
            "consumed_samples": context.consumed_samples,
            **extra,
        }
        context.metric_history.stage(entry)

    def _run_validation(self, context: TrainContext) -> float:
        context.model.eval()

        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in context.val_dataloader:
                loss = context.executor.eval_step(
                    context.model, context.strategy, batch
                )
                total_loss += loss.item()
                num_batches += 1

        # Sum (loss, batches) across dp replicas and take the ratio; the
        # reduce is a no-op single-process, where the clamp preserves the
        # local zero-batch behavior.
        stats = torch.tensor(
            [total_loss, float(num_batches)], device=get_current_device()
        )
        stats = context.topology.reduce_sum(stats)
        avg_loss = (stats[0] / stats[1].clamp(min=1.0)).item()

        context.model.train()
        return avg_loss

    def _run_rollout_validation(self, context: TrainContext) -> Dict[str, float]:
        """Validation for online strategies via :class:`RolloutEvaluator`.

        Reports reward statistics under the evaluator's own sampling
        params instead of the training RL loss (degenerate under greedy
        decode or group_size == 1).  The generator toggles the model into
        eval mode itself, so no global mode switch is needed here; the
        replay cache and its cadence stay untouched by construction.
        """
        totals: Dict[str, float] = {}
        num_batches = 0
        for batch in context.val_dataloader:
            metrics = context.val_evaluator.evaluate(batch)
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
            num_batches += 1
        if num_batches == 0:
            return {}
        return {name: total / num_batches for name, total in totals.items()}

    def on_train_begin(self, context: TrainContext):
        if "grad_snr" in self.metrics:
            was_safe = context.checkpoint_safe
            context.checkpoint_safe = False
            tracker = context.grad_snr_tracker
            if (
                context.checkpoint is not None
                and "grad_snr" not in context.checkpoint.extra
            ):
                raise ValueError(
                    "resume with grad_snr requires checkpointed estimator state; use a warm start to reset it"
                )
            if tracker is None or tracker.last_step != context.optimizer_step:
                raise ValueError(
                    "gradient SNR state does not match the committed optimizer step"
                )
            if (
                context.checkpoint is not None
                and tracker.interval != self.grad_snr_interval
            ):
                raise ValueError("gradient SNR sampling interval changed on resume")
            tracker.interval = self.grad_snr_interval
            context.checkpoint_safe = was_safe
        if self.val_step > 0:
            next_slot = (
                (context.optimizer_step + self.val_step - 1) // self.val_step
            ) * self.val_step
            # Async rollout observes the pre-update step; offline training
            # advances the counter before calling before_optimizer_step.
            self._next_val_step = next_slot + (
                0 if context.config.rollout.mode == "async_round" else 1
            )

    def before_optimizer_step(self, context):
        context.grad_snr_value = None
        # Observe the globally reduced, clipped gradient before optimizer mutation.
        # Only the trainer may commit the bounded pending estimator state.
        if (
            "grad_snr" in self.metrics
            and context.grad_snr_tracker is not None
            and context.optimizer_step % self.grad_snr_interval == 0
        ):
            norm = getattr(context, "grad_norm", None)
            if norm is None or math.isfinite(norm):
                context.grad_snr_value = context.grad_snr_tracker.stage(
                    context.model,
                    step_span=context.optimizer_step
                    - context.grad_snr_tracker.last_observation_step,
                )

        if (
            context.val_dataloader is not None
            and self.val_step > 0
            and context.optimizer_step >= self._next_val_step
        ):
            if context.val_evaluator is not None:
                context.val_loss = None
                val_metrics = self._run_rollout_validation(context)
                self._next_val_step = context.optimizer_step + self.val_step
                self._append("validation", context, **val_metrics)
            else:
                context.val_loss = self._run_validation(context)
                self._next_val_step = context.optimizer_step + self.val_step
                self._append("validation", context, val_loss=context.val_loss)

        step_metrics = [m for m in self.metrics if m != "val_loss"]
        self._append("step", context, **self._metrics(context, step_metrics))

    def on_shutdown(self, context: TrainContext):
        if context.grad_snr_tracker is not None:
            context.grad_snr_tracker.discard()
