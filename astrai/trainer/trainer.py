import logging
import random
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from astrai.config import TrainConfig
from astrai.data import GlobalBatchSampler
from astrai.parallel.executor.gradients import parameter_gradient
from astrai.parallel.setup import agree_stop, get_rank, spawn_parallel_fn
from astrai.trainer.callbacks import (
    CheckpointCallback,
    GradientCheckpointingCallback,
    GradientClippingCallback,
    MetricCallback,
    ProgressBarCallback,
    RolloutMetricsBatch,
    TrainCallback,
)
from astrai.trainer.callbacks.base import RolloutMetricTotals
from astrai.trainer.callbacks.metrics import (
    add_rollout_metric_totals,
    reduce_rollout_metrics,
)
from astrai.trainer.components import resolve_component, stop_loader_workers
from astrai.trainer.context import TrainContext, TrainContextBuilder
from astrai.trainer.rollout.batching import slice_batch
from astrai.trainer.session import TrainSession
from astrai.trainer.step_plan import learner_update_slices

logger = logging.getLogger(__name__)


def seed_everything(seed: int, rank: int = 0) -> None:
    """Seed each rank's generators when starting or resuming a run."""
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _invoke_callback(hook, context: TrainContext, key: str, value: Any):
    """Expose one event value for the duration of the callback."""
    missing = object()
    kwargs = context.kwargs
    previous = kwargs.get(key, missing)
    kwargs[key] = value
    try:
        return hook(context)
    finally:
        if previous is missing:
            kwargs.pop(key, None)
        else:
            kwargs[key] = previous


class Trainer:
    def __init__(
        self, train_config: TrainConfig, callbacks: Optional[List[TrainCallback]] = None
    ):
        self.train_config = train_config
        default_callbacks = self._get_default_callbacks()
        self.callbacks = (
            default_callbacks + callbacks if callbacks else default_callbacks
        )

    def _get_default_callbacks(self) -> List[TrainCallback]:
        cfg = self.train_config
        return [
            GradientCheckpointingCallback(modules=cfg.gradient_checkpointing_modules),
            GradientClippingCallback(cfg.max_grad_norm),
            MetricCallback(
                metrics=cfg.metrics,
                val_step=cfg.val_step,
                grad_snr_interval=cfg.grad_snr_interval,
            ),
            CheckpointCallback(cfg.checkpoint.ckpt_dir, cfg.checkpoint.ckpt_interval),
            ProgressBarCallback(cfg.n_epoch),
        ]

    def _callback_methods(self, name):
        default = getattr(TrainCallback, name)
        for callback in self.callbacks:
            method = getattr(callback, name, None)
            if method is not None and getattr(method, "__func__", None) is not default:
                yield method

    def _call_callbacks(self, method_name: str, context: TrainContext):
        for method in self._callback_methods(method_name):
            method(context)

    @staticmethod
    def _collect_rollout_metrics(context, hooks, result, real_count, totals):
        if not hooks or not real_count:
            return
        batch = RolloutMetricsBatch(
            policy_version=result.policy_version,
            rewards=result.rewards[:real_count].detach().to(device="cpu", copy=True),
            response_lengths=result.response_mask[:real_count].sum(dim=-1).cpu(),
            prompt_texts=tuple(result.prompt_texts[:real_count]),
            finish_reasons=tuple(
                tuple(reasons) for reasons in result.finish_reasons[:real_count]
            ),
        )
        for hook in hooks:
            values = _invoke_callback(hook, context, "batch", batch)
            if values:
                add_rollout_metric_totals(totals, values)

    @staticmethod
    def _commit_metrics(context, rollout_metrics):
        if context.rank == 0 and rollout_metrics:
            context.metric_history.stage(
                {"type": "rollout", "epoch": context.epoch, **rollout_metrics}
            )
        return context.metric_history.commit(
            context.optimizer_step, context.consumed_samples
        )

    def _after_commit(self, context, records, *, agree_stop: bool) -> None:
        self._call_callbacks("after_optimizer_step", context)
        if agree_stop:
            self._agree_stop(context)
        if context.rank == 0 and records:
            for hook in self._callback_methods("on_log"):
                for record in records:
                    _invoke_callback(hook, context, "record", dict(record))

    @staticmethod
    def _step_policy(context: TrainContext) -> None:
        """Mutate actor weights and publish replicas under one version lock."""
        if context.rollout is None:
            context.optimizer.step()
            return

        def update(version: int):
            context.optimizer.step()
            context.rollout.publish_weights(version, context.model)

        context.rollout.apply_weight_update(None, update)
        context.rollout.step()

    def _commit_global_update(
        self, context: TrainContext, new_data: bool, rollout_metrics=None
    ):
        """Commit a global update; failed runs retain the previous safe cursor.

        The step advances before the observers run, so the hooks that log or
        validate record the step they belong to; advancing it after would
        label every logged step with the previous one.
        """
        context.checkpoint_safe = False
        context.metric_history.discard_pending()
        if context.grad_snr_tracker is not None:
            context.grad_snr_tracker.discard()
        committed_samples = context.pending_samples if new_data else 0
        context.optimizer_steps_completed += 1
        if new_data:
            context.consumed_samples += committed_samples
        try:
            self._call_callbacks("before_optimizer_step", context)
            self._step_policy(context)
            context.strategy.after_update()
            context.optimizer.zero_grad()
            if context.scheduler:
                context.scheduler.step()
            context.pending_samples = 0
        except BaseException:
            context.metric_history.discard_pending()
            if context.grad_snr_tracker is not None:
                context.grad_snr_tracker.discard()
                context.grad_snr_value = None
            context.optimizer_steps_completed -= 1
            if new_data:
                context.consumed_samples -= committed_samples
            raise
        if context.grad_snr_tracker is not None:
            context.grad_snr_tracker.commit(context.optimizer_step)
        return self._commit_metrics(context, rollout_metrics)

    def _commit_online_update(
        self, context: TrainContext, batch, new_data: bool, rollout_metrics=None
    ):
        """Account for published actor versions, even if later work fails."""
        context.checkpoint_safe = False
        context.metric_history.discard_pending()
        version_before = context.rollout.policy_version
        records = []
        try:
            self._call_callbacks("before_optimizer_step", context)
            self._step_policy(context)
        finally:
            if context.rollout.policy_version > version_before:
                context.optimizer_steps_completed += 1
                if new_data:
                    count = batch.prompts.shape[0] * context.dp_size
                    context.consumed_samples += count
                    context.epoch_sample_offset += count
                try:
                    context.strategy.after_update()
                    context.optimizer.zero_grad()
                    if context.scheduler:
                        context.scheduler.step()
                    records = self._commit_metrics(context, rollout_metrics)
                except BaseException:
                    context.metric_history.discard_pending()
                    raise
                context.checkpoint_safe = True
            else:
                context.metric_history.discard_pending()
        return records

    def _train_batch(self, context: TrainContext, batch) -> None:
        context.checkpoint_safe = False
        hooks = tuple(self._callback_methods("on_rollout"))
        rollout_metrics = None
        if hooks:
            totals: RolloutMetricTotals = {}
            self._collect_rollout_metrics(
                context, hooks, batch, batch.prompts.shape[0], totals
            )
            rollout_metrics = reduce_rollout_metrics(context, totals)
        executor = context.executor
        with executor.accumulate_explicit(context.model, sync=True):
            self._call_callbacks("on_batch_begin", context)
            prepared = context.strategy.prepare_from_rollout(batch)
            update_loss = None
            update_metrics = {}
            for output in context.strategy.loss_outputs(
                prepared, context.config.rollout.async_train_microbatch_prompts
            ):
                loss = output["loss"]
                executor.backward(loss)
                detached = loss.detach()
                update_loss = (
                    detached if update_loss is None else update_loss + detached
                )
                for name, value in output["metrics"].items():
                    update_metrics[name] = update_metrics.get(name, 0.0) + float(value)
            if update_loss is None:
                raise RuntimeError("training update has no valid loss")
            context.loss = float(update_loss.item())
            context.metrics = update_metrics
            records = self._commit_online_update(
                context, batch, new_data=True, rollout_metrics=rollout_metrics
            )
            self._after_commit(context, records, agree_stop=False)
            self._call_callbacks("on_batch_end", context)

    def _should_stop(self, context: TrainContext) -> bool:
        """Online training stops between rounds; sync training at an agreed step."""
        if context.config.rollout.mode == "async_round":
            return context.stop_requested
        return context.stop_agreed

    def _agree_stop(self, context: TrainContext) -> bool:
        """Agree on a stop with every rank, so none leaves a peer mid-collective."""
        if context.config.rollout.mode == "async_round":
            return context.stop_requested
        device = next(context.model.parameters()).device
        if agree_stop(context.stop_requested, device):
            context.request_stop()
            context.stop_agreed = True
        return context.stop_agreed

    @staticmethod
    def _window_loss_output(strategy, batch, real_count: int):
        """Combine losses for one update without changing their normalization."""
        outputs = list(strategy.loss_outputs(batch))
        if not outputs:
            raise RuntimeError("global window strategy update has no loss")
        count = float(outputs[0].get("normalizer", real_count))
        if any(
            float(output.get("normalizer", real_count)) != count for output in outputs
        ):
            raise RuntimeError(
                "losses in one global window update must share a normalizer"
            )
        metrics = {}
        for output in outputs:
            for name, value in output["metrics"].items():
                metrics[name] = metrics.get(name, 0.0) + float(value)
        return {
            "loss": sum(output["loss"] for output in outputs),
            "metrics": metrics,
            "normalizer": count,
        }

    def _run_global_update(
        self,
        context: TrainContext,
        chunks: List[Tuple[Dict[str, Any], int]],
        window_samples: int,
        window_end: int,
        final_update: bool,
        rollout_metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        """Reduce true objective numerators before committing one update."""
        if context.config.parallel.pp_size > 1:
            self._call_callbacks("on_batch_begin", context)
            context.loss = context.executor.backward_window(
                context.model, chunks, window_samples
            )
            context.metrics = {"loss": context.loss, "task_loss": context.loss}
            self._call_callbacks("on_batch_end", context)
        else:
            self._backward_chunks(context, chunks)
        if final_update:
            context.pending_samples = window_samples
        records = self._commit_global_update(
            context, new_data=final_update, rollout_metrics=rollout_metrics
        )
        if final_update:
            context.epoch_sample_offset = window_end
            context.checkpoint_safe = True
        self._after_commit(context, records, agree_stop=final_update)

    def _backward_chunks(self, context: TrainContext, chunks) -> None:
        local_count = 0.0
        local_loss = 0.0
        local_metrics: Dict[str, float] = {}
        for index, (batch, real_count) in enumerate(chunks):
            with context.executor.accumulate_explicit(
                context.model, sync=index + 1 == len(chunks)
            ):
                self._call_callbacks("on_batch_begin", context)
                output = self._window_loss_output(context.strategy, batch, real_count)
                count = (
                    float(output.get("normalizer", real_count)) if real_count else 0.0
                )
                context.executor.backward(output["loss"] * count)
                local_count += count
                reported_loss = float(output["loss"].detach().item())
                if context.config.parallel.cp_size > 1:
                    reported_loss = output["metrics"]["task_loss"]
                local_loss += reported_loss * count
                for name, value in output["metrics"].items():
                    local_metrics[name] = local_metrics.get(name, 0.0) + value * count
                self._call_callbacks("on_batch_end", context)

        device = next(context.model.parameters()).device
        totals = torch.tensor(
            [local_count, local_loss, *local_metrics.values()],
            dtype=torch.float64,
            device=device,
        )
        context.topology.reduce_sum(totals)
        denominator = float(totals[0].item())
        if denominator <= 0:
            raise RuntimeError("global update contains no valid training targets")
        # DDP averages gradients over replicas (and CP peers, whose token
        # loss already carries the CP factor). Restore the global objective.
        context.executor.scale_gradients(context.model, context.dp_size / denominator)
        critic = getattr(context.strategy, "critic", None)
        if critic is not None:
            for parameter in critic.parameters():
                gradient = parameter_gradient(parameter)
                if gradient is not None:
                    context.topology.reduce_sum(gradient)
                    gradient.mul_(1.0 / denominator)
        context.loss = float(totals[1].item()) / denominator
        context.metrics = {
            name: float(totals[index + 2].item()) / denominator
            for index, name in enumerate(local_metrics)
        }
        context.metrics["loss"] = context.loss

    def _train_global_epoch(self, context: TrainContext, epoch: int) -> None:
        if context.epoch < epoch and context.epoch_sample_offset == context.dataset_len:
            context.epoch_sample_offset = 0
        context.epoch = epoch
        self._call_callbacks("on_epoch_begin", context)
        sampler = context.dataloader.batch_sampler
        if not isinstance(sampler, GlobalBatchSampler):
            raise RuntimeError("global cursor requires GlobalBatchSampler")
        sampler.set_epoch(epoch, context.epoch_sample_offset)
        if not context.stop_agreed:
            self._agree_stop(context)
        iterator = iter(context.dataloader)
        context.train_iterator = iterator
        context.on_shutdown("train_loader", partial(stop_loader_workers, iterator))
        rollout_hooks = tuple(self._callback_methods("on_rollout"))
        for window_start, window_samples, microbatches in sampler.windows():
            if context.stop_agreed:
                break
            batches = [
                (next(iterator), sampler.real_count(window_start, slot))
                for slot in range(microbatches)
            ]
            context.checkpoint_safe = False
            online = context.rollout is not None
            rollout_metrics = None
            if online:
                prepared = []
                totals: RolloutMetricTotals = {}
                for batch, real_count in batches:
                    result, fresh = context.rollout(batch)
                    if fresh:
                        self._collect_rollout_metrics(
                            context, rollout_hooks, result, real_count, totals
                        )
                    prepared.append(
                        {
                            key: value.detach().cpu()
                            if isinstance(value, torch.Tensor)
                            else value
                            for key, value in context.strategy.prepare_from_rollout(
                                result
                            ).items()
                        }
                    )
                if rollout_hooks:
                    rollout_metrics = reduce_rollout_metrics(context, totals)
            else:
                prepared = []

            for selection, final_update in learner_update_slices(
                window_samples,
                context.config.rollout.rl_update_epochs if online else 1,
                context.config.rollout.rl_minibatch_prompts if online else None,
            ):
                chunks = []
                for slot, (batch, real_count) in enumerate(batches):
                    if online:
                        local_first = (
                            slot * context.dp_size * context.config.batch_per_device
                            + context.topology.dp_rank * context.config.batch_per_device
                        )
                        indices = [
                            index
                            for index in range(real_count)
                            if selection.start <= local_first + index < selection.stop
                        ]
                        source = prepared[slot]
                        total = next(
                            value.shape[0]
                            for value in source.values()
                            if isinstance(value, torch.Tensor) and value.ndim
                        )
                        chunk = slice_batch(source, indices or [0], total)
                        chunks.append((chunk, len(indices)))
                    else:
                        chunks.append((batch, real_count))
                self._run_global_update(
                    context,
                    chunks,
                    window_samples,
                    window_start + window_samples,
                    final_update=final_update,
                    rollout_metrics=rollout_metrics,
                )
                rollout_metrics = None

        if not context.stop_agreed:
            stop_loader_workers(iterator)
            dropped = context.dataset_len - context.epoch_sample_offset
            if context.config.epoch_tail_policy == "drop" and dropped > 0:
                context.consumed_samples += dropped
                context.epoch_sample_offset = 0
        else:
            dropped = 0
        self._call_callbacks("on_epoch_end", context)
        if dropped:
            context.epoch = epoch + 1

    def _train_epoch(self, context: TrainContext, epoch: int) -> None:
        if context.config.rollout.mode != "async_round":
            self._train_global_epoch(context, epoch)
            return
        context.epoch = epoch
        context.dataloader.sampler.set_epoch(epoch)
        context.dataloader.sampler.iter = context.epoch_sample_offset // context.dp_size
        self._call_callbacks("on_epoch_begin", context)
        loader_iterator = iter(context.dataloader)
        batches = context.rollout.iter_rounds(
            loader_iterator, lambda: context.stop_requested
        )
        iterator = iter(batches)
        context.train_iterator = iterator
        context.on_shutdown(
            "train_loader", partial(stop_loader_workers, loader_iterator)
        )
        exhausted = False
        while not self._should_stop(context):
            try:
                batch = next(iterator)
            except StopIteration:
                exhausted = True
                break
            self._train_batch(context, batch)
        self._call_callbacks("on_epoch_end", context)
        if exhausted:
            context.epoch_sample_offset = 0
            context.epoch = epoch + 1

    def _trainer_loop(self, param_path: Optional[str] = None, resume: bool = False):
        # Seed before the context is built so initialisation and data drawing start
        # from a defined state. The sampler has its own epoch-seeded generator.
        seed_everything(self.train_config.random_seed, get_rank())
        callbacks = self.callbacks
        self.callbacks = callbacks + [
            resolve_component(spec.type)(**spec.params)
            for spec in self.train_config.callbacks
        ]
        try:
            self._run_session(param_path, resume)
        finally:
            self.callbacks = callbacks

    def _run_session(self, param_path: Optional[str], resume: bool):
        with TrainSession(
            lambda: (
                TrainContextBuilder(self.train_config)
                .with_param_path(param_path, resume=resume)
                .build()
            ),
            self._call_callbacks,
        ) as context:
            context.model.train()
            for epoch in range(context.epoch, context.config.n_epoch):
                if context.stop_agreed or self._agree_stop(context):
                    break
                self._train_epoch(context, epoch)

            if context.stop_requested:
                logger.warning(
                    "Training interrupted by signal, saving emergency checkpoint..."
                )

    def train(self, param_path: Optional[str] = None, resume: bool = False):
        cfg = self.train_config
        spawn_parallel_fn(
            self._trainer_loop,
            backend=cfg.parallel.backend,
            world_size=cfg.parallel.nprocs,
            master_addr=cfg.parallel.master_addr,
            master_port=cfg.parallel.master_port,
            device_type=cfg.parallel.device_type,
            start_method=cfg.parallel.start_method,
            process_group_timeout=cfg.parallel.process_group_timeout,
            param_path=param_path,
            resume=resume,
        )
