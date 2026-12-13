"""1F1B pipeline execution engine transparent to any single-forward Strategy."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import Tensor

from astrai.parallel.executor.gradients import MainGradientAccumulator
from astrai.parallel.pipeline.p2p import P2PCommunicator
from astrai.parallel.pipeline.schedule import OpKind, ScheduleOp, build_1f1b_schedule
from astrai.parallel.pipeline.stage import DecoderStage, StageForwardComplete
from astrai.trainer.strategy.supervised import SEQStrategy


def _batch_prefix_shape(batch: Dict[str, Any]) -> Tuple[int, ...]:
    for value in batch.values():
        if isinstance(value, Tensor) and value.ndim >= 2:
            return tuple(value.shape[:2])
    raise ValueError("pipeline microbatch must contain a 2-D tensor")


def _slice_batch(batch: Dict[str, Any], count: int) -> Dict[str, Any]:
    return {
        key: value[:count] if isinstance(value, Tensor) and value.ndim > 0 else value
        for key, value in batch.items()
    }


def _evaluate_strategy_output(
    strategy: Any, batch: Dict[str, Any], real_count: int
) -> Dict[str, Any]:
    outputs = list(strategy.loss_outputs(batch))
    if not outputs:
        raise RuntimeError("pipeline strategy update produced no loss")
    count = float(outputs[0].get("normalizer", real_count))
    if any(float(o.get("normalizer", real_count)) != count for o in outputs):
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


class PipelineUpdate:
    """Execute an instruction-driven 1F1B step using an unmodified Strategy."""

    def __init__(
        self,
        module: DecoderStage,
        mesh,
        batch_size: int = 1,
        seq_len: Optional[int] = None,
        microbatches: int = 1,
        *,
        gradients: Optional[MainGradientAccumulator] = None,
        loss_backend: str = "torch",
        loss_chunk_size: int = 512,
        label_smoothing: float = 0.0,
        moe_aux_loss_coef: float = 0.01,
    ):
        self.module = module
        self.dp = mesh["dp"].get_group()
        self.pp = mesh["pp"].get_group()
        self.index = dist.get_rank(self.pp)
        self.num_stages = dist.get_world_size(self.pp)
        self.last = self.index == self.num_stages - 1
        self.first = self.index == 0
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.microbatches = microbatches
        self.local_batch = batch_size * microbatches
        self.hidden_size = module.model.config.hidden_size
        self.device = next(module.parameters()).device
        self._default_strategy_kwargs = {
            "loss_backend": loss_backend,
            "loss_chunk_size": loss_chunk_size,
            "label_smoothing": label_smoothing,
            "moe_aux_loss_coef": moe_aux_loss_coef,
        }
        self._default_strategy: Optional[Any] = None
        self.p2p = P2PCommunicator(self.pp, self.index, self.num_stages, self.device)
        self.gradients = (
            MainGradientAccumulator(module, synchronize=lambda: False)
            if gradients is None
            else gradients
        )

    def _get_default_strategy(self):
        if self._default_strategy is None:
            self._default_strategy = SEQStrategy(
                self.module, str(self.device), **self._default_strategy_kwargs
            )
        return self._default_strategy

    def _activation_dtype(self) -> torch.dtype:
        if torch.is_autocast_enabled(self.device.type):
            return torch.get_autocast_dtype(self.device.type)
        return next(self.module.parameters()).dtype

    def _activation_shape(self, batch: Dict[str, Any]) -> Tuple[int, ...]:
        return (*_batch_prefix_shape(batch), self.hidden_size)

    def _prepare_chunks(
        self, chunks: Sequence[Tuple[Dict[str, Any], int]]
    ) -> List[Tuple[Dict[str, Any], int]]:
        real = [(_slice_batch(b, c), c) for b, c in chunks if c > 0]
        if real:
            return real
        # Zero-sample flush tail on this DP rank: reuse first chunk's schema with
        # count=0 so gradients stay zero while every DP peer stays synchronized.
        return [(_slice_batch(chunks[0][0], 1), 0)]

    def forward_backward(
        self,
        strategy: Any,
        chunks: Sequence[Tuple[Dict[str, Any], int]],
        *,
        on_microbatch_begin: Optional[Callable[[], None]] = None,
        on_microbatch_end: Optional[Callable[[], None]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Run 1F1B directly against *strategy* and return global (loss, metrics)."""
        if not chunks:
            raise ValueError("forward_backward requires at least one chunk")

        microbatches = self._prepare_chunks(chunks)
        num_mb = len(microbatches)
        act_dtype = self._activation_dtype()
        schedule = build_1f1b_schedule(num_mb, self.index, self.num_stages)
        needs_moe_counts = self.module.total_moe_layers > 0
        aux_coef = float(getattr(strategy, "moe_aux_loss_coef", 0.01))

        in_activations: Dict[int, Tensor] = {}
        out_activations: Dict[int, Tensor] = {}
        aux_losses: Dict[int, Optional[Tensor]] = {}
        stage_outputs: Dict[int, Dict[str, Any]] = {}
        mb_counts: Dict[int, float] = {}
        recv_grads: Dict[int, Tensor] = {}
        send_grads: Dict[int, Tensor] = {}

        local_count = 0.0
        local_loss = 0.0
        local_metrics: Dict[str, float] = {}
        non_last_aux_sum = 0.0

        if on_microbatch_begin is not None:
            on_microbatch_begin()

        def _recv_act(op: ScheduleOp) -> None:
            shape = self._activation_shape(microbatches[op.mb][0])
            in_activations[op.mb] = self.p2p.recv_forward(
                shape, act_dtype
            ).requires_grad_(True)

        def _forward(op: ScheduleOp) -> None:
            mb_batch, real_count = microbatches[op.mb]
            injected = None if self.first else in_activations[op.mb]
            if self.last:
                with self.module.pipeline_context(
                    inputs_embeds=injected, stop_after_stage=False
                ):
                    output = _evaluate_strategy_output(strategy, mb_batch, real_count)
                stage_outputs[op.mb] = output
                mb_counts[op.mb] = float(output["normalizer"]) if real_count else 0.0
                return
            try:
                with self.module.pipeline_context(
                    inputs_embeds=injected, stop_after_stage=True
                ):
                    _evaluate_strategy_output(strategy, mb_batch, real_count)
            except StageForwardComplete as done:
                stage_out = done.output
            else:
                raise RuntimeError(
                    "Strategy did not invoke pipeline stage during forward"
                )
            out_activations[op.mb] = stage_out["hidden_states"]
            aux_losses[op.mb] = stage_out.get("aux_loss")

        def _send_act(op: ScheduleOp) -> None:
            self.p2p.send_forward(out_activations[op.mb])

        def _send_fwd_recv_bwd(op: ScheduleOp) -> None:
            recv_mb = op.recv_mb
            recv_shape = self._activation_shape(microbatches[recv_mb][0])
            recv_grads[recv_mb] = self.p2p.send_forward_recv_backward(
                out_activations[op.mb], recv_shape, act_dtype
            )
            if needs_moe_counts:
                mb_counts[recv_mb] = self.p2p.recv_backward_scalar()

        def _recv_grad(op: ScheduleOp) -> None:
            recv_shape = self._activation_shape(microbatches[op.mb][0])
            recv_grads[op.mb] = self.p2p.recv_backward(recv_shape, act_dtype)
            if needs_moe_counts:
                mb_counts[op.mb] = self.p2p.recv_backward_scalar()

        def _backward(op: ScheduleOp) -> None:
            nonlocal local_count, local_loss, non_last_aux_sum
            mb_idx = op.mb
            if self.last:
                output = stage_outputs.pop(mb_idx)
                count = mb_counts[mb_idx]
                (output["loss"] * count).backward()
                local_count += count
                local_loss += float(output["loss"].detach().item()) * count
                for name, value in output["metrics"].items():
                    local_metrics[name] = local_metrics.get(name, 0.0) + value * count
            else:
                hidden = out_activations.pop(mb_idx)
                stage_aux = aux_losses.pop(mb_idx)
                grad_out = recv_grads.pop(mb_idx)
                aux_term: Optional[Tensor] = None
                if (
                    stage_aux is not None
                    and self.module.moe_aux_scale > 0.0
                    and aux_coef > 0.0
                ):
                    count = mb_counts.get(mb_idx, 0.0)
                    if count > 0.0:
                        aux_term = stage_aux * (
                            count * self.module.moe_aux_scale * aux_coef
                        )
                        non_last_aux_sum += float(aux_term.detach().item())
                if aux_term is None:
                    torch.autograd.backward(hidden, grad_out)
                else:
                    torch.autograd.backward(
                        [hidden, aux_term],
                        [grad_out, torch.ones_like(aux_term)],
                    )

            inp = in_activations.pop(mb_idx, None)
            if not self.first:
                if inp is None or inp.grad is None:
                    raise RuntimeError(
                        f"stage {self.index} microbatch {mb_idx} produced no input grad"
                    )
                send_grads[mb_idx] = inp.grad.contiguous()
                inp.grad = None

        def _send_bwd_recv_fwd(op: ScheduleOp) -> None:
            recv_mb = op.recv_mb
            grad_to_send = send_grads.pop(op.mb)
            recv_shape = self._activation_shape(microbatches[recv_mb][0])
            in_activations[recv_mb] = self.p2p.send_backward_recv_forward(
                grad_to_send, recv_shape, act_dtype
            ).requires_grad_(True)
            if needs_moe_counts:
                self.p2p.send_backward_scalar(mb_counts.pop(op.mb))

        def _send_grad(op: ScheduleOp) -> None:
            self.p2p.send_backward(send_grads.pop(op.mb))
            if needs_moe_counts:
                self.p2p.send_backward_scalar(mb_counts.pop(op.mb))

        handlers: Dict[OpKind, Callable[[ScheduleOp], None]] = {
            OpKind.RECV_ACT: _recv_act,
            OpKind.FORWARD: _forward,
            OpKind.SEND_ACT: _send_act,
            OpKind.SEND_FWD_RECV_BWD: _send_fwd_recv_bwd,
            OpKind.RECV_GRAD: _recv_grad,
            OpKind.BACKWARD: _backward,
            OpKind.SEND_BWD_RECV_FWD: _send_bwd_recv_fwd,
            OpKind.SEND_GRAD: _send_grad,
        }
        for op in schedule:
            handlers[op.kind](op)

        if self.module.local_moe_layers > 0:
            for param in self.gradients.parameters:
                if param.main_grad is None:
                    view = self.gradients.views[param]
                    view.zero_()
                    param.main_grad = view
        elif any(p.main_grad is None for p in self.gradients.parameters):
            raise RuntimeError("a pipeline parameter did not receive a gradient")

        tied = self.module.tied_embedding_param
        if tied is not None:
            self.p2p.sum_tied_gradient(tied.main_grad)

        dp_size = dist.get_world_size(self.dp)
        buffers = [bucket.buffer for bucket in self.gradients.buckets]
        if dp_size > 1:
            works = [
                dist.all_reduce(buffer, group=self.dp, async_op=True)
                for buffer in buffers
            ]
            for work in works:
                work.wait()

        # Reduce global token denominator and metrics on last stage, broadcast to all PP stages.
        if self.last:
            metric_names = list(local_metrics.keys())
            totals = torch.tensor(
                [local_count, local_loss, *(local_metrics[n] for n in metric_names)],
                dtype=torch.float64,
                device=self.device,
            )
            if dp_size > 1:
                dist.all_reduce(totals, group=self.dp)
            denominator = float(totals[0].item())
            if denominator <= 0.0:
                raise RuntimeError("global update contains no valid training targets")
            loss_val = float(totals[1].item()) / denominator
            metrics: Dict[str, float] = {
                name: float(totals[idx + 2].item()) / denominator
                for idx, name in enumerate(metric_names)
            }
            summary = torch.tensor(
                [denominator, loss_val], dtype=torch.float64, device=self.device
            )
        else:
            metrics = {}
            summary = torch.empty(2, dtype=torch.float64, device=self.device)

        dist.broadcast(summary, group=self.pp, group_src=self.num_stages - 1)
        denominator = float(summary[0].item())
        loss_val = float(summary[1].item())

        # Scale accumulated summed gradients once by 1 / global_denominator.
        torch._foreach_mul_(buffers, 1.0 / denominator)

        if needs_moe_counts:
            non_last_aux = torch.tensor(
                non_last_aux_sum, dtype=torch.float64, device=self.device
            )
            dist.all_reduce(non_last_aux, group=self.pp)
            if dp_size > 1:
                dist.all_reduce(non_last_aux, group=self.dp)
            extra_aux = float(non_last_aux.item()) / denominator
            loss_val += extra_aux
            if self.last and "moe_aux_loss_weighted" in metrics:
                metrics["moe_aux_loss_weighted"] += extra_aux

        metrics["loss"] = loss_val
        if "task_loss" not in metrics:
            metrics["task_loss"] = loss_val

        if on_microbatch_end is not None:
            on_microbatch_end()

        return loss_val, metrics

    def backward(
        self,
        inputs: Tensor,
        targets: Tensor,
        position_ids: Optional[Tensor] = None,
        *,
        loss_mask: Optional[Tensor] = None,
        strategy: Optional[Any] = None,
    ) -> Tensor:
        """Convenience wrapper splitting stacked tensors into microbatches."""
        if inputs.shape[0] != self.local_batch or targets.shape != inputs.shape:
            raise ValueError(
                f"pipeline sequence batches must have batch {self.local_batch} "
                f"and matching targets shape"
            )
        if position_ids is not None and position_ids.shape != inputs.shape:
            raise ValueError(f"pipeline position_ids must have shape {inputs.shape}")
        if loss_mask is not None and loss_mask.shape != inputs.shape:
            raise ValueError(f"pipeline loss_mask must have shape {inputs.shape}")

        in_chunks = inputs.chunk(self.microbatches, dim=0)
        tgt_chunks = targets.chunk(self.microbatches, dim=0)
        pos_chunks = (
            position_ids.chunk(self.microbatches, dim=0)
            if position_ids is not None
            else (None,) * self.microbatches
        )
        mask_chunks = (
            loss_mask.chunk(self.microbatches, dim=0)
            if loss_mask is not None
            else (None,) * self.microbatches
        )
        chunks: List[Tuple[Dict[str, Tensor], int]] = []
        for x, y, pos, mask in zip(in_chunks, tgt_chunks, pos_chunks, mask_chunks):
            mb: Dict[str, Tensor] = {"input_ids": x, "target_ids": y}
            if pos is not None:
                mb["position_ids"] = pos
            if mask is not None:
                mb["loss_mask"] = mask
            chunks.append((mb, x.shape[0]))
        eff_strategy = self._get_default_strategy() if strategy is None else strategy
        loss_val, _ = self.forward_backward(eff_strategy, chunks)
        return torch.tensor(loss_val, dtype=torch.float32, device=self.device)

    def clip_grad_norm(self, max_norm: float) -> Tensor:
        buffers = [b.buffer for b in self.gradients.buckets]
        squared = (
            torch.stack(torch._foreach_norm(buffers, dtype=torch.float32))
            .square()
            .sum()
        )
        tied = self.module.tied_embedding_param
        if tied is not None and self.last:
            squared = (
                squared - tied.main_grad.norm(dtype=torch.float32).square()
            ).clamp(min=0.0)
        dist.all_reduce(squared, group=self.pp)
        norm = squared.sqrt()
        torch._foreach_mul_(buffers, (max_norm / (norm + 1e-6)).clamp(max=1))
        return norm
