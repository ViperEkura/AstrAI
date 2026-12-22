"""1F1B pipeline execution engine decoupled from Strategy and Executor."""

from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from astrai.parallel.comm.p2p import P2PCommunicator
from astrai.parallel.runtime.cp import reduce_microbatch_output
from astrai.parallel.runtime.gradients import (
    MainGradientAccumulator,
    parameter_gradient,
)
from astrai.parallel.runtime.pipe.stage import DecoderStage
from astrai.parallel.runtime.tp import to_local_tensor
from astrai.torch_utils import unwrap_model

if TYPE_CHECKING:
    from astrai.parallel.runtime.engine import BaseExecutor


class OpKind(Enum):
    FORWARD = "forward"
    BACKWARD = "backward"
    SEND_ACT = "send_act"
    RECV_ACT = "recv_act"
    SEND_GRAD = "send_grad"
    RECV_GRAD = "recv_grad"
    SEND_FWD_RECV_BWD = "send_fwd_recv_bwd"
    SEND_BWD_RECV_FWD = "send_bwd_recv_fwd"


@dataclass(frozen=True)
class ScheduleOp:
    """One atomic compute or P2P operation in a pipeline schedule."""

    kind: OpKind
    mb: int
    recv_mb: Optional[int] = None


def build_1f1b_schedule(
    num_microbatches: int, stage_index: int, num_stages: int
) -> Tuple[ScheduleOp, ...]:
    """Build a non-interleaved 1F1B instruction stream for one pipeline stage."""
    if num_stages < 2:
        raise ValueError(f"1F1B schedule requires num_stages >= 2, got {num_stages}")
    if not 0 <= stage_index < num_stages:
        raise ValueError(
            f"stage_index {stage_index} out of range for num_stages={num_stages}"
        )
    if num_microbatches < 1:
        raise ValueError(f"num_microbatches must be positive, got {num_microbatches}")

    is_first = stage_index == 0
    is_last = stage_index == num_stages - 1
    warmup = min(num_stages - stage_index - 1, num_microbatches)
    remaining = num_microbatches - warmup
    ops: List[ScheduleOp] = []

    for mb in range(warmup):
        if not is_first:
            ops.append(ScheduleOp(OpKind.RECV_ACT, mb))
        ops.append(ScheduleOp(OpKind.FORWARD, mb))
        if not is_last:
            ops.append(ScheduleOp(OpKind.SEND_ACT, mb))

    if remaining > 0 and not is_first:
        ops.append(ScheduleOp(OpKind.RECV_ACT, warmup))

    for step in range(remaining):
        fwd_mb = warmup + step
        bwd_mb = step
        is_last_steady = step == remaining - 1

        ops.append(ScheduleOp(OpKind.FORWARD, fwd_mb))
        if is_last:
            ops.append(ScheduleOp(OpKind.BACKWARD, bwd_mb))
            if not is_last_steady:
                ops.append(ScheduleOp(OpKind.SEND_BWD_RECV_FWD, bwd_mb, fwd_mb + 1))
            else:
                ops.append(ScheduleOp(OpKind.SEND_GRAD, bwd_mb))
        else:
            ops.append(ScheduleOp(OpKind.SEND_FWD_RECV_BWD, fwd_mb, bwd_mb))
            ops.append(ScheduleOp(OpKind.BACKWARD, bwd_mb))
            if not is_first:
                if not is_last_steady:
                    ops.append(ScheduleOp(OpKind.SEND_BWD_RECV_FWD, bwd_mb, fwd_mb + 1))
                else:
                    ops.append(ScheduleOp(OpKind.SEND_GRAD, bwd_mb))

    for mb in range(remaining, num_microbatches):
        if not is_last:
            ops.append(ScheduleOp(OpKind.RECV_GRAD, mb))
        ops.append(ScheduleOp(OpKind.BACKWARD, mb))
        if not is_first:
            ops.append(ScheduleOp(OpKind.SEND_GRAD, mb))

    return tuple(ops)


def unwrap_stage(model: nn.Module) -> DecoderStage:
    """Return the underlying :class:`DecoderStage` inside DDP/compile wrappers."""
    inner = unwrap_model(model)
    wrapped = getattr(inner, "module", None)
    if isinstance(wrapped, DecoderStage):
        return wrapped
    return inner  # type: ignore[return-value]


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


def _set_fsdp_grad_sync(model: nn.Module, enabled: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, FSDPModule):
            mod.set_requires_gradient_sync(enabled, recurse=False)


def _is_fsdp_wrapped(model: nn.Module) -> bool:
    return any(isinstance(mod, FSDPModule) for mod in model.modules())


class PipelineUpdate:
    """Execute an instruction-driven 1F1B step using an explicit Strategy and Executor.

    Supports full 4D ``(pp, dp, cp, tp)`` topologies:
    - Data + context gradient reduction runs over the contiguous ``dp_cp`` group.
    - When ``cp`` (:class:`CPState`) is supplied, every stage shards microbatch
      sequences and activates ring-attention SDPA during forward passes.
    - When TP ``sequence_parallel=True``, inter-stage activations remain
      sequence-sharded (``S_local // tp_size``).
    - Under FSDP2 / ``replicate`` with ``MixedPrecisionPolicy``, P2P activation
      dtypes match ``mp_policy.param_dtype`` rather than master weight dtype.
    """

    def __init__(
        self,
        module: nn.Module,
        mesh,
        batch_size: int = 1,
        seq_len: Optional[int] = None,
        microbatches: int = 1,
        *,
        executor: Optional["BaseExecutor"] = None,
        gradients: Optional[MainGradientAccumulator] = None,
        moe_aux_loss_coef: float = 0.01,
        cp: Optional[Any] = None,
        sequence_parallel: bool = False,
        tp_size: int = 1,
    ):
        self.model = module
        self.stage = unwrap_stage(module)
        self.executor = executor
        self.dp = mesh["dp"].get_group()
        self.pp = mesh["pp"].get_group()
        if "cp" in getattr(mesh, "mesh_dim_names", ()):
            self.dp_cp = mesh[("dp", "cp")]._flatten("dp_cp").get_group()
        else:
            self.dp_cp = self.dp
        self.cp = cp
        self.cp_size = cp.size if cp is not None else 1
        self.sequence_parallel = bool(sequence_parallel)
        self.tp_size = max(int(tp_size), 1)
        self.index = dist.get_rank(self.pp)
        self.num_stages = dist.get_world_size(self.pp)
        self.last = self.index == self.num_stages - 1
        self.first = self.index == 0
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.microbatches = microbatches
        self.local_batch = batch_size * microbatches
        self.hidden_size = self.stage.model.config.hidden_size
        self.device = next(module.parameters()).device
        self.moe_aux_loss_coef = moe_aux_loss_coef
        self.p2p = P2PCommunicator(self.pp, self.index, self.num_stages, self.device)
        self._is_fsdp = _is_fsdp_wrapped(module)
        if gradients is not None:
            self.gradients: Optional[MainGradientAccumulator] = gradients
        elif executor is not None:
            self.gradients = executor._grad_accumulator
        else:
            # Standalone unit-test mode (no external executor supplied).
            self.gradients = MainGradientAccumulator(
                self.stage, synchronize=lambda: False
            )

    def _activation_dtype(self) -> torch.dtype:
        if torch.is_autocast_enabled(self.device.type):
            return torch.get_autocast_dtype(self.device.type)
        mp_policy = getattr(self.executor, "_mp_policy", None)
        if (
            mp_policy is not None
            and getattr(mp_policy, "param_dtype", None) is not None
        ):
            return mp_policy.param_dtype
        return next(self.model.parameters()).dtype

    def _activation_shape(self, batch: Dict[str, Any]) -> Tuple[int, ...]:
        bsz, seq = _batch_prefix_shape(batch)
        if self.cp_size > 1:
            seq //= self.cp_size
        if self.sequence_parallel and self.tp_size > 1:
            seq //= self.tp_size
        return (bsz, seq, self.hidden_size)

    def _prepare_chunks(
        self, chunks: Sequence[Tuple[Dict[str, Any], int]]
    ) -> List[Tuple[Dict[str, Any], int]]:
        real = [(_slice_batch(b, c), c) for b, c in chunks if c > 0]
        if real:
            return real
        return [(_slice_batch(chunks[0][0], 1), 0)]

    def forward_backward(
        self,
        strategy: Any,
        chunks: Sequence[Tuple[Dict[str, Any], int]],
        *,
        on_microbatch_begin: Optional[Callable[[], None]] = None,
        on_microbatch_end: Optional[Callable[[], None]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Run 1F1B against *strategy* and return global ``(loss, metrics)``."""
        if not chunks:
            raise ValueError("forward_backward requires at least one chunk")
        if strategy is None:
            raise ValueError(
                "PipelineUpdate.forward_backward requires an explicit strategy"
            )

        microbatches = self._prepare_chunks(chunks)
        num_mb = len(microbatches)
        act_dtype = self._activation_dtype()
        schedule = build_1f1b_schedule(num_mb, self.index, self.num_stages)
        needs_moe_counts = self.stage.total_moe_layers > 0
        aux_coef = float(getattr(strategy, "moe_aux_loss_coef", self.moe_aux_loss_coef))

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
        bwd_completed = 0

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
                with self.stage.pipeline_context(inputs_embeds=injected):
                    if self.cp is not None:
                        output = self.cp.evaluate_token_mean(strategy, mb_batch)
                    else:
                        output = reduce_microbatch_output(
                            strategy, mb_batch, real_count
                        )
                stage_outputs[op.mb] = output
                mb_counts[op.mb] = float(output["normalizer"]) if real_count else 0.0
                return
            # Invoke self.model (not self.stage directly) so FSDP2/DDP forward
            # hooks fire on every stage; DecoderStage.forward returns stage_out
            # when not is_last without raising exceptions.
            fwd_kwargs: Dict[str, Any] = {}
            cp_buffers: List[Tensor] = []
            cp_dims: List[int] = []
            if self.first:
                input_ids = mb_batch["input_ids"].to(self.device)
                fwd_kwargs["input_ids"] = input_ids
                cp_buffers.append(input_ids)
                cp_dims.append(1)
            else:
                fwd_kwargs["inputs_embeds"] = injected
            if "input_mask" in mb_batch and mb_batch["input_mask"] is not None:
                fwd_kwargs["input_mask"] = mb_batch["input_mask"].to(self.device)
            if "position_ids" in mb_batch and mb_batch["position_ids"] is not None:
                pos_ids = mb_batch["position_ids"].to(self.device)
                fwd_kwargs["position_ids"] = pos_ids
                cp_buffers.append(pos_ids)
                cp_dims.append(1)
            elif self.cp is not None:
                # Synthesize full position_ids so CP sharding assigns each rank
                # its true sequence positions before RoPE.
                bsz, seq = _batch_prefix_shape(mb_batch)
                pos_ids = (
                    torch.arange(seq, device=self.device)
                    .unsqueeze(0)
                    .expand(bsz, -1)
                    .contiguous()
                )
                fwd_kwargs["position_ids"] = pos_ids
                cp_buffers.append(pos_ids)
                cp_dims.append(1)
            cp_ctx = (
                self.cp.shard(cp_buffers, cp_dims)
                if self.cp is not None
                else nullcontext()
            )
            with cp_ctx:
                stage_out = self.model(**fwd_kwargs)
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
            nonlocal local_count, local_loss, non_last_aux_sum, bwd_completed
            mb_idx = op.mb
            is_last_bwd = bwd_completed == num_mb - 1
            if self._is_fsdp:
                _set_fsdp_grad_sync(self.model, is_last_bwd)
            if self.gradients is not None:
                self.gradients.begin_backward()
            if self.last:
                output = stage_outputs.pop(mb_idx)
                count = mb_counts[mb_idx]
                (output["loss"] * count).backward()
                local_count += count
                reported_loss = float(output["loss"].detach().item())
                if self.cp_size > 1:
                    reported_loss = output["metrics"]["task_loss"]
                local_loss += reported_loss * count
                for name, value in output["metrics"].items():
                    local_metrics[name] = local_metrics.get(name, 0.0) + value * count
            else:
                hidden = out_activations.pop(mb_idx)
                stage_aux = aux_losses.pop(mb_idx)
                grad_out = recv_grads.pop(mb_idx)
                aux_term: Optional[Tensor] = None
                if (
                    stage_aux is not None
                    and self.stage.moe_aux_scale > 0.0
                    and aux_coef > 0.0
                ):
                    count = mb_counts.get(mb_idx, 0.0)
                    if count > 0.0:
                        aux_term = stage_aux * (
                            count * self.stage.moe_aux_scale * aux_coef
                        )
                        non_last_aux_sum += float(aux_term.detach().item())
                if aux_term is None:
                    torch.autograd.backward(hidden, grad_out)
                else:
                    torch.autograd.backward(
                        [hidden, aux_term],
                        [grad_out, torch.ones_like(aux_term)],
                    )
            if self.gradients is not None:
                self.gradients.finish_backward()
            bwd_completed += 1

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

        # For DDP/GradientDataParallel, hold no_sync() across the interleaved
        # 1F1B loop (because DDP captures sync flags at forward time) and do a
        # single explicit DP/CP reduction afterwards. For FSDP2 / replicate,
        # _backward flips requires_gradient_sync on the final backward op.
        loop_ctx = (
            self.executor.accumulate_explicit(self.model, sync=False)
            if (self.executor is not None and not self._is_fsdp)
            else nullcontext()
        )
        try:
            with loop_ctx:
                for op in schedule:
                    handlers[op.kind](op)
        finally:
            if self._is_fsdp:
                _set_fsdp_grad_sync(self.model, True)

        if self.gradients is not None:
            if self.stage.local_moe_layers > 0:
                for param in self.gradients.parameters:
                    if param.main_grad is None:
                        view = self.gradients.views[param]
                        view.zero_()
                        param.main_grad = view
            elif any(p.main_grad is None for p in self.gradients.parameters):
                raise RuntimeError("a pipeline parameter did not receive a gradient")

        dp_size = dist.get_world_size(self.dp)
        dp_cp_size = dist.get_world_size(self.dp_cp)
        if self.executor is not None:
            dp_factor = self.executor.sync_gradients_now(
                self.model, dp_group=self.dp_cp
            )
        elif self.gradients is not None and dp_cp_size > 1:
            buffers = [bucket.buffer for bucket in self.gradients.buckets]
            works = [
                dist.all_reduce(buffer, group=self.dp_cp, async_op=True)
                for buffer in buffers
            ]
            for work in works:
                work.wait()
            dp_factor = 1.0
        else:
            dp_factor = 1.0

        tied = self.stage.tied_embedding_param
        if tied is not None:
            tied_grad = parameter_gradient(tied)
            if tied_grad is not None:
                self.p2p.sum_tied_gradient(to_local_tensor(tied_grad))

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

        # CPState.mean_loss pre-scales local_loss by cp_size, so dividing by
        # cp_size here yields the exact global mean for both averaging backends
        # (FSDP2/replicate: dp_factor = dp_size * cp_size -> dp_size / denom)
        # and summing backends (dp_factor = 1 -> 1 / (cp_size * denom)).
        scale = (dp_factor / self.cp_size) / denominator
        if self.executor is not None:
            self.executor.scale_gradients(self.model, scale)
        elif self.gradients is not None:
            torch._foreach_mul_([b.buffer for b in self.gradients.buckets], scale)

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

    def eval_step(self, strategy: Any, batch: Dict[str, Any]) -> Tensor:
        """Evaluate one validation batch across PP stages and return scalar loss."""
        if strategy is None:
            raise ValueError("PipelineUpdate.eval_step requires an explicit strategy")
        act_dtype = self._activation_dtype()
        aux_coef = float(getattr(strategy, "moe_aux_loss_coef", self.moe_aux_loss_coef))
        injected: Optional[Tensor] = None
        if not self.first:
            injected = self.p2p.recv_forward(self._activation_shape(batch), act_dtype)

        local_aux = 0.0
        if self.last:
            with self.stage.pipeline_context(inputs_embeds=injected):
                if self.cp is not None:
                    loss = self.cp.evaluate_token_mean(strategy, batch)["loss"]
                else:
                    loss = strategy(batch)["loss"]
        else:
            fwd_kwargs: Dict[str, Any] = {}
            cp_buffers: List[Tensor] = []
            cp_dims: List[int] = []
            if self.first:
                input_ids = batch["input_ids"].to(self.device)
                fwd_kwargs["input_ids"] = input_ids
                cp_buffers.append(input_ids)
                cp_dims.append(1)
            else:
                fwd_kwargs["inputs_embeds"] = injected
            if "input_mask" in batch and batch["input_mask"] is not None:
                fwd_kwargs["input_mask"] = batch["input_mask"].to(self.device)
            if "position_ids" in batch and batch["position_ids"] is not None:
                pos_ids = batch["position_ids"].to(self.device)
                fwd_kwargs["position_ids"] = pos_ids
                cp_buffers.append(pos_ids)
                cp_dims.append(1)
            elif self.cp is not None:
                bsz, seq = _batch_prefix_shape(batch)
                pos_ids = (
                    torch.arange(seq, device=self.device)
                    .unsqueeze(0)
                    .expand(bsz, -1)
                    .contiguous()
                )
                fwd_kwargs["position_ids"] = pos_ids
                cp_buffers.append(pos_ids)
                cp_dims.append(1)
            cp_ctx = (
                self.cp.shard(cp_buffers, cp_dims)
                if self.cp is not None
                else nullcontext()
            )
            with cp_ctx:
                stage_out = self.model(**fwd_kwargs)
            self.p2p.send_forward(stage_out["hidden_states"])
            stage_aux = stage_out.get("aux_loss")
            if (
                stage_aux is not None
                and self.stage.moe_aux_scale > 0.0
                and aux_coef > 0.0
            ):
                local_aux = float(stage_aux.detach().item()) * (
                    self.stage.moe_aux_scale * aux_coef
                )
            loss = torch.empty((), device=self.device)

        loss = self.p2p.broadcast_from_last(loss)
        if self.stage.total_moe_layers > 0:
            extra_aux = torch.tensor(local_aux, dtype=loss.dtype, device=self.device)
            dist.all_reduce(extra_aux, group=self.pp)
            loss = loss + extra_aux
        return loss

    def backward(
        self,
        inputs: Tensor,
        targets: Tensor,
        position_ids: Optional[Tensor] = None,
        *,
        loss_mask: Optional[Tensor] = None,
        strategy: Any = None,
    ) -> Tensor:
        """Convenience wrapper splitting stacked tensors into microbatches."""
        if inputs.shape[0] != self.local_batch or targets.shape != inputs.shape:
            raise ValueError(
                f"pipeline sequence batches must have batch {self.local_batch} "
                f"and matching targets shape"
            )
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
        loss_val, _ = self.forward_backward(strategy, chunks)
        return torch.tensor(loss_val, dtype=torch.float32, device=self.device)

    def clip_grad_norm(self, max_norm: float) -> Tensor:
        """Clip gradients using the global norm summed across all PP stages."""
        if self.gradients is not None:
            buffers = [b.buffer for b in self.gradients.buckets]
            squared = (
                torch.stack(torch._foreach_norm(buffers, dtype=torch.float32))
                .square()
                .sum()
            )
            tied = self.stage.tied_embedding_param
            if tied is not None and self.last:
                squared = (
                    squared - tied.main_grad.norm(dtype=torch.float32).square()
                ).clamp(min=0.0)
            dist.all_reduce(squared, group=self.pp)
            norm = squared.sqrt()
            torch._foreach_mul_(buffers, (max_norm / (norm + 1e-6)).clamp(max=1))
            return norm

        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        if grads:
            total_norm = torch.nn.utils.get_total_norm(grads)
            if isinstance(total_norm, DTensor):
                total_norm = total_norm.full_tensor()
            squared = total_norm.float().square()
        else:
            squared = torch.zeros((), dtype=torch.float32, device=self.device)
        tied = self.stage.tied_embedding_param
        if tied is not None and self.last and tied.grad is not None:
            tg = (
                tied.grad.full_tensor() if isinstance(tied.grad, DTensor) else tied.grad
            )
            squared = (squared - tg.float().norm().square()).clamp(min=0.0)
        dist.all_reduce(squared, group=self.pp)
        norm = squared.sqrt()
        coef = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        for g in grads:
            g.mul_(coef)
        return norm
