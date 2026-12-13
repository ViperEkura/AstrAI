"""Contiguous transformer stages for fixed-length sequence pretraining."""

from collections import OrderedDict
from contextlib import contextmanager
from functools import partial
from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.distributed.pipelining import PipelineStage, Schedule1F1B

from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.optimization.optimizer.precision import _gather_tensor_tree
from astrai.parallel.executor.base import BaseExecutor
from astrai.parallel.executor.gradients import MainGradientAccumulator
from astrai.parallel.setup import get_current_device
from astrai.trainer.strategy.ops import (
    _is_packed,
    make_cu_seqlens,
    make_doc_boundary_mask,
)


class DecoderStage(nn.Module):
    """Take ownership of one layer range, retaining checkpoint parameter names."""

    def __init__(
        self,
        lm: AutoRegressiveLM,
        boundaries: List[int],
        index: int,
        checkpoint_layers: int = 0,
    ):
        super().__init__()
        layers = lm.model.layers
        if (
            not boundaries
            or boundaries[0] != 0
            or boundaries[-1] != len(layers)
            or any(a >= b for a, b in zip(boundaries, boundaries[1:]))
            or not 0 <= index < len(boundaries) - 1
        ):
            raise ValueError("pipeline boundaries must partition all decoder layers")
        if lm.config.tie_word_embeddings or lm.config.ffn_type != "mlp":
            raise ValueError(
                "pipeline pretraining requires untied embeddings and a dense MLP"
            )
        begin, end = boundaries[index : index + 2]
        if not 0 <= checkpoint_layers <= end - begin:
            raise ValueError("checkpoint count exceeds the layers on this stage")
        self.model = lm.model
        self.model.layers = nn.Sequential(
            OrderedDict(
                (
                    str(i),
                    checkpoint_wrapper(layers[i])
                    if i < begin + checkpoint_layers
                    else layers[i],
                )
                for i in range(begin, end)
            )
        )
        self.model.layer_types = self.model.layer_types[begin:end]
        if begin:
            self.model.embed_tokens = nn.Identity()
        if end == len(layers):
            self.lm_head = lm.lm_head
        else:
            self.model.norm = nn.Identity()
        self._pending_position_ids: Optional[List[Tensor]] = None

    def _supports_varlen(self) -> bool:
        layer_types = getattr(self.model, "layer_types", None)
        return layer_types is not None and "gdn" not in layer_types

    def forward(self, inputs: Tensor, position_ids: Optional[Tensor] = None) -> Tensor:
        if position_ids is None and self._pending_position_ids:
            position_ids = self._pending_position_ids.pop(0)
        if position_ids is None:
            return self.model(inputs)["hidden_states"]
        input_mask = None
        cu_seqlens = None
        if _is_packed(position_ids):
            if self._supports_varlen():
                cu_seqlens = make_cu_seqlens(position_ids)
            else:
                input_mask = make_doc_boundary_mask(position_ids)
        return self.model(
            inputs,
            input_mask=input_mask,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
        )["hidden_states"]


def _sequence_loss_sum(
    module, hidden, targets, *, loss_backend, loss_chunk_size, label_smoothing
):
    """Compute the same token-summed objective for training and validation."""
    if loss_backend == "torch":
        logits = module.lm_head(hidden).flatten(0, 1).float()
        return F.cross_entropy(
            logits, targets.flatten(), label_smoothing=label_smoothing, reduction="sum"
        )
    return module.lm_head(
        hidden, targets, chunk_size=loss_chunk_size, label_smoothing=label_smoothing
    )


class PipelineUpdate:
    """Run 1F1B for one DP replica, then synchronize same-stage gradients."""

    def __init__(
        self,
        module,
        mesh,
        microbatch_size,
        seq_len,
        microbatches,
        loss_chunk_size=512,
        *,
        loss_backend="cuda_linear_ce",
        label_smoothing=0.0,
        gradients=None,
    ):
        self.module = module
        pp = mesh["pp"]
        self.pp = pp.get_group()
        self.dp = mesh["dp"].get_group()
        self.index = pp.get_local_rank()
        self.last = self.index == pp.size() - 1
        self.microbatches = microbatches
        self.local_batch = microbatch_size * microbatches
        self.seq_len = seq_len
        self.normalizer = self.local_batch * seq_len
        self.loss_sum = partial(
            _sequence_loss_sum,
            module,
            loss_backend=loss_backend,
            loss_chunk_size=loss_chunk_size,
            label_smoothing=label_smoothing,
        )
        param = next(module.parameters())
        self.device = param.device
        hidden = torch.empty(
            (microbatch_size, seq_len, module.model.config.hidden_size),
            device="meta",
            dtype=param.dtype,
            requires_grad=True,
        )
        ids = torch.empty((microbatch_size, seq_len), device="meta", dtype=torch.long)
        stage = PipelineStage(
            module,
            self.index,
            pp.size(),
            self.device,
            input_args=ids if self.index == 0 else hidden,
            output_args=hidden,
            group=self.pp,
        )
        self.schedule = Schedule1F1B(
            stage,
            microbatches,
            loss_fn=lambda hidden, targets: (
                self.loss_sum(hidden, targets) / self.normalizer
            ),
            scale_grads=False,
        )
        self.gradients = gradients or MainGradientAccumulator(
            module, synchronize=lambda: False
        )

    def backward(
        self,
        inputs: Tensor,
        targets: Tensor,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        expected = (self.local_batch, self.seq_len)
        if inputs.shape != expected or targets.shape != expected:
            raise ValueError(f"pipeline sequence batches must have shape {expected}")
        if position_ids is not None and position_ids.shape != expected:
            raise ValueError(f"pipeline position_ids must have shape {expected}")
        losses = []
        args = (inputs,) if self.index == 0 else ()
        self.module._pending_position_ids = (
            list(position_ids.chunk(self.microbatches, dim=0))
            if position_ids is not None
            else None
        )
        try:
            self.schedule.step(
                *args,
                target=targets if self.last else None,
                losses=losses,
                return_outputs=False,
            )
        finally:
            self.module._pending_position_ids = None
        if any(p.main_grad is None for p in self.gradients.parameters):
            raise RuntimeError("a pipeline parameter did not receive a gradient")
        size = dist.get_world_size(self.dp)
        if size > 1:
            buffers = [bucket.buffer for bucket in self.gradients.buckets]
            works = [
                dist.all_reduce(buffer, group=self.dp, async_op=True)
                for buffer in buffers
            ]
            for work in works:
                work.wait()
            torch._foreach_mul_(buffers, 1 / size)
        loss = (
            torch.stack(losses).detach().sum()
            if self.last
            else torch.zeros((), device=self.device)
        )
        if self.last and size > 1:
            dist.all_reduce(loss, group=self.dp)
            loss.div_(size)
        dist.broadcast(loss, group=self.pp, group_src=dist.get_world_size(self.pp) - 1)
        return loss

    def clip_grad_norm(self, max_norm: float) -> Tensor:
        buffers = [b.buffer for b in self.gradients.buckets]
        squared = (
            torch.stack(torch._foreach_norm(buffers, dtype=torch.float32))
            .square()
            .sum()
        )
        dist.all_reduce(squared, group=self.pp)
        norm = squared.sqrt()
        torch._foreach_mul_(buffers, (max_norm / (norm + 1e-6)).clamp(max=1))
        return norm


class PipelineExecutor(BaseExecutor):
    """Own the local stage, its 1F1B schedule and same-stage DP synchronization."""

    def __init__(self, cfg, topology):
        super().__init__(cfg.grad_accum_steps, cfg.precision.gradient_dtype)
        self.cfg = cfg
        self.topology = topology
        self.pipeline = None
        opts = cfg.strategy_kwargs
        self.loss_options = {
            "loss_backend": opts.get("loss_backend", "torch"),
            "loss_chunk_size": opts.get("loss_chunk_size", 512),
            "label_smoothing": opts.get("label_smoothing", 0.0),
        }
        # Stage leaders exchange CPU checkpoint tensors without staging an entire model on CUDA.
        self.writers = (
            dist.new_group(
                list(range(cfg.parallel.pp_size)),
                backend="gloo",
                use_local_synchronization=True,
            )
            if topology.dp_rank == 0
            else None
        )

    @property
    def checkpoint_group(self):
        return self.topology.dp_group

    def _prepare_model(self, model):
        cfg = self.cfg
        index = self.topology.pp_rank
        depth = len(model.model.layers)
        cuts = cfg.parallel.pp_split_points or [
            i * depth // cfg.parallel.pp_size for i in range(1, cfg.parallel.pp_size)
        ]
        counts = cfg.parallel.pp_checkpoint_counts or [0] * cfg.parallel.pp_size
        self.boundaries = [0, *cuts, depth]
        stage = DecoderStage(model, self.boundaries, index, counts[index]).to(
            get_current_device()
        )
        if self.topology.dp_size > 1:
            for param in stage.parameters():
                dist.broadcast(
                    param.detach(), group=self.topology.dp_group, group_src=0
                )
        dtype = (
            next(stage.parameters()).dtype
            if self.grad_accum_dtype == "model"
            else getattr(torch, self.grad_accum_dtype)
        )
        self._grad_accumulator = MainGradientAccumulator(
            stage, synchronize=lambda: False, dtype=dtype
        )
        return stage

    def _prepare_window(self, model, chunks):
        """Pad sequence length and dummy rows so 1F1B stages keep fixed shapes."""
        device = next(model.parameters()).device
        has_positions = any("position_ids" in batch for batch, _ in chunks)
        max_len = max(batch["input_ids"].shape[1] for batch, _ in chunks)
        if self.pipeline is not None:
            target_len = self.pipeline.seq_len
            if max_len > target_len:
                raise ValueError(
                    f"pipeline sequence length {max_len} exceeds schedule length {target_len}"
                )
        else:
            window_size = getattr(getattr(self.cfg, "data", None), "window_size", 0)
            target_len = (
                max(max_len, window_size) if has_positions and window_size else max_len
            )

        input_parts, target_parts, pos_parts = [], [], []
        for batch, count in chunks:
            x = batch["input_ids"][:count]
            y = batch["target_ids"][:count]
            pad_len = target_len - x.shape[1]
            if pad_len:
                x = F.pad(x, (0, pad_len))
                y = F.pad(y, (0, pad_len), value=-100)
            input_parts.append(x)
            target_parts.append(y)
            if has_positions:
                if "position_ids" in batch:
                    pos = batch["position_ids"][:count]
                else:
                    pos = (
                        torch.arange(batch["input_ids"].shape[1], device=x.device)
                        .unsqueeze(0)
                        .expand(count, -1)
                    )
                if pad_len:
                    pad_pos = (
                        torch.arange(pad_len, dtype=pos.dtype, device=pos.device)
                        .unsqueeze(0)
                        .expand(pos.shape[0], -1)
                    )
                    pos = torch.cat([pos, pad_pos], dim=1)
                pos_parts.append(pos)

        inputs = torch.cat(input_parts)
        targets = torch.cat(target_parts)
        position_ids = torch.cat(pos_parts) if has_positions else None
        local_batch = self.cfg.batch_per_device * self.cfg.grad_accum_steps
        if len(inputs) < local_batch:
            # Keep 1F1B message shapes fixed for partially filled final updates.
            missing = local_batch - len(inputs)
            inputs = F.pad(inputs, (0, 0, 0, missing))
            targets = F.pad(targets, (0, 0, 0, missing), value=-100)
            if position_ids is not None:
                dummy_pos = (
                    torch.arange(
                        position_ids.shape[1],
                        dtype=position_ids.dtype,
                        device=position_ids.device,
                    )
                    .unsqueeze(0)
                    .expand(missing, -1)
                )
                position_ids = torch.cat([position_ids, dummy_pos], dim=0)
        return (
            inputs.to(device),
            targets.to(device),
            position_ids.to(device) if position_ids is not None else None,
        )

    def backward_window(self, model, chunks, window_samples):
        inputs, targets, position_ids = self._prepare_window(model, chunks)
        if self.pipeline is None:
            self.pipeline = PipelineUpdate(
                model,
                self.topology.mesh,
                self.cfg.batch_per_device,
                inputs.shape[1],
                self.cfg.grad_accum_steps,
                gradients=self._grad_accumulator,
                **self.loss_options,
            )
        valid_tokens = (targets != -100).sum(dtype=torch.float32)
        if self.topology.dp_size > 1:
            dist.all_reduce(valid_tokens, group=self.topology.dp_group)
        self.pipeline.normalizer = max(valid_tokens.item(), 1.0) / self.topology.dp_size
        return self.pipeline.backward(inputs, targets, position_ids=position_ids).item()

    def clip_grad_norm(self, model, max_norm):
        return self.pipeline.clip_grad_norm(max_norm).item()

    def validation_loss(self, model, batch):
        pp = self.topology.mesh["pp"].get_group()
        rank = self.topology.pp_rank
        param = next(model.parameters())
        targets = batch["target_ids"].to(param.device)
        position_ids = (
            batch["position_ids"].to(param.device) if "position_ids" in batch else None
        )
        if rank == 0:
            inputs = batch["input_ids"].to(param.device)
        else:
            inputs = param.new_empty((*targets.shape, model.model.config.hidden_size))
            dist.recv(inputs, group=pp, group_src=rank - 1)
        hidden = model(inputs, position_ids=position_ids)
        last = self.cfg.parallel.pp_size - 1
        if rank == last:
            # Validation is valid before the first training schedule is built.
            loss = _sequence_loss_sum(model, hidden, targets, **self.loss_options)
            loss = loss / (targets != -100).sum().clamp(min=1)
        else:
            dist.send(hidden.contiguous(), group=pp, group_dst=rank + 1)
            loss = torch.empty((), device=param.device)
        dist.broadcast(loss, group=pp, group_src=last)
        return loss

    @contextmanager
    def checkpoint_context(
        self, model, *, optimizer, export_dtype, extra_optimizers=()
    ):
        with super().checkpoint_context(
            model,
            optimizer=optimizer,
            export_dtype=export_dtype,
            extra_optimizers=extra_optimizers,
        ) as (weights, extras):
            if self.topology.dp_rank != 0:
                yield None, {}
                return
            merged, training, stages = {}, {}, []
            local = (weights, extras.get("training_model", {}), optimizer.state_dict())
            for source in range(self.cfg.parallel.pp_size):
                part = _gather_tensor_tree(
                    local, source, torch.device("cpu"), self.writers
                )
                if self.topology.pp_rank == 0:
                    merged.update(part[0])
                    training.update(part[1])
                    stages.append(part[2])
            payload = {
                "optimizer": {"pipeline_stages": stages, "boundaries": self.boundaries}
            }
            if training:
                payload["training_model"] = training
            yield (merged if self.topology.pp_rank == 0 else None), payload
