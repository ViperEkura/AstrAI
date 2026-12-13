"""Pipeline parallel executor owning stage setup, 1F1B steps, evaluation, and checkpoints."""

from contextlib import contextmanager
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import Tensor

from astrai.optimization.optimizer.precision import _gather_tensor_tree
from astrai.parallel.executor.base import BaseExecutor
from astrai.parallel.executor.gradients import MainGradientAccumulator
from astrai.parallel.pipeline.engine import PipelineUpdate, _batch_prefix_shape
from astrai.parallel.pipeline.p2p import P2PCommunicator
from astrai.parallel.pipeline.stage import DecoderStage, StageForwardComplete
from astrai.parallel.setup import get_current_device
from astrai.trainer.strategy.supervised import SEQStrategy


class PipelineExecutor(BaseExecutor):
    """Own the local stage, its 1F1B schedule and same-stage DP synchronization."""

    def __init__(self, cfg, topology):
        super().__init__(cfg.grad_accum_steps, cfg.precision.gradient_dtype)
        self.cfg = cfg
        self.topology = topology
        self.pipeline: Optional[PipelineUpdate] = None
        self._p2p: Optional[P2PCommunicator] = None
        self._default_strategy: Optional[Any] = None
        opts = cfg.strategy_kwargs
        self.loss_options = {
            "loss_backend": opts.get("loss_backend", "torch"),
            "loss_chunk_size": opts.get("loss_chunk_size", 512),
            "label_smoothing": opts.get("label_smoothing", 0.0),
            "moe_aux_loss_coef": opts.get("moe_aux_loss_coef", 0.01),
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

    def _get_default_strategy(self, model: DecoderStage):
        if self._default_strategy is None or self._default_strategy.model is not model:
            device = next(model.parameters()).device
            self._default_strategy = SEQStrategy(
                model, str(device), **self.loss_options
            )
        return self._default_strategy

    def _get_p2p(self, device: torch.device) -> P2PCommunicator:
        if self._p2p is None:
            self._p2p = P2PCommunicator(
                self.topology.mesh["pp"].get_group(),
                self.topology.pp_rank,
                self.cfg.parallel.pp_size,
                device,
            )
        return self._p2p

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

    def forward_backward_step(
        self,
        model,
        strategy: Any,
        chunks: Sequence[Tuple[Dict[str, Any], int]],
        *,
        topology: Any = None,
        cp_size: int = 1,
        on_microbatch_begin: Optional[Callable[[], None]] = None,
        on_microbatch_end: Optional[Callable[[], None]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        if self.pipeline is None:
            self.pipeline = PipelineUpdate(
                model,
                self.topology.mesh,
                self.cfg.batch_per_device,
                None,
                self.cfg.grad_accum_steps,
                gradients=self._grad_accumulator,
                **self.loss_options,
            )
        eff_strategy = (
            self._get_default_strategy(model) if strategy is None else strategy
        )
        return self.pipeline.forward_backward(
            eff_strategy,
            chunks,
            on_microbatch_begin=on_microbatch_begin,
            on_microbatch_end=on_microbatch_end,
        )

    def backward_window(
        self, model, chunks, window_samples, *, strategy: Any = None
    ) -> float:
        """Backwards-compatible alias delegating to :meth:`forward_backward_step`."""
        loss, _ = self.forward_backward_step(model, strategy, chunks)
        return loss

    def clip_grad_norm(self, model, max_norm):
        return self.pipeline.clip_grad_norm(max_norm).item()

    def eval_step(self, model, strategy: Any, batch: Dict[str, Any]) -> Tensor:
        param = next(model.parameters())
        device = param.device
        p2p = self._get_p2p(device)
        eff_strategy = (
            self._get_default_strategy(model) if strategy is None else strategy
        )
        rank = self.topology.pp_rank
        last = self.cfg.parallel.pp_size - 1
        aux_coef = float(getattr(eff_strategy, "moe_aux_loss_coef", 0.01))

        injected: Optional[Tensor] = None
        if rank > 0:
            shape = (*_batch_prefix_shape(batch), model.model.config.hidden_size)
            injected = p2p.recv_forward(shape, param.dtype)

        local_aux = 0.0
        if rank == last:
            with model.pipeline_context(inputs_embeds=injected, stop_after_stage=False):
                loss = eff_strategy(batch)["loss"]
        else:
            try:
                with model.pipeline_context(
                    inputs_embeds=injected, stop_after_stage=True
                ):
                    eff_strategy(batch)
            except StageForwardComplete as done:
                stage_out = done.output
            else:
                raise RuntimeError("Strategy did not invoke pipeline stage during eval")
            p2p.send_forward(stage_out["hidden_states"])
            stage_aux = stage_out.get("aux_loss")
            if stage_aux is not None and model.moe_aux_scale > 0.0 and aux_coef > 0.0:
                local_aux = float(stage_aux.detach().item()) * (
                    model.moe_aux_scale * aux_coef
                )
            loss = torch.empty((), device=device)

        loss = p2p.broadcast_from_last(loss)
        if model.total_moe_layers > 0:
            extra_aux = torch.tensor(local_aux, dtype=loss.dtype, device=device)
            dist.all_reduce(extra_aux, group=self.topology.mesh["pp"].get_group())
            loss = loss + extra_aux
        return loss

    def validation_loss(self, model, batch, *, strategy: Any = None) -> Tensor:
        """Backwards-compatible alias delegating to :meth:`eval_step`."""
        return self.eval_step(model, strategy, batch)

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
