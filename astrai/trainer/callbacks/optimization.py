"""Callbacks for gradient and activation-memory handling."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, List, Optional, Type

from torch import nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from astrai.config.train_config import ActivationCheckpointingConfig
from astrai.extension.runtime import (
    snapshot_op_selection,
    use_op_selection,
)
from astrai.trainer.callbacks.base import TrainCallback

if TYPE_CHECKING:
    from astrai.trainer.context import TrainContext

logger = logging.getLogger(__name__)


class GradientClippingCallback(TrainCallback):
    """
    Gradient clipping callback for trainer.
    """

    def __init__(self, max_grad_norm: float):
        self.max_grad_norm = max_grad_norm

    def before_optimizer_step(self, context: TrainContext):
        context.grad_norm = context.executor.clip_grad_norm(
            context.model, self.max_grad_norm
        )


from astrai.parallel.runtime.parallelizer import resolve_module_type


class GradientCheckpointingCallback(TrainCallback):
    """Activation checkpointing callback driven by :class:`ActivationCheckpointingConfig`."""

    def __init__(
        self,
        config: Optional[ActivationCheckpointingConfig] = None,
        *,
        modules: Optional[List[Type]] = None,
    ):
        if config is not None and modules is not None:
            raise ValueError("Pass either config or modules, not both")
        self.config = config or ActivationCheckpointingConfig(
            mode="selective" if modules else "none",
            targets=[f"{m.__module__}:{m.__qualname__}" for m in (modules or ())],
        )

    def _wrap_module(self, module: nn.Module) -> None:
        if hasattr(module, "_original_forward"):
            return
        fn = module.forward
        module._original_forward = fn
        use_reentrant = self.config.use_reentrant

        def checkpointed_forward(*args, **kwargs):
            selection = snapshot_op_selection()
            if selection.choice("attention")[0] != "cuda_consistent":
                return torch_checkpoint(
                    fn, *args, use_reentrant=use_reentrant, **kwargs
                )
            return torch_checkpoint(
                fn,
                *args,
                use_reentrant=use_reentrant,
                context_fn=lambda: (nullcontext(), use_op_selection(selection)),
                **kwargs,
            )

        module.forward = checkpointed_forward

    @staticmethod
    def _disable(module: nn.Module) -> None:
        if hasattr(module, "_original_forward"):
            module.forward = module._original_forward
            del module._original_forward

    def enable(self, model: nn.Module) -> None:
        cfg = self.config
        if cfg.mode == "none":
            return
        if cfg.mode == "selective":
            target_types = tuple(resolve_module_type(t) for t in cfg.targets)
            for module in model.modules():
                if isinstance(module, target_types):
                    self._wrap_module(module)
        elif cfg.mode == "full" and not cfg.per_stage_layers:
            idx = 0
            for module in model.modules():
                if type(module).__name__ == "DecoderBlock":
                    if idx % cfg.every_n_layers == 0:
                        self._wrap_module(module)
                    idx += 1

    def disable(self, model: nn.Module) -> None:
        model.apply(self._disable)

    def on_train_begin(self, context: TrainContext) -> None:
        if self.config.mode == "none":
            return
        self.enable(context.model)
        logger.info("Gradient checkpointing enabled (mode=%s)", self.config.mode)

    def on_train_end(self, context: TrainContext) -> None:
        self.disable(context.model)
