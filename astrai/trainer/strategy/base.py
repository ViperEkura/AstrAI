"""Common training strategy lifecycle and minimal interface."""

from abc import ABC, abstractmethod
from typing import (
    Callable,
    ClassVar,
    Dict,
    Iterator,
    List,
    Optional,
    Union,
)

import torch.nn as nn
from torch import Tensor

from astrai.model.components.mlp import RouterStats
from astrai.parallel.cp import LossReduction
from astrai.trainer.callbacks.metric_util import collect_moe_diagnostics
from astrai.trainer.rollout import RolloutResult
from astrai.trainer.strategy.ops import LossOutput


class BaseStrategy(ABC):
    """Batch conversion, loss semantics, and algorithm-specific post-update work."""

    #: Declared loss reduction (see :class:`astrai.parallel.cp.LossReduction`).
    #: Token-mean strategies compose with :class:`astrai.parallel.cp.CPStrategy`;
    #: sequence-level strategies do not shard and keep the SEQUENCE default.
    loss_reduction: ClassVar[LossReduction] = LossReduction.SEQUENCE

    def __init__(
        self,
        model: Union[nn.Module, Callable[..., Dict[str, Tensor]]],
        device: str,
        *,
        rollout_temperature: float = 1.0,
        **kwargs,
    ):
        self.model = model
        self.device = device
        self.rollout_temperature = rollout_temperature
        self.executor = kwargs.pop("executor", None)
        self.moe_aux_loss_coef = kwargs.pop("moe_aux_loss_coef", 0.01)
        self.gradient_chunked_logprobs = bool(
            kwargs.pop("gradient_chunked_logprobs", False)
        )
        self._moe_metrics: Dict[str, float] = {}
        self.strategy_kwargs = kwargs

    def compute_loss(self, batch: Dict[str, Tensor]) -> Tensor:
        """Scalar view of :meth:`compute_loss_output`, for callers that need one."""
        return self.compute_loss_output(batch)["loss"]

    @abstractmethod
    def compute_loss_output(self, batch: Dict[str, Tensor]) -> LossOutput:
        raise NotImplementedError

    def _loss_output(
        self,
        task_loss: Tensor,
        metrics: Dict[str, Tensor],
        aux_loss: Optional[Tensor] = None,
        router_stats: Optional[List[RouterStats]] = None,
        normalizer: Optional[float] = None,
    ) -> LossOutput:
        total_loss = task_loss
        if aux_loss is not None:
            weighted_aux_loss = self.moe_aux_loss_coef * aux_loss
            total_loss = total_loss + weighted_aux_loss
            metrics["moe_aux_loss"] = aux_loss
            metrics["moe_aux_loss_weighted"] = weighted_aux_loss
            self._refresh_moe_diagnostics(aux_loss, router_stats)
        metrics["loss"] = total_loss
        output: Dict = {
            "loss": total_loss,
            "metrics": {name: value.detach().item() for name, value in metrics.items()},
        }
        if normalizer is not None:
            output["normalizer"] = normalizer
        return output

    def _refresh_moe_diagnostics(
        self,
        aux_loss: Tensor,
        router_stats: Optional[List[RouterStats]] = None,
    ) -> None:
        """Collect MoE routing diagnostics from the latest forward pass."""
        self._moe_metrics = collect_moe_diagnostics(router_stats or [])
        self._moe_metrics["aux_loss"] = float(aux_loss.detach().cpu().item())

    def supports_online(self) -> bool:
        """Whether this strategy can operate with a rollout runner."""
        return False

    def prepare_from_rollout(self, result: RolloutResult) -> Dict[str, Tensor]:
        """Map a :class:`RolloutResult` to the batch expected by :meth:`compute_loss`."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support online rollout"
        )

    def __call__(self, batch: Dict[str, Tensor]) -> LossOutput:
        return self.compute_loss_output(batch)

    def microbatch_chunks(
        self, batch: Dict[str, Tensor], microbatch_prompts: Optional[int] = None
    ) -> List[tuple[Dict[str, Tensor], float]]:
        """Return ``(chunk, weight)`` pairs evaluated for one optimizer update."""
        return [(batch, 1.0)]

    def loss_outputs(
        self, batch: Dict[str, Tensor], microbatch_prompts: Optional[int] = None
    ) -> Iterator[LossOutput]:
        """Yield losses whose gradients belong to one optimizer update."""
        yield self.compute_loss_output(batch)

    def after_update(self) -> None:
        """Update algorithm state after the actor's weight publication."""
