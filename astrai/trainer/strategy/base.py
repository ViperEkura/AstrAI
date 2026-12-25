"""Common training strategy lifecycle and minimal interface."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
from torch import Tensor

from astrai.model.components.mlp import RouterStats
from astrai.parallel import LossReduction
from astrai.trainer.callbacks.metric_util import collect_moe_diagnostics
from astrai.trainer.rollout import RolloutResult
from astrai.trainer.strategy.ops import LossOutput


def _materialize_scalars(
    metrics: Dict[str, Any], normalizer: Optional[Union[float, Tensor]]
) -> Tuple[Dict[str, float], Optional[float]]:
    """Convert scalar metric tensors (and optional tensor normalizer) in one host sync."""
    tensor_keys: List[str] = []
    tensor_vals: List[Tensor] = []
    out_metrics: Dict[str, float] = {}
    for name, value in metrics.items():
        if isinstance(value, Tensor):
            tensor_keys.append(name)
            tensor_vals.append(value.detach().float().reshape(()))
        else:
            out_metrics[name] = float(value)

    norm_is_tensor = isinstance(normalizer, Tensor)
    if norm_is_tensor:
        tensor_vals.append(normalizer.detach().float().reshape(()))

    out_norm: Optional[float] = (
        None if normalizer is None or norm_is_tensor else float(normalizer)
    )
    if tensor_vals:
        devices = {t.device for t in tensor_vals}
        if len(devices) == 1:
            host_vals = torch.stack(tensor_vals).tolist()
        else:
            host_vals = [float(t.item()) for t in tensor_vals]
        for key, val in zip(tensor_keys, host_vals):
            out_metrics[key] = float(val)
        if norm_is_tensor:
            out_norm = float(host_vals[-1])
    return out_metrics, out_norm


class BaseStrategy(ABC):
    """Batch conversion, loss semantics, and algorithm-specific post-update work."""

    #: Declared loss reduction (see :class:`astrai.parallel.runtime.cp.LossReduction`).
    #: Token-mean strategies compose with :class:`astrai.parallel.runtime.cp.CPState`;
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
        self._defer_metric_sync: bool = False
        self.strategy_kwargs = kwargs

    @contextmanager
    def defer_metric_sync(self) -> Iterator[None]:
        """Keep per-microbatch metric scalars on device until step-end reduction."""
        prev = self._defer_metric_sync
        self._defer_metric_sync = True
        try:
            yield
        finally:
            self._defer_metric_sync = prev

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
        normalizer: Optional[Union[float, Tensor]] = None,
    ) -> LossOutput:
        total_loss = task_loss
        if aux_loss is not None:
            weighted_aux_loss = self.moe_aux_loss_coef * aux_loss
            total_loss = total_loss + weighted_aux_loss
            metrics["moe_aux_loss"] = aux_loss
            metrics["moe_aux_loss_weighted"] = weighted_aux_loss
            self._refresh_moe_diagnostics(aux_loss, router_stats)
        metrics["loss"] = total_loss
        if self._defer_metric_sync:
            output: Dict = {
                "loss": total_loss,
                "metrics": {
                    name: (
                        value.detach() if isinstance(value, Tensor) else float(value)
                    )
                    for name, value in metrics.items()
                },
            }
            if normalizer is not None:
                output["normalizer"] = (
                    normalizer.detach()
                    if isinstance(normalizer, Tensor)
                    else float(normalizer)
                )
            return output
        materialized_metrics, materialized_norm = _materialize_scalars(
            metrics, normalizer
        )
        output = {
            "loss": total_loss,
            "metrics": materialized_metrics,
        }
        if materialized_norm is not None:
            output["normalizer"] = materialized_norm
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

    def stateful_components(self) -> Dict[str, Any]:
        """Return checkpointable strategy-owned components keyed by extra name."""
        return {}

    def prepare_from_rollout(self, result: RolloutResult) -> Dict[str, Tensor]:
        """Map a :class:`RolloutResult` to the batch expected by :meth:`compute_loss`."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support online rollout"
        )

    def __call__(self, batch: Dict[str, Tensor]) -> LossOutput:
        return self.compute_loss_output(batch)

    def loss_outputs(
        self, batch: Dict[str, Tensor], microbatch_prompts: Optional[int] = None
    ) -> Iterator[LossOutput]:
        """Yield losses whose gradients belong to one optimizer update."""
        yield self.compute_loss_output(batch)

    def after_update(self) -> None:
        """Update algorithm state after the actor's weight publication."""
