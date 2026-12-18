"""Supervised sequence and SFT objectives (token-mean CP protocol)."""

from abc import abstractmethod
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributed.tensor import DTensor

from astrai.extension.cross_entropy import is_available as ce_available
from astrai.extension.cross_entropy import linear_cross_entropy
from astrai.model.components.linear import LinearCrossEntropyHead
from astrai.model.masking import is_packed, make_cu_seqlens, make_doc_boundary_mask
from astrai.parallel import LossReduction, TokenLoss
from astrai.trainer.strategy.base import BaseStrategy
from astrai.trainer.strategy.factory import StrategyFactory
from astrai.trainer.strategy.ops import (
    ForwardResult,
    LossOutput,
    move_to_device,
)


def _unwrap_model(model):
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        model = getattr(model, "_orig_mod", None) or model.module
    return model


class _CEStrategy(BaseStrategy):
    """Shared supervised token-mean CE execution and CP two-phase hooks."""

    loss_reduction = LossReduction.TOKEN_MEAN

    def __init__(
        self,
        model: Union[nn.Module, Callable[..., Dict[str, Tensor]]],
        device: str,
        label_smoothing: float = 0.0,
        loss_backend: str = "torch",
        loss_chunk_size: int = 512,
        **kwargs,
    ):
        super().__init__(model, device, **kwargs)
        if loss_backend not in ("torch", "cuda_linear_ce"):
            raise ValueError("loss_backend must be torch or cuda_linear_ce")
        if (
            isinstance(loss_chunk_size, bool)
            or not isinstance(loss_chunk_size, int)
            or loss_chunk_size <= 0
        ):
            raise ValueError("loss_chunk_size must be a positive integer")
        self.label_smoothing = label_smoothing
        self.loss_backend = loss_backend
        self.loss_chunk_size = loss_chunk_size

    def prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Place the batch on device and synthesize missing inputs."""
        return move_to_device(batch, self.device)

    @abstractmethod
    def shard_spec(self, batch: Dict[str, Tensor]) -> Tuple[List[Tensor], List[int]]:
        """Buffers to shard along the sequence dimension for CPState."""
        raise NotImplementedError

    @abstractmethod
    def forward_tokens(self, batch: Dict[str, Tensor]) -> ForwardResult:
        """Run the model over the (possibly sharded) sequence."""
        raise NotImplementedError

    @abstractmethod
    def reduce_loss(
        self, forward: ForwardResult, batch: Dict[str, Tensor]
    ) -> TokenLoss:
        """Local token reduction: loss sum plus contributing token count."""
        raise NotImplementedError

    def token_loss_output(
        self,
        loss: Tensor,
        reported_loss: Tensor,
        forward: ForwardResult,
        normalizer: Optional[float] = None,
    ) -> LossOutput:
        """Assemble the LossOutput around an already-reduced token loss."""
        return self._loss_output(
            loss,
            {"task_loss": reported_loss.detach()},
            forward.aux_loss,
            forward.router_stats,
            normalizer=normalizer,
        )

    def compute_loss_output(self, batch: Dict[str, Tensor]) -> LossOutput:
        batch = self.prepare_batch(batch)
        forward = self.forward_tokens(batch)
        tokens = self.reduce_loss(forward, batch)
        mean = tokens.mean()
        return self.token_loss_output(
            mean,
            mean,
            forward,
            normalizer=float(tokens.token_count.item()),
        )

    def _forward_ce(self, targets: Tensor, **model_kwargs) -> ForwardResult:
        if self.loss_backend != "cuda_linear_ce":
            outputs = self.model(**model_kwargs)
            return ForwardResult(
                outputs["logits"],
                outputs.get("aux_loss"),
                outputs.get("router_stats"),
            )

        outputs = self.model(
            **model_kwargs, skip_lm_head=True, return_lm_head_weight=True
        )
        hidden = outputs["hidden_states"]
        if targets.shape != hidden.shape[:-1]:
            raise ValueError("targets must match the training token shape")
        weight = outputs["lm_head_weight"]
        bias = outputs.get("lm_head_bias")
        if (
            hidden.is_cuda
            and not isinstance(weight, DTensor)
            and bias is None
            and ce_available()
        ):
            loss_sum = linear_cross_entropy(
                hidden.flatten(0, 1),
                weight,
                targets.flatten(),
                label_smoothing=self.label_smoothing,
                chunk_size=self.loss_chunk_size,
            )
        else:
            head = _unwrap_model(self.model)
            if isinstance(weight, DTensor) and isinstance(
                head.lm_head, LinearCrossEntropyHead
            ):
                loss_sum = head.lm_head(
                    hidden,
                    targets=targets,
                    label_smoothing=self.label_smoothing,
                    chunk_size=self.loss_chunk_size,
                )
            else:
                logits = (
                    head.lm_head(hidden)
                    if isinstance(weight, DTensor)
                    else F.linear(hidden, weight, bias)
                )
                loss_sum = F.cross_entropy(
                    logits.flatten(0, 1).float(),
                    targets.flatten(),
                    label_smoothing=self.label_smoothing,
                    reduction="sum",
                )
        return ForwardResult(
            None,
            outputs.get("aux_loss"),
            outputs.get("router_stats"),
            loss_sum,
        )

    def _supports_varlen(self) -> bool:
        inner = getattr(_unwrap_model(self.model), "model", _unwrap_model(self.model))
        layer_types = getattr(inner, "layer_types", None)
        return layer_types is not None and "gdn" not in layer_types

    def _packed_attention_kwargs(
        self, position_ids: Tensor
    ) -> Dict[str, Optional[Tensor]]:
        input_mask = None
        cu_seqlens = None
        if is_packed(position_ids):
            if self._supports_varlen():
                cu_seqlens = make_cu_seqlens(position_ids)
            else:
                input_mask = make_doc_boundary_mask(position_ids)
        kwargs: Dict[str, Optional[Tensor]] = {"input_mask": input_mask}
        if cu_seqlens is not None:
            kwargs["cu_seqlens"] = cu_seqlens
        return kwargs

    def _ce_sum(self, forward: ForwardResult, targets: Tensor) -> Tensor:
        if forward.loss_sum is not None:
            return forward.loss_sum
        return F.cross_entropy(
            forward.logits.flatten(0, 1).float(),
            targets.flatten(),
            label_smoothing=self.label_smoothing,
            reduction="sum",
        )


@StrategyFactory.register("seq")
class SEQStrategy(_CEStrategy):
    """Standard next-token prediction training strategy."""

    def prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        batch = super().prepare_batch(batch)
        if "position_ids" not in batch:
            input_ids = batch["input_ids"]
            batch["position_ids"] = (
                torch.arange(input_ids.size(1), device=input_ids.device)
                .unsqueeze(0)
                .expand(input_ids.size(0), -1)
            )
        return batch

    def shard_spec(self, batch: Dict[str, Tensor]) -> Tuple[List[Tensor], List[int]]:
        if is_packed(batch["position_ids"]):
            raise NotImplementedError(
                "packed multi-document SEQ cannot shard across cp ranks: "
                "the doc-boundary attention mask cannot ride the ring "
                "attention kernels"
            )
        return (
            [batch["input_ids"], batch["target_ids"], batch["position_ids"]],
            [1, 1, 1],
        )

    def forward_tokens(self, batch: Dict[str, Tensor]) -> ForwardResult:
        position_ids = batch["position_ids"]
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "position_ids": position_ids,
            **self._packed_attention_kwargs(position_ids),
        }
        return self._forward_ce(batch["target_ids"], **model_kwargs)

    def reduce_loss(
        self, forward: ForwardResult, batch: Dict[str, Tensor]
    ) -> TokenLoss:
        ignore_index = -100
        target_ids = batch["target_ids"]
        loss_sum = self._ce_sum(forward, target_ids)
        token_count = (target_ids != ignore_index).sum().to(dtype=torch.float32)
        return TokenLoss(loss_sum, token_count)


@StrategyFactory.register("sft")
class SFTStrategy(_CEStrategy):
    """Supervised Fine-tuning strategy with loss masking."""

    def shard_spec(self, batch: Dict[str, Tensor]) -> Tuple[List[Tensor], List[int]]:
        if is_packed(batch["position_ids"]):
            raise NotImplementedError(
                "packed multi-document SFT cannot shard across cp ranks: "
                "the doc-boundary attention mask cannot ride the ring "
                "attention kernels"
            )
        return (
            [
                batch["input_ids"],
                batch["target_ids"],
                batch["position_ids"],
                batch["loss_mask"],
            ],
            [1, 1, 1, 1],
        )

    def forward_tokens(self, batch: Dict[str, Tensor]) -> ForwardResult:
        position_ids = batch["position_ids"]
        targets = batch["target_ids"]
        if self.loss_backend == "cuda_linear_ce":
            targets = targets.masked_fill(~batch["loss_mask"], -100)
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "position_ids": position_ids,
            **self._packed_attention_kwargs(position_ids),
        }
        return self._forward_ce(targets, **model_kwargs)

    def reduce_loss(
        self, forward: ForwardResult, batch: Dict[str, Tensor]
    ) -> TokenLoss:
        ignore_index = -100
        target_ids = batch["target_ids"].masked_fill(~batch["loss_mask"], ignore_index)
        loss_sum = self._ce_sum(forward, target_ids)
        token_count = (target_ids != ignore_index).sum().to(dtype=torch.float32)
        return TokenLoss(loss_sum, token_count)
