"""Dynamic Fine-Tuning (DFT) and Anchored Supervised Fine-Tuning (ASFT) objectives.

Implements:
- **DFT** (Wu et al., 2025, *On the Generalization of SFT: A Reinforcement Learning
  Perspective with Reward Rectification*, arXiv:2508.05629): token-level probability
  reweighting ``L_DFT = -sg(p_theta(y_t)) * log p_theta(y_t)``.
- **ASFT** (Zhu et al., ICLR 2026, *Anchored Supervised Fine-Tuning*, arXiv:2509.23753):
  combines DFT with KL divergence anchoring to a frozen reference policy
  ``L_ASFT = L_DFT + kl_coef * D_KL(pi_ref || pi_theta)`` (forward KL by default,
  with optional reverse KL ``D_KL(pi_theta || pi_ref)``).
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from astrai.extension.cross_entropy import linear_logprobs
from astrai.parallel import LossReduction, TokenLoss
from astrai.torch_utils import unwrap_model
from astrai.trainer.strategy.factory import StrategyFactory
from astrai.trainer.strategy.ops import (
    ForwardResult,
    LossOutput,
    _can_use_cuda_linear_logprobs,
)
from astrai.trainer.strategy.supervised import SFTStrategy

_VALID_KL_TYPES = ("forward", "reverse")


@dataclass
class _DFTForwardResult(ForwardResult):
    """ForwardResult extended with detached diagnostic sums for DFT/ASFT."""

    ce_sum: Optional[Tensor] = None
    weight_sum: Optional[Tensor] = None


def _dft_stats_from_logprobs(target_logprobs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute ``(dft_sum, ce_sum, weight_sum)`` from FP32 per-token log-probs."""
    log_p = target_logprobs.float()
    ce = -log_p
    prob = log_p.detach().exp()
    dft_sum = (prob * ce).sum()
    return dft_sum, ce.detach().sum(), prob.sum()


def _project_hidden_chunk(
    model: Union[nn.Module, Callable[..., Dict[str, Tensor]]],
    chunk_hidden: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
) -> Tensor:
    if isinstance(weight, DTensor):
        head = unwrap_model(model, strip_ddp=True)
        return head.lm_head(chunk_hidden)
    return F.linear(chunk_hidden, weight, bias)


def _asft_chunk_sums(
    policy_logits: Tensor,
    ref_logits: Tensor,
    chunk_targets: Tensor,
    kl_type: str,
    compute_kl_grad: bool,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute FP32 ``(dft_sum, kl_sum, ce_sum, weight_sum)`` for one token chunk."""
    log_q = F.log_softmax(policy_logits.float(), dim=-1)
    target_logprobs = log_q.gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1)
    dft_sum, ce_sum, weight_sum = _dft_stats_from_logprobs(target_logprobs)

    with torch.no_grad():
        log_p = F.log_softmax(ref_logits.float(), dim=-1)

    if compute_kl_grad:
        if kl_type == "forward":
            kl_per_token = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        else:
            kl_per_token = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
        kl_sum = kl_per_token.sum()
    else:
        with torch.no_grad():
            if kl_type == "forward":
                kl_per_token = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
            else:
                kl_per_token = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
            kl_sum = kl_per_token.sum()

    return dft_sum, kl_sum, ce_sum, weight_sum


@StrategyFactory.register("dft")
class DFTStrategy(SFTStrategy):
    """Dynamic Fine-Tuning (DFT) with stop-gradient token-probability reweighting.

    Replaces uniform cross-entropy ``-log p_t`` with ``-sg(p_t) * log p_t`` over
    valid response tokens (``loss_mask == True``). Shares the ``TOKEN_MEAN`` CP/PP
    protocol and ``SFTDataset`` schema with :class:`SFTStrategy`.
    """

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
        if label_smoothing != 0.0:
            raise ValueError(
                f"DFT/ASFT do not support label_smoothing > 0, got {label_smoothing}"
            )
        super().__init__(
            model,
            device,
            label_smoothing=0.0,
            loss_backend=loss_backend,
            loss_chunk_size=loss_chunk_size,
            **kwargs,
        )

    def _chunked_dft_from_hidden(
        self,
        valid_hidden: Tensor,
        valid_targets: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if bias is None and _can_use_cuda_linear_logprobs(valid_hidden, weight):
            target_logprobs = linear_logprobs(
                valid_hidden,
                weight,
                valid_targets,
                temperature=1.0,
                chunk_size=self.loss_chunk_size,
            )
            return _dft_stats_from_logprobs(target_logprobs)

        def chunk_logprobs(
            chunk_h: Tensor, chunk_t: Tensor, w: Tensor, b: Optional[Tensor]
        ) -> Tensor:
            logits = _project_hidden_chunk(self.model, chunk_h, w, b).float()
            picked = logits.gather(-1, chunk_t.unsqueeze(-1)).squeeze(-1)
            return picked - torch.logsumexp(logits, dim=-1)

        pieces = []
        n_valid = valid_targets.shape[0]
        for start in range(0, n_valid, self.loss_chunk_size):
            end = min(start + self.loss_chunk_size, n_valid)
            pieces.append(
                torch_checkpoint(
                    chunk_logprobs,
                    valid_hidden[start:end],
                    valid_targets[start:end],
                    weight,
                    bias,
                    use_reentrant=False,
                )
            )
        target_logprobs = torch.cat(pieces, dim=0)
        return _dft_stats_from_logprobs(target_logprobs)

    def forward_tokens(self, batch: Dict[str, Tensor]) -> _DFTForwardResult:
        position_ids = batch["position_ids"]
        targets = batch["target_ids"].masked_fill(~batch["loss_mask"], -100)
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "position_ids": position_ids,
            **self._packed_attention_kwargs(position_ids),
        }
        if self.loss_backend != "cuda_linear_ce":
            outputs = self.model(**model_kwargs)
            return _DFTForwardResult(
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

        flat_targets = targets.flatten()
        valid = flat_targets != -100
        if not bool(valid.any()):
            zero = hidden.sum() * 0.0
            return _DFTForwardResult(
                None,
                outputs.get("aux_loss"),
                outputs.get("router_stats"),
                loss_sum=zero,
                ce_sum=zero.detach(),
                weight_sum=zero.detach(),
            )

        valid_hidden = hidden.flatten(0, 1)[valid]
        valid_targets = flat_targets[valid]
        dft_sum, ce_sum, weight_sum = self._chunked_dft_from_hidden(
            valid_hidden, valid_targets, weight, bias
        )
        return _DFTForwardResult(
            None,
            outputs.get("aux_loss"),
            outputs.get("router_stats"),
            loss_sum=dft_sum,
            ce_sum=ce_sum,
            weight_sum=weight_sum,
        )

    def reduce_loss(
        self, forward: ForwardResult, batch: Dict[str, Tensor]
    ) -> TokenLoss:
        target_ids = batch["target_ids"].masked_fill(~batch["loss_mask"], -100)
        flat_targets = target_ids.flatten()
        valid = flat_targets != -100
        token_count = valid.sum().to(dtype=torch.float32)

        if forward.loss_sum is not None:
            return TokenLoss(forward.loss_sum, token_count)

        assert forward.logits is not None
        if not bool(valid.any()):
            zero = forward.logits.sum() * 0.0
            if isinstance(forward, _DFTForwardResult):
                forward.ce_sum = zero.detach()
                forward.weight_sum = zero.detach()
            return TokenLoss(zero, token_count)

        valid_logits = forward.logits.flatten(0, 1)[valid]
        valid_targets = flat_targets[valid]
        n_valid = valid_targets.shape[0]

        dft_parts = []
        ce_parts = []
        weight_parts = []
        for start in range(0, n_valid, self.loss_chunk_size):
            end = min(start + self.loss_chunk_size, n_valid)
            logits_f = valid_logits[start:end].float()
            chunk_targets = valid_targets[start:end]
            picked = logits_f.gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1)
            log_p = picked - torch.logsumexp(logits_f, dim=-1)
            d_sum, c_sum, w_sum = _dft_stats_from_logprobs(log_p)
            dft_parts.append(d_sum)
            ce_parts.append(c_sum)
            weight_parts.append(w_sum)

        dft_sum = torch.stack(dft_parts).sum()
        if isinstance(forward, _DFTForwardResult):
            forward.ce_sum = torch.stack(ce_parts).sum()
            forward.weight_sum = torch.stack(weight_parts).sum()
        return TokenLoss(dft_sum, token_count)

    def token_loss_output(
        self,
        loss: Tensor,
        reported_loss: Tensor,
        forward: ForwardResult,
        normalizer: Optional[float] = None,
    ) -> LossOutput:
        metrics: Dict[str, Tensor] = {"task_loss": reported_loss.detach()}
        if isinstance(forward, _DFTForwardResult) and forward.ce_sum is not None:
            if normalizer is not None and normalizer > 0.0:
                denom = float(normalizer)
                metrics["ce_loss"] = forward.ce_sum.detach() / denom
                metrics["dft_weight_mean"] = forward.weight_sum.detach() / denom
            else:
                zero = reported_loss.detach() * 0.0
                metrics["ce_loss"] = zero
                metrics["dft_weight_mean"] = zero
        return self._loss_output(
            loss,
            metrics,
            forward.aux_loss,
            forward.router_stats,
            normalizer=normalizer,
        )


@StrategyFactory.register("asft")
class ASFTStrategy(DFTStrategy):
    """Anchored Supervised Fine-Tuning (ASFT): DFT + KL anchoring to ``ref_model``.

    Minimizes ``L_DFT(theta) + kl_coef * D_KL(pi_ref || pi_theta)`` (forward KL
    by default, or reverse KL ``D_KL(pi_theta || pi_ref)``) over valid response
    tokens.  With ``loss_backend="cuda_linear_ce"``, both policy and reference
    heads are projected in ``loss_chunk_size`` token chunks under activation
    checkpointing so full ``[B, S, V]`` logit tensors are never materialized.
    """

    # Reference model is not ring-attention sharded under CP; keep SEQUENCE so
    # TrainContextBuilder._validate_cp rejects cp_size > 1 explicitly while
    # compute_loss_output still reports token normalizer for grad accumulation.
    loss_reduction = LossReduction.SEQUENCE

    def __init__(
        self,
        model: Union[nn.Module, Callable[..., Dict[str, Tensor]]],
        device: str,
        ref_model: nn.Module,
        kl_coef: float = 0.05,
        kl_type: str = "forward",
        label_smoothing: float = 0.0,
        loss_backend: str = "torch",
        loss_chunk_size: int = 512,
        **kwargs,
    ):
        super().__init__(
            model,
            device,
            label_smoothing=label_smoothing,
            loss_backend=loss_backend,
            loss_chunk_size=loss_chunk_size,
            **kwargs,
        )
        if ref_model is None:
            raise ValueError("ASFTStrategy requires a frozen ref_model")
        if (
            isinstance(kl_coef, bool)
            or not isinstance(kl_coef, (int, float))
            or not math.isfinite(kl_coef)
            or kl_coef < 0.0
        ):
            raise ValueError(
                f"kl_coef must be a finite non-negative number, got {kl_coef}"
            )
        if kl_type not in _VALID_KL_TYPES:
            raise ValueError(
                f"kl_type must be one of {_VALID_KL_TYPES}, got {kl_type!r}"
            )
        self.ref_model = ref_model
        self.kl_coef = float(kl_coef)
        self.kl_type = kl_type

    def stateful_components(self) -> Dict[str, Any]:
        return {"reference_model": self.ref_model} if self.ref_model is not None else {}

    def _compute_asft_from_logits(
        self,
        valid_logits: Tensor,
        valid_ref_logits: Tensor,
        valid_targets: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        n_valid = valid_targets.shape[0]
        dft_parts = []
        kl_parts = []
        ce_parts = []
        weight_parts = []
        compute_kl_grad = self.kl_coef > 0.0
        for start in range(0, n_valid, self.loss_chunk_size):
            end = min(start + self.loss_chunk_size, n_valid)
            d_sum, k_sum, c_sum, w_sum = _asft_chunk_sums(
                valid_logits[start:end],
                valid_ref_logits[start:end],
                valid_targets[start:end],
                self.kl_type,
                compute_kl_grad=compute_kl_grad,
            )
            dft_parts.append(d_sum)
            kl_parts.append(k_sum)
            ce_parts.append(c_sum)
            weight_parts.append(w_sum)
        return (
            torch.stack(dft_parts).sum(),
            torch.stack(kl_parts).sum(),
            torch.stack(ce_parts).sum(),
            torch.stack(weight_parts).sum(),
        )

    def _compute_asft_from_hidden(
        self,
        valid_hidden: Tensor,
        valid_ref_hidden: Tensor,
        valid_targets: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        ref_weight: Tensor,
        ref_bias: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        n_valid = valid_targets.shape[0]
        compute_kl_grad = self.kl_coef > 0.0
        kl_type = self.kl_type

        def chunk_fn(
            chunk_h: Tensor,
            chunk_ref_h: Tensor,
            chunk_t: Tensor,
            w: Tensor,
            b: Optional[Tensor],
        ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
            policy_logits = _project_hidden_chunk(self.model, chunk_h, w, b)
            with torch.no_grad():
                ref_logits = _project_hidden_chunk(
                    self.ref_model, chunk_ref_h, ref_weight, ref_bias
                )
            return _asft_chunk_sums(
                policy_logits,
                ref_logits,
                chunk_t,
                kl_type,
                compute_kl_grad=compute_kl_grad,
            )

        dft_parts = []
        kl_parts = []
        ce_parts = []
        weight_parts = []
        for start in range(0, n_valid, self.loss_chunk_size):
            end = min(start + self.loss_chunk_size, n_valid)
            d_sum, k_sum, c_sum, w_sum = torch_checkpoint(
                chunk_fn,
                valid_hidden[start:end],
                valid_ref_hidden[start:end],
                valid_targets[start:end],
                weight,
                bias,
                use_reentrant=False,
            )
            dft_parts.append(d_sum)
            kl_parts.append(k_sum)
            ce_parts.append(c_sum)
            weight_parts.append(w_sum)
        return (
            torch.stack(dft_parts).sum(),
            torch.stack(kl_parts).sum(),
            torch.stack(ce_parts).sum(),
            torch.stack(weight_parts).sum(),
        )

    def compute_loss_output(self, batch: Dict[str, Tensor]) -> LossOutput:
        batch = self.prepare_batch(batch)
        position_ids = batch["position_ids"]
        targets = batch["target_ids"].masked_fill(~batch["loss_mask"], -100)
        flat_targets = targets.flatten()
        valid = flat_targets != -100
        token_count = valid.sum().to(dtype=torch.float32)

        model_kwargs = {
            "input_ids": batch["input_ids"],
            "position_ids": position_ids,
            **self._packed_attention_kwargs(position_ids),
        }

        if self.loss_backend == "cuda_linear_ce":
            outputs = self.model(
                **model_kwargs, skip_lm_head=True, return_lm_head_weight=True
            )
            hidden = outputs["hidden_states"]
            if targets.shape != hidden.shape[:-1]:
                raise ValueError("targets must match the training token shape")
            if not bool(valid.any()):
                zero = hidden.sum() * 0.0
                return self._loss_output(
                    zero,
                    {
                        "task_loss": zero.detach(),
                        "dft_loss": zero.detach(),
                        "kl_loss": zero.detach(),
                        "ce_loss": zero.detach(),
                        "dft_weight_mean": zero.detach(),
                    },
                    outputs.get("aux_loss"),
                    outputs.get("router_stats"),
                    normalizer=0.0,
                )
            with torch.no_grad():
                ref_outputs = self.ref_model(
                    **model_kwargs, skip_lm_head=True, return_lm_head_weight=True
                )
            dft_sum, kl_sum, ce_sum, weight_sum = self._compute_asft_from_hidden(
                hidden.flatten(0, 1)[valid],
                ref_outputs["hidden_states"].flatten(0, 1)[valid],
                flat_targets[valid],
                outputs["lm_head_weight"],
                outputs.get("lm_head_bias"),
                ref_outputs["lm_head_weight"],
                ref_outputs.get("lm_head_bias"),
            )
        else:
            outputs = self.model(**model_kwargs)
            logits = outputs["logits"]
            if not bool(valid.any()):
                zero = logits.sum() * 0.0
                return self._loss_output(
                    zero,
                    {
                        "task_loss": zero.detach(),
                        "dft_loss": zero.detach(),
                        "kl_loss": zero.detach(),
                        "ce_loss": zero.detach(),
                        "dft_weight_mean": zero.detach(),
                    },
                    outputs.get("aux_loss"),
                    outputs.get("router_stats"),
                    normalizer=0.0,
                )
            with torch.no_grad():
                ref_outputs = self.ref_model(**model_kwargs)
            dft_sum, kl_sum, ce_sum, weight_sum = self._compute_asft_from_logits(
                logits.flatten(0, 1)[valid],
                ref_outputs["logits"].flatten(0, 1)[valid],
                flat_targets[valid],
            )

        denom = token_count.clamp(min=1.0)
        dft_loss = dft_sum / denom
        kl_loss = kl_sum / denom
        task_loss = (
            dft_loss + self.kl_coef * kl_loss if self.kl_coef > 0.0 else dft_loss
        )
        metrics: Dict[str, Tensor] = {
            "task_loss": task_loss.detach(),
            "dft_loss": dft_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "ce_loss": ce_sum.detach() / denom,
            "dft_weight_mean": weight_sum.detach() / denom,
        }
        return self._loss_output(
            task_loss,
            metrics,
            outputs.get("aux_loss"),
            outputs.get("router_stats"),
            normalizer=float(token_count.item()),
        )


__all__ = ["DFTStrategy", "ASFTStrategy"]
