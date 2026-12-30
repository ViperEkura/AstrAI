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
from astrai.model.components.linear import LinearCrossEntropyHead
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


class _ChunkedASFTFunction(torch.autograd.Function):
    """Single-pass chunked ASFT head projection with analytical gradients.

    Computes ``L_ASFT = sum_t [-sg(q_y) * log q_y + kl_coef * D_KL]`` over
    ``[N, V]`` logits in ``chunk_size`` slices without materializing the full
    logit tensor and without recomputing policy/ref projections in backward.
    Designed to run inside a single ``LinearCrossEntropyHead`` forward so FSDP2
    unshards ``lm_head.weight`` exactly once per microbatch regardless of
    per-rank supervised token counts.
    """

    @staticmethod
    def forward(
        ctx,
        valid_hidden: Tensor,
        valid_ref_hidden: Tensor,
        valid_targets: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        ref_weight: Tensor,
        ref_bias: Optional[Tensor],
        kl_coef: float,
        kl_type: str,
        chunk_size: int,
        compute_grad: bool,
        compute_dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        device = valid_hidden.device
        n_valid = int(valid_targets.shape[0])

        need_h = compute_grad and valid_hidden.requires_grad
        need_w = compute_grad and weight.requires_grad
        need_b = compute_grad and (bias is not None) and bias.requires_grad

        grad_hidden = torch.empty_like(valid_hidden) if need_h else None
        grad_weight = (
            torch.zeros(weight.shape, dtype=compute_dtype, device=device)
            if need_w
            else None
        )
        grad_bias = (
            torch.zeros(bias.shape, dtype=torch.float32, device=device)
            if need_b
            else None
        )

        dft_total = torch.zeros((), dtype=torch.float32, device=device)
        kl_total = torch.zeros((), dtype=torch.float32, device=device)
        ce_total = torch.zeros((), dtype=torch.float32, device=device)
        weight_total = torch.zeros((), dtype=torch.float32, device=device)

        if n_valid > 0:
            w_c = weight.to(compute_dtype)
            b_c = bias.to(compute_dtype) if bias is not None else None
            ref_w_c = ref_weight.to(compute_dtype)
            ref_b_c = ref_bias.to(compute_dtype) if ref_bias is not None else None

            for start in range(0, n_valid, chunk_size):
                end = min(start + chunk_size, n_valid)
                h_c = valid_hidden[start:end].to(compute_dtype)
                ref_h_c = valid_ref_hidden[start:end].to(compute_dtype)
                t_c = valid_targets[start:end]
                target_idx = t_c.unsqueeze(-1)

                policy_logits = F.linear(h_c, w_c, b_c).float()
                log_q = F.log_softmax(policy_logits, dim=-1)
                del policy_logits
                q = log_q.exp()

                target_log_q = log_q.gather(-1, target_idx).squeeze(-1)
                target_q = q.gather(-1, target_idx).squeeze(-1)
                ce = -target_log_q
                dft_total.add_((target_q * ce).sum())
                ce_total.add_(ce.sum())
                weight_total.add_(target_q.sum())

                ref_logits = F.linear(ref_h_c, ref_w_c, ref_b_c).float()
                log_p = F.log_softmax(ref_logits, dim=-1)
                del ref_logits

                if kl_type == "forward":
                    p = log_p.exp()
                    kl = (p * (log_p - log_q)).sum(dim=-1)
                    kl_total.add_(kl.sum())
                    if need_h or need_w or need_b:
                        g_z = q
                        g_z.mul_(target_q.unsqueeze(-1) + kl_coef)
                        if kl_coef > 0.0:
                            g_z.sub_(p, alpha=kl_coef)
                        g_z.scatter_add_(-1, target_idx, -target_q.unsqueeze(-1))
                else:
                    delta = log_q - log_p
                    kl = (q * delta).sum(dim=-1)
                    kl_total.add_(kl.sum())
                    if need_h or need_w or need_b:
                        g_z = q
                        if kl_coef > 0.0:
                            delta.sub_(kl.unsqueeze(-1))
                            delta.mul_(kl_coef)
                            delta.add_(target_q.unsqueeze(-1))
                            g_z.mul_(delta)
                        else:
                            g_z.mul_(target_q.unsqueeze(-1))
                        g_z.scatter_add_(-1, target_idx, -target_q.unsqueeze(-1))

                if need_h or need_w or need_b:
                    if need_b:
                        assert grad_bias is not None
                        grad_bias.add_(g_z.sum(dim=0))
                    g_z_c = g_z.to(compute_dtype)
                    if need_h:
                        assert grad_hidden is not None
                        grad_hidden[start:end] = (g_z_c @ w_c).to(valid_hidden.dtype)
                    if need_w:
                        assert grad_weight is not None
                        grad_weight.addmm_(g_z_c.t(), h_c)

        task_sum = (
            dft_total + kl_coef * kl_total if kl_coef > 0.0 else dft_total.clone()
        )
        grad_weight_out = (
            grad_weight.to(weight.dtype) if grad_weight is not None else None
        )
        grad_bias_out = (
            grad_bias.to(bias.dtype)
            if (grad_bias is not None and bias is not None)
            else None
        )
        ctx.save_for_backward(
            grad_hidden if grad_hidden is not None else torch.empty(0, device=device),
            grad_weight_out
            if grad_weight_out is not None
            else torch.empty(0, device=device),
            grad_bias_out
            if grad_bias_out is not None
            else torch.empty(0, device=device),
        )
        ctx.need_h = need_h
        ctx.need_w = need_w
        ctx.need_b = need_b
        ctx.mark_non_differentiable(dft_total, kl_total, ce_total, weight_total)
        return task_sum, dft_total, kl_total, ce_total, weight_total

    @staticmethod
    def backward(ctx, grad_task_sum, _g_dft, _g_kl, _g_ce, _g_w):
        grad_hidden, grad_weight, grad_bias = ctx.saved_tensors
        gh = grad_hidden * grad_task_sum.to(grad_hidden.dtype) if ctx.need_h else None
        gw = grad_weight * grad_task_sum.to(grad_weight.dtype) if ctx.need_w else None
        gb = grad_bias * grad_task_sum.to(grad_bias.dtype) if ctx.need_b else None
        return gh, None, None, gw, gb, None, None, None, None, None, None, None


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

    def _chunked_dft_from_plain_hidden(
        self,
        valid_hidden: Tensor,
        valid_targets: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if valid_targets.shape[0] == 0:
            zero = valid_hidden.sum() * 0.0 + weight.sum() * 0.0
            return zero, zero.detach(), zero.detach()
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
            logits = F.linear(chunk_h, w, b).float()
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

    def _chunked_dft_from_hidden(
        self,
        valid_hidden: Tensor,
        valid_targets: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if isinstance(weight, DTensor):
            head = unwrap_model(self.model, strip_ddp=True)
            if isinstance(head.lm_head, LinearCrossEntropyHead):
                return head.lm_head(
                    valid_hidden,
                    loss_fn=lambda x, w, b: self._chunked_dft_from_plain_hidden(
                        x, valid_targets, w, b
                    ),
                )
            if valid_targets.shape[0] == 0:
                zero = valid_hidden.sum() * 0.0
                return zero, zero.detach(), zero.detach()
            logits = head.lm_head(valid_hidden).float()
            picked = logits.gather(-1, valid_targets.unsqueeze(-1)).squeeze(-1)
            return _dft_stats_from_logprobs(picked - torch.logsumexp(logits, dim=-1))
        return self._chunked_dft_from_plain_hidden(
            valid_hidden, valid_targets, weight, bias
        )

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
        if not bool(valid.any()) and not isinstance(weight, DTensor):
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

    def _compute_asft_from_plain_hidden(
        self,
        valid_hidden: Tensor,
        valid_ref_hidden: Tensor,
        valid_targets: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        ref_weight: Tensor,
        ref_bias: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (valid_hidden.is_cuda and torch.is_autocast_enabled("cuda"))
            else weight.dtype
        )
        return _ChunkedASFTFunction.apply(
            valid_hidden,
            valid_ref_hidden,
            valid_targets,
            weight,
            bias,
            ref_weight,
            ref_bias,
            self.kl_coef,
            self.kl_type,
            self.loss_chunk_size,
            torch.is_grad_enabled(),
            compute_dtype,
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
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if isinstance(weight, DTensor):
            head = unwrap_model(self.model, strip_ddp=True)
            if isinstance(head.lm_head, LinearCrossEntropyHead):
                return head.lm_head(
                    valid_hidden,
                    loss_fn=lambda x, w, b: self._compute_asft_from_plain_hidden(
                        x,
                        valid_ref_hidden,
                        valid_targets,
                        w,
                        b,
                        ref_weight,
                        ref_bias,
                    ),
                )
            policy_logits = head.lm_head(valid_hidden)
            if valid_targets.shape[0] == 0:
                zero = policy_logits.sum() * 0.0
                return (
                    zero,
                    zero.detach(),
                    zero.detach(),
                    zero.detach(),
                    zero.detach(),
                )
            with torch.no_grad():
                ref_logits = F.linear(valid_ref_hidden, ref_weight, ref_bias)
            dft_sum, kl_sum, ce_sum, weight_sum = self._compute_asft_from_logits(
                policy_logits, ref_logits, valid_targets
            )
            task_sum = (
                dft_sum + self.kl_coef * kl_sum if self.kl_coef > 0.0 else dft_sum
            )
            return task_sum, dft_sum, kl_sum, ce_sum, weight_sum
        return self._compute_asft_from_plain_hidden(
            valid_hidden,
            valid_ref_hidden,
            valid_targets,
            weight,
            bias,
            ref_weight,
            ref_bias,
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
            weight = outputs["lm_head_weight"]
            has_valid = bool(valid.any())
            if not has_valid and not isinstance(weight, DTensor):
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
            if has_valid:
                with torch.no_grad():
                    ref_outputs = self.ref_model(
                        **model_kwargs, skip_lm_head=True, return_lm_head_weight=True
                    )
                valid_ref_hidden = ref_outputs["hidden_states"].flatten(0, 1)[valid]
                ref_weight = ref_outputs["lm_head_weight"]
                ref_bias = ref_outputs.get("lm_head_bias")
            else:
                valid_ref_hidden = torch.empty(
                    (0, hidden.shape[-1]), dtype=hidden.dtype, device=hidden.device
                )
                ref_head = unwrap_model(self.ref_model, strip_ddp=True).lm_head
                ref_weight = ref_head.weight
                ref_bias = ref_head.bias
            task_sum, dft_sum, kl_sum, ce_sum, weight_sum = (
                self._compute_asft_from_hidden(
                    hidden.flatten(0, 1)[valid],
                    valid_ref_hidden,
                    flat_targets[valid],
                    weight,
                    outputs.get("lm_head_bias"),
                    ref_weight,
                    ref_bias,
                )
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
            task_sum = (
                dft_sum + self.kl_coef * kl_sum if self.kl_coef > 0.0 else dft_sum
            )

        denom = token_count.clamp(min=1.0)
        dft_loss = dft_sum / denom
        kl_loss = kl_sum / denom
        task_loss = task_sum / denom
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
