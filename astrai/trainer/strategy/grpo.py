"""Group relative policy optimization objective."""

import math
from numbers import Real
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from astrai.parallel.executor import broadcast_state_dict
from astrai.trainer.rollout import RolloutResult, slice_batch
from astrai.trainer.strategy.base import BaseStrategy
from astrai.trainer.strategy.factory import StrategyCapabilities, StrategyFactory
from astrai.trainer.strategy.ops import (
    LossOutput,
    _truncation_metric,
    cispo_policy_objective,
    clipped_policy_objective,
    gspo_policy_objective,
    prepare_rollout_batch,
    reduce_masked_loss,
    rollout_result_to_batch,
    rollout_token_logprobs,
)

_POLICY_OBJECTIVES = {
    "ppo": clipped_policy_objective,
    "gspo": gspo_policy_objective,
    "cispo": cispo_policy_objective,
}


def _validate_real(value: float, name: str, *, upper_lt_one: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (upper_lt_one and value >= 1):
        if upper_lt_one:
            raise ValueError(f"{name} must be finite and in [0, 1)")
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _validate_overlong_window(
    max_len: Optional[int], buffer_len: int
) -> Tuple[Optional[int], int]:
    if max_len is None:
        if buffer_len != 0:
            raise ValueError("overlong_buffer_len requires overlong_max_len to be set")
        return None, 0
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("overlong_max_len must be a positive integer or None")
    if (
        isinstance(buffer_len, bool)
        or not isinstance(buffer_len, int)
        or buffer_len <= 0
        or buffer_len > max_len
    ):
        raise ValueError(
            "overlong_buffer_len must be a positive integer no greater "
            "than overlong_max_len"
        )
    return max_len, buffer_len


@StrategyFactory.register(
    "grpo",
    capabilities=StrategyCapabilities(
        reference_model=True, old_model=True, initialize_old_model=True
    ),
)
class GRPOStrategy(BaseStrategy):
    """Group Relative Policy Optimization strategy with token-level PPO clipping."""

    def __init__(
        self,
        model: nn.Module,
        device: str,
        old_model: Optional[nn.Module],
        ref_model: nn.Module,
        clip_eps: float = 0.2,
        clip_eps_low: Optional[float] = None,
        clip_eps_high: Optional[float] = None,
        kl_coef: float = 0.01,
        group_size: int = 4,
        loss_aggregation: str = "token",
        loss_norm_tokens: Optional[int] = None,
        norm_adv_by_std: bool = True,
        policy_loss_type: str = "ppo",
        overlong_max_len: Optional[int] = None,
        overlong_buffer_len: int = 0,
        overlong_penalty_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__(model, device, **kwargs)
        self.old_model = old_model
        self.ref_model = ref_model
        self.clip_eps = _validate_real(clip_eps, "clip_eps", upper_lt_one=True)
        self.clip_eps_low = _validate_real(
            self.clip_eps if clip_eps_low is None else clip_eps_low,
            "clip_eps_low",
            upper_lt_one=True,
        )
        self.clip_eps_high = _validate_real(
            self.clip_eps if clip_eps_high is None else clip_eps_high,
            "clip_eps_high",
        )
        if self.clip_eps_high < self.clip_eps_low:
            raise ValueError(
                "clip_eps_high must be greater than or equal to clip_eps_low"
            )
        if loss_aggregation not in {"token", "sequence", "dr_grpo"}:
            raise ValueError(
                "loss_aggregation must be 'token', 'sequence', or 'dr_grpo'"
            )
        if loss_aggregation == "dr_grpo":
            if (
                loss_norm_tokens is None
                or isinstance(loss_norm_tokens, bool)
                or not isinstance(loss_norm_tokens, int)
                or loss_norm_tokens <= 0
            ):
                raise ValueError(
                    "loss_norm_tokens must be a positive integer when "
                    "loss_aggregation='dr_grpo'"
                )
        elif loss_norm_tokens is not None and (
            isinstance(loss_norm_tokens, bool)
            or not isinstance(loss_norm_tokens, int)
            or loss_norm_tokens <= 0
        ):
            raise ValueError("loss_norm_tokens must be a positive integer or None")
        if not isinstance(norm_adv_by_std, bool):
            raise TypeError("norm_adv_by_std must be a bool")
        if policy_loss_type not in _POLICY_OBJECTIVES:
            raise ValueError(
                f"policy_loss_type must be one of {sorted(_POLICY_OBJECTIVES)}"
            )
        self.loss_aggregation = loss_aggregation
        self.loss_norm_tokens = loss_norm_tokens
        self.norm_adv_by_std = norm_adv_by_std
        self.policy_loss_type = policy_loss_type
        self.overlong_max_len, self.overlong_buffer_len = _validate_overlong_window(
            overlong_max_len, overlong_buffer_len
        )
        self.overlong_penalty_scale = _validate_real(
            overlong_penalty_scale, "overlong_penalty_scale"
        )
        self.kl_coef = kl_coef
        self.group_size = group_size

    def _shape_overlong_rewards(
        self, rewards: Tensor, token_masks: Tensor
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if self.overlong_max_len is None:
            return rewards, None
        lengths = token_masks.sum(dim=-1)
        penalty_start = self.overlong_max_len - self.overlong_buffer_len
        penalty = ((penalty_start - lengths) / self.overlong_buffer_len).clamp(
            min=-1.0, max=0.0
        )
        return rewards + self.overlong_penalty_scale * penalty, penalty

    def sync_old_model(self):
        """Copy current policy weights to old model."""
        if self.old_model is None:
            raise RuntimeError("Cannot sync an unconfigured old policy model")
        state_dict = self.executor.model_state_dict(self.model)
        if self.executor.use_distributed:
            state_dict = broadcast_state_dict(state_dict)
        if state_dict is not None:
            self.old_model.load_state_dict(state_dict)

    def after_update(self) -> None:
        """Refresh the offline behaviour policy after the actor update."""
        if self.old_model is not None:
            self.sync_old_model()

    def compute_loss_output(self, batch: Dict[str, Tensor]) -> LossOutput:
        batch, prompts, prompt_mask, responses, masks, behavior_logprobs = (
            prepare_rollout_batch(
                batch,
                self.device,
                require_logprobs_old=self.old_model is None,
                missing_msg="GRPO batches must provide logprobs_old when no old_model is configured",
            )
        )
        inputs = prompts, prompt_mask, responses, masks
        policy_output = rollout_token_logprobs(
            self.model,
            *inputs,
            grad_chunked=self.gradient_chunked_logprobs,
            temperature=self.rollout_temperature,
        )
        policy_logprobs = policy_output["logprobs"]
        with torch.no_grad():
            old_logprobs = (
                rollout_token_logprobs(
                    self.old_model, *inputs, temperature=self.rollout_temperature
                )["logprobs"]
                if behavior_logprobs is None
                else behavior_logprobs
            )
            ref_logprobs = rollout_token_logprobs(
                self.ref_model, *inputs, temperature=self.rollout_temperature
            )["logprobs"]

        eps = 1e-8
        token_masks = masks.float()
        rewards, overlong_penalty = self._shape_overlong_rewards(
            batch["rewards"], token_masks
        )
        mean = rewards.mean(dim=-1, keepdim=True)
        std = rewards.std(dim=-1, keepdim=True, unbiased=False)
        centered = rewards - mean
        advantages = (
            (centered / (std + eps)) if self.norm_adv_by_std else centered
        ).unsqueeze(-1)

        objective_fn = _POLICY_OBJECTIVES[self.policy_loss_type]
        per_token_policy_loss, ratio_metrics = objective_fn(
            policy_logprobs,
            old_logprobs,
            advantages,
            token_masks,
            self.clip_eps_low,
            self.clip_eps_high,
        )
        policy_loss = self._reduce_token_loss(per_token_policy_loss, token_masks)

        r = torch.exp(ref_logprobs - policy_logprobs)
        kl_per_token = r - torch.log(r + eps) - 1.0
        kl_penalty = self.kl_coef * self._reduce_token_loss(kl_per_token, token_masks)

        metrics = {
            "policy_loss": policy_loss,
            "kl_loss": kl_penalty,
            "zero_var_group_ratio": (std.squeeze(-1) <= 1e-6).float().mean(),
            **ratio_metrics,
            **_truncation_metric(batch.get("finish_reasons") or []),
        }
        if overlong_penalty is not None:
            metrics["overlong_penalty_mean"] = overlong_penalty.mean()
            metrics["overlong_fraction"] = (overlong_penalty < 0).float().mean()
        return self._loss_output(
            policy_loss + kl_penalty,
            metrics,
            policy_output["aux_loss"],
            policy_output.get("router_stats"),
            normalizer=float(self._response_count(masks)),
        )

    def supports_online(self) -> bool:
        return True

    def microbatch_chunks(
        self, batch: Dict[str, Tensor], microbatch_prompts: Optional[int] = None
    ) -> list[Tuple[Dict[str, Tensor], float]]:
        if microbatch_prompts is None:
            return [(batch, 1.0)]
        total = batch["prompts"].shape[0]
        denominator = self._response_count(batch["masks"])
        if denominator == 0:
            raise RuntimeError("async GRPO round has no valid response tokens")
        chunks: list[Tuple[Dict[str, Tensor], float]] = []
        for begin in range(0, total, microbatch_prompts):
            chunk = slice_batch(
                batch, list(range(begin, min(begin + microbatch_prompts, total))), total
            )
            count = self._response_count(chunk["masks"])
            if count == 0:
                continue
            chunks.append((chunk, count / denominator))
        return chunks

    def loss_outputs(
        self, batch: Dict[str, Tensor], microbatch_prompts: Optional[int] = None
    ) -> Iterator[LossOutput]:
        if microbatch_prompts is None:
            yield self.compute_loss_output(batch)
            return
        for chunk, weight in self.microbatch_chunks(batch, microbatch_prompts):
            output = self.compute_loss_output(chunk)
            yield {
                "loss": output["loss"] * weight,
                "metrics": {
                    name: float(value.detach() if isinstance(value, Tensor) else value)
                    * weight
                    for name, value in output["metrics"].items()
                },
            }

    def _reduce_token_loss(self, loss: Tensor, mask: Tensor) -> Tensor:
        return reduce_masked_loss(
            loss,
            mask,
            self.loss_aggregation,
            norm_constant=self.loss_norm_tokens,
        )

    def _response_count(self, masks: Tensor) -> int:
        if self.loss_aggregation in {"sequence", "dr_grpo"}:
            return int(masks.any(dim=-1).sum().item())
        return int(masks.sum().item())

    def prepare_from_rollout(self, result: RolloutResult) -> Dict[str, Tensor]:
        return rollout_result_to_batch(result)


# Online GRPO uses the same objective with a rollout runner.
StrategyFactory.register(
    "online_grpo",
    capabilities=StrategyCapabilities(
        online=True,
        reference_model=True,
        old_model=True,
        async_round=True,
        min_group_size=2,
    ),
)(GRPOStrategy)
