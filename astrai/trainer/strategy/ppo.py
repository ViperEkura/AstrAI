"""Proximal policy optimization objective with critic and GAE."""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from astrai.parallel.executor.gradients import clip_model_gradients
from astrai.trainer.rollout import RolloutResult
from astrai.trainer.strategy.base import BaseStrategy
from astrai.trainer.strategy.factory import StrategyCapabilities, StrategyFactory
from astrai.trainer.strategy.ops import (
    LossOutput,
    _truncation_metric,
    _validate_behavior_logprobs,
    clipped_policy_objective,
    compute_gae,
    prepare_rollout_batch,
    reduce_masked_loss,
    rollout_result_to_batch,
    rollout_token_logprobs,
    rollout_token_values,
)


@StrategyFactory.register(
    "online_ppo",
    capabilities=StrategyCapabilities(online=True, reference_model=True, critic=True),
)
class PPOStrategy(BaseStrategy):
    """Proximal Policy Optimization with token-level GAE and a learned critic."""

    def __init__(
        self,
        model: nn.Module,
        device: str,
        critic: nn.Module,
        critic_optimizer: Optional[Optimizer] = None,
        ref_model: Optional[nn.Module] = None,
        clip_eps: float = 0.2,
        kl_coef: float = 0.01,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        vf_coef: float = 0.5,
        max_grad_norm: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(model, device, **kwargs)
        self.critic = critic
        self.critic_optimizer = critic_optimizer
        self.ref_model = ref_model
        self.clip_eps = clip_eps
        self.kl_coef = kl_coef
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

    def after_update(self) -> None:
        """Update the critic outside the actor's policy-version lock."""
        if self.critic_optimizer is not None:
            if self.max_grad_norm is not None:
                clip_model_gradients(self.critic, self.max_grad_norm)
            self.critic_optimizer.step()
            self.critic_optimizer.zero_grad()

    @torch.no_grad()
    def _compute_advantages(
        self,
        prompts: Tensor,
        prompt_mask: Tensor,
        responses: Tensor,
        response_masks: Tensor,
        rewards: Tensor,
        behavior_logprobs: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """GAE advantages/returns pinned to rollout-time critic values."""
        prompts, prompt_mask, responses, response_masks, rewards, behavior_logprobs = (
            t.to(self.device)
            for t in (
                prompts,
                prompt_mask,
                responses,
                response_masks,
                rewards,
                behavior_logprobs,
            )
        )
        values = rollout_token_values(
            self.critic, prompts, prompt_mask, responses, response_masks
        )

        token_rewards = torch.zeros_like(values)
        terminal = (response_masks.long().sum(dim=-1) - 1).clamp(min=0)
        token_rewards.view(-1, values.size(-1)).scatter_(
            1, terminal.reshape(-1, 1), rewards.reshape(-1, 1).to(values.dtype)
        )

        if self.ref_model is not None and self.kl_coef > 0:
            ref_logprobs = rollout_token_logprobs(
                self.ref_model,
                prompts,
                prompt_mask,
                responses,
                response_masks,
                temperature=self.rollout_temperature,
            )["logprobs"]
            kl_penalty = behavior_logprobs.float() - ref_logprobs
            token_rewards = (
                token_rewards
                - self.kl_coef * kl_penalty * response_masks.to(values.dtype)
            )

        return compute_gae(
            token_rewards, values, response_masks, self.gamma, self.gae_lambda
        )

    def prepare_from_rollout(self, result: RolloutResult) -> Dict[str, Tensor]:
        _validate_behavior_logprobs(result.logprobs_old, result.responses)
        if result.advantages is None or result.returns is None:
            result.advantages, result.returns = self._compute_advantages(
                result.prompts,
                result.prompt_mask,
                result.responses,
                result.response_mask,
                result.rewards,
                result.logprobs_old,
            )
        return rollout_result_to_batch(
            result, advantages=result.advantages, returns=result.returns
        )

    def stateful_components(self) -> Dict[str, Any]:
        components: Dict[str, Any] = {}
        if self.critic is not None:
            components["value_model"] = self.critic
        if self.critic_optimizer is not None:
            components["value_optimizer"] = self.critic_optimizer
        if self.ref_model is not None:
            components["reference_model"] = self.ref_model
        return components

    def supports_online(self) -> bool:
        return True

    def compute_loss_output(self, batch: Dict[str, Tensor]) -> LossOutput:
        batch, prompts, prompt_mask, responses, masks, behavior_logprobs = (
            prepare_rollout_batch(
                batch,
                self.device,
                require_logprobs_old=True,
                missing_msg="PPO batches must provide logprobs_old captured at rollout",
            )
        )
        advantages = batch.get("advantages")
        returns = batch.get("returns")
        if advantages is None or returns is None:
            advantages, returns = self._compute_advantages(
                prompts,
                prompt_mask,
                responses,
                masks,
                batch["rewards"],
                behavior_logprobs,
            )

        policy_output = rollout_token_logprobs(
            self.model,
            prompts,
            prompt_mask,
            responses,
            masks,
            grad_chunked=self.gradient_chunked_logprobs,
            temperature=self.rollout_temperature,
        )
        values = rollout_token_values(
            self.critic, prompts, prompt_mask, responses, masks
        )
        token_masks = masks.float()

        per_token_policy_loss, ratio_metrics = clipped_policy_objective(
            policy_output["logprobs"],
            behavior_logprobs,
            advantages,
            token_masks,
            self.clip_eps,
            self.clip_eps,
        )
        policy_loss = reduce_masked_loss(per_token_policy_loss, token_masks)
        value_loss = reduce_masked_loss((values - returns) ** 2, token_masks)
        task_loss = policy_loss + self.vf_coef * value_loss

        token_count = token_masks.sum().clamp(min=1.0)

        def masked_variance(x: Tensor) -> Tensor:
            mean = (x * token_masks).sum() / token_count
            return ((x - mean) ** 2 * token_masks).sum() / token_count

        with torch.no_grad():
            explained_variance = 1.0 - masked_variance(
                values - returns
            ) / masked_variance(returns).clamp(min=1e-8)

        return self._loss_output(
            task_loss,
            {
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "explained_variance": explained_variance,
                **ratio_metrics,
                **_truncation_metric(batch.get("finish_reasons") or []),
            },
            policy_output["aux_loss"],
            policy_output.get("router_stats"),
            normalizer=float(token_masks.sum().item()),
        )
