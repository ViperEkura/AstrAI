"""Score and evaluate online training rollouts."""

import math
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Tuple

import torch

from astrai.trainer.rollout.generator import RolloutGenerator
from astrai.trainer.rollout.reward import score_rollout_rewards
from astrai.trainer.rollout.types import (
    BaseRewardModel,
    RawRollout,
    RolloutResult,
    RolloutVersionError,
    SamplingParams,
    T,
    slice_batch,
)

if TYPE_CHECKING:
    from astrai.trainer.rollout.async_round import AsyncRoundCoordinator


class RolloutRunner:
    """Produces scored :class:`RolloutResult` batches for online RL training."""

    def __init__(
        self,
        generator: Optional[RolloutGenerator] = None,
        reward_model: Optional[BaseRewardModel] = None,
        max_policy_lag: int = 0,
        coordinator: Optional["AsyncRoundCoordinator"] = None,
        dynamic_sampling: bool = False,
        dynamic_sampling_max_retries: int = 3,
        dynamic_sampling_min_std: float = 1e-6,
    ):
        if (coordinator is None) == (generator is None or reward_model is None) or (
            coordinator is not None
            and (generator is not None or reward_model is not None)
        ):
            raise ValueError("provide either generator and reward_model or coordinator")
        if max_policy_lag < 0:
            raise ValueError("max_policy_lag must be non-negative")
        if (
            isinstance(dynamic_sampling_max_retries, bool)
            or not isinstance(dynamic_sampling_max_retries, int)
            or dynamic_sampling_max_retries <= 0
        ):
            raise ValueError("dynamic_sampling_max_retries must be a positive integer")
        if dynamic_sampling_min_std < 0:
            raise ValueError("dynamic_sampling_min_std must be non-negative")

        self.coordinator = coordinator
        self.generator = generator
        self.reward_model = reward_model
        self.max_policy_lag = max_policy_lag
        self.dynamic_sampling = bool(dynamic_sampling)
        self.dynamic_sampling_max_retries = dynamic_sampling_max_retries
        self.dynamic_sampling_min_std = float(dynamic_sampling_min_std)

    @property
    def policy_version(self) -> int:
        owner = self.coordinator if self.coordinator is not None else self.generator
        return owner.policy_version

    def apply_weight_update(
        self, policy_version: Optional[int], update: Callable[[int], T]
    ) -> T:
        owner = self.coordinator if self.coordinator is not None else self.generator
        return owner.apply_weight_update(policy_version, update)

    def iter_rounds(
        self, batches, stop_requested: Callable[[], bool]
    ) -> Iterator[RolloutResult]:
        if self.coordinator is None:
            raise RuntimeError("iter_rounds requires an async rollout coordinator")
        return self.coordinator.iter_rounds(batches, stop_requested)

    def close(self) -> None:
        if self.coordinator is not None:
            self.coordinator.close()

    def _score(self, raw: RawRollout) -> RolloutResult:
        rewards = score_rollout_rewards(self.reward_model, raw)
        return RolloutResult.from_raw(raw, rewards.to(device=raw.prompts.device))

    def _validate_policy_version(self, result: RawRollout) -> None:
        version = result.policy_version
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise RolloutVersionError(f"rollout has invalid policy version {version!r}")
        live = self.policy_version
        if version > live:
            raise RolloutVersionError(
                f"rollout has future policy version {version}; live policy version is {live}"
            )
        lag = live - version
        if lag > self.max_policy_lag:
            raise RolloutVersionError(
                f"rollout policy lag {lag} exceeds max_policy_lag={self.max_policy_lag} "
                f"(rollout={version}, live={live})"
            )

    def __call__(self, batch: Dict) -> RolloutResult:
        if self.coordinator is not None:
            raise RuntimeError("async rollouts use iter_rounds")
        raw = self.generator.generate(batch)
        self._validate_policy_version(raw)
        scored = self._score(raw)
        if not self.dynamic_sampling or scored.rewards.shape[1] < 2:
            self._validate_policy_version(scored)
            return scored

        total = scored.rewards.shape[0]
        stds = scored.rewards.std(dim=-1, unbiased=False).tolist()
        pending = [i for i, v in enumerate(stds) if v <= self.dynamic_sampling_min_std]
        if not pending:
            self._validate_policy_version(scored)
            return scored

        chosen: Dict[int, Tuple[int, RolloutResult]] = {
            i: (i, scored) for i in range(total)
        }
        for _ in range(self.dynamic_sampling_max_retries):
            if not pending:
                break
            sub_raw = self.generator.generate(slice_batch(batch, pending, total))
            self._validate_policy_version(sub_raw)
            if sub_raw.policy_version != scored.policy_version:
                break
            sub_scored = self._score(sub_raw)
            sub_stds = sub_scored.rewards.std(dim=-1, unbiased=False).tolist()
            next_pending = []
            for local_i, global_i in enumerate(pending):
                if sub_stds[local_i] > self.dynamic_sampling_min_std:
                    chosen[global_i] = (local_i, sub_scored)
                else:
                    next_pending.append(global_i)
            pending = next_pending

        grouped: Dict[int, Tuple[RolloutResult, List[int], List[int]]] = {}
        for global_i, (local_i, src) in chosen.items():
            entry = grouped.setdefault(id(src), (src, [], []))
            entry[1].append(global_i)
            entry[2].append(local_i)

        parts = [
            (
                global_idx,
                src
                if local_idx == list(range(src.rewards.shape[0]))
                else src.select(local_idx),
            )
            for src, global_idx, local_idx in grouped.values()
        ]
        merged = RolloutResult.merge(parts, total)
        self._validate_policy_version(merged)
        return merged


class RolloutEvaluator:
    """Validation-time rollout scoring with its own sampling configuration."""

    def __init__(
        self,
        generator: RolloutGenerator,
        reward_model: BaseRewardModel,
        params: SamplingParams,
    ):
        self.generator = generator
        self.reward_model = reward_model
        self.params = params

    def evaluate_stats(self, batch: Dict) -> Dict[str, float]:
        """Return sufficient statistics for exact multi-batch and DP reduction."""
        raw = self.generator.generate(batch, self.params)
        rewards = score_rollout_rewards(self.reward_model, raw).to(torch.float64)
        lengths = raw.response_mask.sum(dim=-1).to(torch.float64)
        flat_reasons = [r for group in raw.finish_reasons for r in group]
        count = float(rewards.numel())
        return {
            "count": count,
            "reward_sum": float(rewards.sum().item()) if count > 0 else 0.0,
            "reward_sq_sum": (
                float((rewards * rewards).sum().item()) if count > 0 else 0.0
            ),
            "reward_max": (float(rewards.max().item()) if count > 0 else float("-inf")),
            "response_len_sum": float(lengths.sum().item()) if count > 0 else 0.0,
            "truncated_count": float(sum(r == "length" for r in flat_reasons)),
            "finish_reason_count": float(len(flat_reasons)),
        }

    @staticmethod
    def summarize_stats(stats: Dict[str, float]) -> Dict[str, float]:
        """Compute exact rollout metrics from accumulated sufficient statistics."""
        count = stats["count"]
        if count <= 0:
            return {}
        mean = stats["reward_sum"] / count
        variance = max(0.0, stats["reward_sq_sum"] / count - mean * mean)
        metrics = {
            "reward_mean": mean,
            "reward_std": math.sqrt(variance) if count > 1 else 0.0,
            "reward_max": stats["reward_max"],
            "response_len_mean": stats["response_len_sum"] / count,
            "num_responses": count,
        }
        if stats["finish_reason_count"] > 0:
            metrics["truncation_rate"] = (
                stats["truncated_count"] / stats["finish_reason_count"]
            )
        return metrics

    def evaluate(self, batch: Dict) -> Dict[str, float]:
        return self.summarize_stats(self.evaluate_stats(batch))
