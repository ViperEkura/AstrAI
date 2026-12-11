"""Score, cache, and evaluate online training rollouts."""

from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
)

import torch
from torch import Tensor

from astrai.trainer.backend import WeightPublisher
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
    """Produces :class:`RolloutResult` from a prompt batch with replay caching."""

    def __init__(
        self,
        generator: Optional[RolloutGenerator] = None,
        reward_model: Optional[BaseRewardModel] = None,
        rollout_interval: int = 512,
        max_policy_lag: Optional[int] = None,
        coordinator: Optional["AsyncRoundCoordinator"] = None,
        publishers: Sequence[WeightPublisher] = (),
        dynamic_sampling: bool = False,
        dynamic_sampling_max_retries: int = 3,
        dynamic_sampling_min_std: float = 1e-6,
    ):
        if (coordinator is None) == (generator is None or reward_model is None) or (
            coordinator is not None
            and (generator is not None or reward_model is not None)
        ):
            raise ValueError("provide either generator and reward_model or coordinator")
        if rollout_interval <= 0:
            raise ValueError("rollout_interval must be positive")
        if max_policy_lag is not None and max_policy_lag < 0:
            raise ValueError("max_policy_lag must be non-negative or None")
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
        self._publishers = tuple(publishers)
        self.rollout_interval = rollout_interval
        self.max_policy_lag = (
            rollout_interval - 1 if max_policy_lag is None else max_policy_lag
        )
        self.dynamic_sampling = bool(dynamic_sampling)
        self.dynamic_sampling_max_retries = dynamic_sampling_max_retries
        self.dynamic_sampling_min_std = float(dynamic_sampling_min_std)
        self._cache: Optional[RolloutResult] = None
        self._cache_key = None
        self._steps_since_rollout: int = 0

    @property
    def policy_version(self) -> int:
        owner = self.coordinator if self.coordinator is not None else self.generator
        return owner.policy_version

    def update_weights(self, policy_version: int) -> int:
        if self.coordinator is not None:
            raise RuntimeError("async rollout publishes weights during optimizer step")
        return self.generator.update_weights(policy_version)

    def apply_weight_update(
        self, policy_version: Optional[int], update: Callable[[int], T]
    ) -> T:
        owner = self.coordinator if self.coordinator is not None else self.generator
        return owner.apply_weight_update(policy_version, update)

    def publish_weights(self, version: int, model) -> None:
        for publisher in self._publishers:
            publisher.publish(version, model)

    def step(self) -> None:
        if self.coordinator is None:
            self._steps_since_rollout += 1

    def iter_rounds(
        self, batches, stop_requested: Callable[[], bool]
    ) -> Iterator[RolloutResult]:
        if self.coordinator is None:
            raise RuntimeError("iter_rounds requires an async rollout coordinator")
        return self.coordinator.iter_rounds(batches, stop_requested)

    def close(self) -> None:
        if self.coordinator is not None:
            self.coordinator.close()

    def clear_cache(self) -> None:
        self._cache = None
        self._cache_key = None

    @staticmethod
    def _batch_key(batch: Dict):
        def freeze(value):
            if isinstance(value, dict):
                return tuple(sorted((k, freeze(v)) for k, v in value.items()))
            if isinstance(value, (list, tuple)):
                return tuple(freeze(item) for item in value)
            return value

        return tuple(
            (field, freeze(batch[field]))
            for field in ("messages", "instruction", "input", "output")
            if field in batch
        )

    def _score(self, raw: RawRollout) -> RolloutResult:
        rewards = score_rollout_rewards(self.reward_model, raw)
        return RolloutResult.from_raw(raw, rewards.to(device=raw.prompts.device))

    def _rollout_and_score(self, batch: Dict) -> RolloutResult:
        raw = self.generator.generate(batch)
        self._validate_policy_version(raw)
        scored = self._score(raw)
        if not self.dynamic_sampling or scored.rewards.shape[1] < 2:
            return scored

        total = scored.rewards.shape[0]
        stds = scored.rewards.std(dim=-1, unbiased=False).tolist()
        pending = [i for i, v in enumerate(stds) if v <= self.dynamic_sampling_min_std]
        if not pending:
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
        return RolloutResult.merge(parts, total)

    def _validate_policy_version(
        self, result: RawRollout, *, live_version: Optional[int] = None
    ) -> None:
        version = result.policy_version
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise RolloutVersionError(f"rollout has invalid policy version {version!r}")
        live = self.policy_version if live_version is None else live_version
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

    def __call__(self, batch: Dict[str, Tensor]) -> Tuple[RolloutResult, bool]:
        if self.coordinator is not None:
            raise RuntimeError("async rollouts use iter_rounds")
        cache_key = self._batch_key(batch)

        def reuse(live_version: int) -> Optional[Tuple[RolloutResult, bool]]:
            if (
                self._cache is None
                or self._cache_key != cache_key
                or self._steps_since_rollout >= self.rollout_interval
            ):
                return None
            self._validate_policy_version(self._cache, live_version=live_version)
            return self._cache, False

        outcome = self.generator.with_policy_snapshot(reuse)
        if outcome is not None:
            return outcome

        scored = self._rollout_and_score(batch)
        self._validate_policy_version(scored)

        def commit(live_version: int) -> Tuple[RolloutResult, bool]:
            self._validate_policy_version(scored, live_version=live_version)
            self._cache = scored
            self._cache_key = cache_key
            self._steps_since_rollout = 0
            return scored, True

        return self.generator.with_policy_snapshot(commit)

    def evaluate(
        self, batch: Dict, params: Optional[SamplingParams] = None
    ) -> RolloutResult:
        if self.coordinator is not None:
            raise RuntimeError("async validation is unsupported")
        raw = self.generator.generate(batch, params)
        self._validate_policy_version(raw)
        scored = self._score(raw)
        self._validate_policy_version(scored)
        return scored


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

    def evaluate(self, batch: Dict) -> Dict[str, float]:
        raw = self.generator.generate(batch, self.params)
        rewards = score_rollout_rewards(self.reward_model, raw)
        lengths = raw.response_mask.sum(dim=-1).to(torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_std": rewards.std(unbiased=False).item()
            if rewards.numel() > 1
            else 0.0,
            "reward_max": rewards.max().item(),
            "response_len_mean": lengths.mean().item(),
            "num_responses": float(rewards.numel()),
        }
        flat_reasons = [r for group in raw.finish_reasons for r in group]
        if flat_reasons:
            metrics["truncation_rate"] = sum(r == "length" for r in flat_reasons) / len(
                flat_reasons
            )
        return metrics
