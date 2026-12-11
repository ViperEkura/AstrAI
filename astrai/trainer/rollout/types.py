"""Data contracts, slicing, merging, and config for online training rollouts."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypeVar, Union

import torch
from torch import Tensor

from astrai.inference.types import SamplingParams as InferenceSamplingParams

_PAD = 0
T = TypeVar("T")


class RolloutVersionError(RuntimeError):
    """A rollout cannot be attributed to an acceptable policy version."""


@dataclass(kw_only=True)
class RawRollout:
    """Generation output before reward scoring."""

    prompts: Tensor
    prompt_mask: Tensor
    responses: Tensor
    response_mask: Tensor
    logprobs_old: Tensor
    policy_version: int = 0
    prompt_texts: List[str] = field(default_factory=list)
    response_texts: List[List[str]] = field(default_factory=list)
    finish_reasons: List[List[str]] = field(default_factory=list)
    messages: List[List[List[Dict[str, Any]]]] = field(default_factory=list)
    ground_truths: List[Any] = field(default_factory=list)
    extra_info: List[Dict[str, Any]] = field(default_factory=list)

    def select(self, indices: Sequence[int]) -> "RawRollout":
        """Slice prompt rows by ``indices`` across all tensor and list fields."""
        idx = list(indices)
        return RawRollout(
            prompts=self.prompts[idx],
            prompt_mask=self.prompt_mask[idx],
            responses=self.responses[idx],
            response_mask=self.response_mask[idx],
            logprobs_old=self.logprobs_old[idx],
            policy_version=self.policy_version,
            prompt_texts=[self.prompt_texts[i] for i in idx]
            if self.prompt_texts
            else [],
            response_texts=[self.response_texts[i] for i in idx]
            if self.response_texts
            else [],
            finish_reasons=[self.finish_reasons[i] for i in idx]
            if self.finish_reasons
            else [],
            messages=[self.messages[i] for i in idx] if self.messages else [],
            ground_truths=[self.ground_truths[i] for i in idx]
            if self.ground_truths
            else [],
            extra_info=[self.extra_info[i] for i in idx] if self.extra_info else [],
        )

    @classmethod
    def merge(
        cls, parts: Sequence[Tuple[Sequence[int], "RawRollout"]], total: int
    ) -> "RawRollout":
        """Restore input order while retaining prompt-left and response-right pads."""
        first = parts[0][1]
        versions = {raw.policy_version for _, raw in parts}
        if versions != {first.policy_version}:
            raise RolloutVersionError(f"mixed rollout versions: {sorted(versions)}")
        device = first.prompts.device
        group_size = first.responses.shape[1]
        prompt_len = max(raw.prompts.shape[1] for _, raw in parts)
        response_len = max(raw.responses.shape[2] for _, raw in parts)

        prompts = torch.zeros(total, prompt_len, dtype=torch.long, device=device)
        prompt_mask = torch.zeros(total, prompt_len, dtype=torch.bool, device=device)
        responses = torch.zeros(
            total, group_size, response_len, dtype=torch.long, device=device
        )
        response_mask = torch.zeros(
            total, group_size, response_len, dtype=torch.bool, device=device
        )
        logprobs_old = torch.zeros(
            total, group_size, response_len, dtype=torch.float, device=device
        )

        prompt_texts = [""] * total
        response_texts: List[List[str]] = [[] for _ in range(total)]
        finish_reasons: List[List[str]] = [[] for _ in range(total)]
        has_messages = any(raw.messages for _, raw in parts)
        has_gts = any(raw.ground_truths for _, raw in parts)
        has_extra = any(raw.extra_info for _, raw in parts)
        messages: List[Any] = [[] for _ in range(total)] if has_messages else []
        ground_truths: List[Any] = [None] * total if has_gts else []
        extra_info: List[Any] = [{} for _ in range(total)] if has_extra else []

        for indices, raw in parts:
            idx = list(indices)
            p_len, r_len = raw.prompts.shape[1], raw.responses.shape[2]
            prompts[idx, -p_len:] = raw.prompts.to(device=device)
            prompt_mask[idx, -p_len:] = raw.prompt_mask.to(device=device)
            responses[idx, :, :r_len] = raw.responses.to(device=device)
            response_mask[idx, :, :r_len] = raw.response_mask.to(device=device)
            logprobs_old[idx, :, :r_len] = raw.logprobs_old.to(device=device)
            for local, g_idx in enumerate(idx):
                prompt_texts[g_idx] = raw.prompt_texts[local]
                response_texts[g_idx] = raw.response_texts[local]
                finish_reasons[g_idx] = raw.finish_reasons[local]
                if has_messages and local < len(raw.messages):
                    messages[g_idx] = raw.messages[local]
                if has_gts and local < len(raw.ground_truths):
                    ground_truths[g_idx] = raw.ground_truths[local]
                if has_extra and local < len(raw.extra_info):
                    extra_info[g_idx] = raw.extra_info[local]

        return cls(
            prompts=prompts,
            prompt_mask=prompt_mask,
            responses=responses,
            response_mask=response_mask,
            logprobs_old=logprobs_old,
            policy_version=first.policy_version,
            prompt_texts=prompt_texts,
            response_texts=response_texts,
            finish_reasons=finish_reasons,
            messages=messages,
            ground_truths=ground_truths,
            extra_info=extra_info,
        )


@dataclass(kw_only=True)
class RolloutResult(RawRollout):
    """A :class:`RawRollout` with reward scoring attached."""

    rewards: Tensor
    advantages: Optional[Tensor] = None
    returns: Optional[Tensor] = None

    @classmethod
    def from_raw(cls, raw: RawRollout, rewards: Tensor) -> "RolloutResult":
        """Attach rewards while sharing the raw rollout's tensors and metadata."""
        return cls(
            **{entry.name: getattr(raw, entry.name) for entry in fields(RawRollout)},
            rewards=rewards,
        )

    def select(self, indices: Sequence[int]) -> "RolloutResult":
        idx = list(indices)
        return RolloutResult.from_raw(super().select(idx), self.rewards[idx])

    @classmethod
    def merge(
        cls, parts: Sequence[Tuple[Sequence[int], "RolloutResult"]], total: int
    ) -> "RolloutResult":
        """Merge scored rollout subsets back into full prompt-batch order."""
        merged_raw = RawRollout.merge(parts, total)
        first = parts[0][1]
        rewards = torch.zeros(
            total,
            first.rewards.shape[1],
            dtype=first.rewards.dtype,
            device=first.rewards.device,
        )
        for indices, result in parts:
            rewards[list(indices)] = result.rewards.to(
                device=rewards.device, dtype=rewards.dtype
            )
        return cls.from_raw(merged_raw, rewards)


def slice_batch(
    batch: Dict,
    indices: Union[Sequence[int], slice],
    total: int,
    *,
    slice_sequences: bool = True,
) -> Dict:
    """Select prompt rows; continuous slices retain tensor views."""
    result = {}
    for key, value in batch.items():
        if isinstance(value, Tensor) and value.ndim and value.shape[0] == total:
            result[key] = value[indices]
        elif (
            slice_sequences and isinstance(value, (list, tuple)) and len(value) == total
        ):
            result[key] = (
                value[indices]
                if isinstance(indices, slice)
                else [value[i] for i in indices]
            )
        else:
            result[key] = value
    return result


def slice_seeds(
    seeds: Sequence[int], indices: Sequence[int], group_size: int
) -> List[int]:
    """Extract per-response seeds aligned with prompt ``indices``."""
    return [seeds[i * group_size + g] for i in indices for g in range(group_size)]


class BaseRewardModel(ABC):
    """Pluggable reward model interface returning ``[B, G]`` float tensors."""

    @abstractmethod
    def score(
        self,
        messages: List[List[List[Dict[str, Any]]]],
        ground_truths: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> Tensor: ...


@dataclass(frozen=True)
class SamplingParams(InferenceSamplingParams):
    """Sampling configuration for one rollout call."""

    top_k: int = 0
    max_tokens: int = 1024
    group_size: int = 8
    ensure_token_closure: bool = False
    thinking_budget: Optional[int] = None
    enable_thinking: Optional[bool] = None

    def to_inference_params(self) -> InferenceSamplingParams:
        return InferenceSamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            frequency_penalty=self.frequency_penalty,
            rep_window=self.rep_window,
            seed=self.seed,
        )


@dataclass(frozen=True)
class ResolvedAsyncRolloutConfig:
    """Resolved settings for one learner's assigned rollout workers."""

    learner_device: str
    devices: Tuple[str, ...]
    params: SamplingParams
    max_seq_len: Optional[int]
    max_prompts_per_worker: int
    startup_timeout_s: float
    generation_timeout_s: float
    weight_timeout_s: float
    max_policy_lag: int
    random_seed: int
    sample_cursor: int
    learner_rank: Optional[int] = None

    @property
    def max_batch_size(self) -> int:
        return self.params.group_size * self.max_prompts_per_worker
