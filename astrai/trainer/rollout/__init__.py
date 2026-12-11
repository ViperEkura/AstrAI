"""Public exports for single-node online training rollout components."""

from astrai.trainer.rollout.generator import RolloutGenerator
from astrai.trainer.rollout.reward import (
    FunctionRewardModel,
    OpenAIJudgeRewardModel,
    build_reward_factory,
    load_extern_object,
    score_rollout_rewards,
)
from astrai.trainer.rollout.runner import RolloutEvaluator, RolloutRunner
from astrai.trainer.rollout.types import (
    _PAD,
    BaseRewardModel,
    RawRollout,
    RolloutResult,
    RolloutVersionError,
    SamplingParams,
    slice_batch,
)

__all__ = [
    "BaseRewardModel",
    "FunctionRewardModel",
    "OpenAIJudgeRewardModel",
    "RawRollout",
    "RolloutEvaluator",
    "RolloutGenerator",
    "RolloutResult",
    "RolloutRunner",
    "RolloutVersionError",
    "SamplingParams",
    "_PAD",
    "build_reward_factory",
    "load_extern_object",
    "score_rollout_rewards",
    "slice_batch",
]
