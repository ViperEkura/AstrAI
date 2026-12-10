"""Tests for messages-based BaseRewardModel and external script loading."""

from pathlib import Path

import pytest
import torch

from astrai.trainer.rollout import (
    BaseRewardModel,
    FunctionRewardModel,
    RawRollout,
    _score_rewards,
    build_reward_factory,
)


def test_external_script_function_with_kwargs_and_multiturn(tmp_path: Path):
    script = tmp_path / "my_verifier.py"
    script.write_text(
        """
def compute_score(messages, ground_truth=None, bonus=0.0, **kwargs):
    last = messages[-1]["content"]
    has_tool = any(m["role"] == "tool" for m in messages)
    base = 1.0 if (ground_truth is not None and ground_truth in last) else 0.0
    return {"score": base + (bonus if has_tool else 0.0), "base": base}
""",
        encoding="utf-8",
    )

    factory = build_reward_factory(
        {"path": str(script), "name": "compute_score", "kwargs": {"bonus": 0.5}}
    )
    rm = factory()
    assert isinstance(rm, FunctionRewardModel)

    trajs = [
        [
            [
                {"role": "user", "content": "What is 6*7?"},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "calc"}]},
                {"role": "tool", "content": "42"},
                {"role": "assistant", "content": "The answer is 42."},
            ],
            [
                {"role": "user", "content": "What is 6*7?"},
                {"role": "assistant", "content": "41"},
            ],
        ]
    ]
    raw = RawRollout(
        prompts=torch.zeros((1, 4), dtype=torch.long),
        prompt_mask=torch.ones((1, 4), dtype=torch.bool),
        responses=torch.zeros((1, 2, 4), dtype=torch.long),
        response_mask=torch.ones((1, 2, 4), dtype=torch.bool),
        logprobs_old=torch.zeros((1, 2, 4)),
        messages=trajs,
        ground_truths=["42"],
    )
    scores = _score_rewards(rm, raw)
    assert scores.shape == (1, 2)
    assert torch.allclose(scores, torch.tensor([[1.5, 0.0]]))


def test_external_script_cli_colon_syntax(tmp_path: Path):
    script = tmp_path / "simple_rm.py"
    script.write_text(
        """
def score_fn(messages, ground_truth=None, **kwargs):
    return float(len(messages[-1]["content"]))
""",
        encoding="utf-8",
    )
    rm = build_reward_factory(f"{script}:score_fn")()
    raw = RawRollout(
        prompts=torch.zeros((1, 2), dtype=torch.long),
        prompt_mask=torch.ones((1, 2), dtype=torch.bool),
        responses=torch.zeros((1, 2, 2), dtype=torch.long),
        response_mask=torch.ones((1, 2, 2), dtype=torch.bool),
        logprobs_old=torch.zeros((1, 2, 2)),
        prompt_texts=["hi"],
        response_texts=[["abc", "abcdef"]],
    )
    scores = _score_rewards(rm, raw)
    assert torch.allclose(scores, torch.tensor([[3.0, 6.0]]))


def test_external_script_base_reward_model_subclass(tmp_path: Path):
    script = tmp_path / "cls_rm.py"
    script.write_text(
        """
import torch
from astrai.trainer.rollout import BaseRewardModel

class CustomRM(BaseRewardModel):
    def __init__(self, scale=2.0):
        self.scale = scale

    def score(self, messages, ground_truths=None, **kwargs):
        return torch.full((len(messages), len(messages[0])), float(self.scale))
""",
        encoding="utf-8",
    )
    rm = build_reward_factory(
        {"path": str(script), "name": "CustomRM", "kwargs": {"scale": 3.5}}
    )()
    assert isinstance(rm, BaseRewardModel)
    out = rm.score(
        [[{"role": "user", "content": "a"}] for _ in range(2)]
        if False
        else [
            [[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]]
        ]
    )
    assert torch.allclose(out, torch.tensor([[3.5]]))


def test_missing_script_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        build_reward_factory(f"{tmp_path / 'nope.py'}:compute_score")
