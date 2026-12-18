"""Tests for rollout closure caps, thinking budget, and Dynamic Sampling."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import torch
from click.testing import CliRunner
from torch import Tensor

from astrai.config.train_config import RolloutConfig
from astrai.inference.caps import BlockCap
from astrai.inference.types import GenerationResult
from astrai.trainer.rollout.generator import RolloutGenerator
from astrai.trainer.rollout.runner import RolloutRunner
from astrai.trainer.rollout.types import BaseRewardModel, RawRollout, SamplingParams
from scripts.tools import train as train_module
from tests.support.models import make_rollout_config


class _TagTokenizer:
    def __init__(self):
        self._added = {
            "<|im_start|>": 100,
            "<think>": 101,
            "</think>": 102,
        }

    def get_added_vocab(self) -> Dict[str, int]:
        return dict(self._added)

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = True
    ):
        text = "".join(m["content"] for m in messages)
        rendered = f"<|im_start|>assistant\n<think>\n{text}"
        if tokenize:
            return self.encode(rendered)
        return rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [100, 101]
        for ch in text[:4]:
            ids.append((ord(ch) % 50) + 1)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "ok"


class _RecordingBackend:
    def __init__(self):
        self.device = torch.device("cpu")
        self.policy_version = 0
        self.calls: List[Dict[str, Any]] = []

    def with_policy_snapshot(self, fn):
        return fn(self.policy_version)

    def generate(self, prompt_ids_list: List[List[int]], **kwargs):
        self.calls.append({"prompt_ids_list": prompt_ids_list, "kwargs": kwargs})
        return [
            GenerationResult([10, 11], [-0.1, -0.2], "stop") for _ in prompt_ids_list
        ]


def test_rollout_generator_passes_closure_and_thinking_budget_caps():
    backend = _RecordingBackend()
    tok = _TagTokenizer()
    params = SamplingParams(
        max_tokens=64,
        group_size=2,
        ensure_token_closure=True,
        thinking_budget=32,
    )
    gen = RolloutGenerator(backend, tok, params)
    gen.generate({"messages": [[{"role": "user", "content": "hi"}]]})

    assert len(backend.calls) == 1
    caps_list = backend.calls[0]["kwargs"]["caps_list"]
    assert len(caps_list) == 2
    for req_caps in caps_list:
        assert len(req_caps) == 1
        cap = req_caps[0]
        assert isinstance(cap, BlockCap)
        assert cap.open_id == 101
        assert cap.close_id == 102
        assert cap.starts_open is True
        assert cap.max_tokens == 32

    # When disabled, caps_list is not passed at all
    gen_plain = RolloutGenerator(
        backend, tok, SamplingParams(max_tokens=64, group_size=2)
    )
    gen_plain.generate({"messages": [[{"role": "user", "content": "hi"}]]})
    assert "caps_list" not in backend.calls[1]["kwargs"]


class _ScriptedGenerator:
    def __init__(self):
        self.policy_version = 0
        self.calls: List[List[str]] = []

    def with_policy_snapshot(self, fn):
        return fn(self.policy_version)

    def generate(
        self, batch: Dict, params: Optional[SamplingParams] = None
    ) -> RawRollout:
        prompts_in = [m[0]["content"] for m in batch["messages"]]
        self.calls.append(prompts_in)
        B = len(prompts_in)
        G = 2
        R = 3
        call_idx = len(self.calls)
        return RawRollout(
            prompts=torch.arange(1, B * 2 + 1).reshape(B, 2),
            prompt_mask=torch.ones(B, 2, dtype=torch.bool),
            responses=torch.full((B, G, R), call_idx, dtype=torch.long),
            response_mask=torch.ones(B, G, R, dtype=torch.bool),
            logprobs_old=torch.zeros(B, G, R, dtype=torch.float32),
            policy_version=self.policy_version,
            prompt_texts=prompts_in,
            response_texts=[
                [f"{p}_c{call_idx}_{g}" for g in range(G)] for p in prompts_in
            ],
            finish_reasons=[["stop"] * G for _ in range(B)],
            messages=[
                [
                    [
                        {"role": "user", "content": p},
                        {"role": "assistant", "content": f"c{call_idx}_{g}"},
                    ]
                    for g in range(G)
                ]
                for p in prompts_in
            ],
        )


class _ScriptedReward(BaseRewardModel):
    def __init__(self):
        self.seen: Dict[str, int] = {}

    def score(self, messages, ground_truths=None, **kwargs) -> Tensor:
        rows = []
        for group in messages:
            prompt = group[0][0]["content"]
            attempt = self.seen.get(prompt, 0) + 1
            self.seen[prompt] = attempt
            if prompt == "p0":
                # Already non-zero variance on attempt 1
                rows.append([0.0, 1.0])
            elif prompt == "p1":
                # Zero variance on attempt 1, succeeds on attempt 2
                rows.append([1.0, 1.0] if attempt == 1 else [0.0, 1.0])
            else:
                # Always zero variance -> stops at max_retries
                rows.append([0.0, 0.0])
        return torch.tensor(rows, dtype=torch.float32)


def test_rollout_runner_dynamic_sampling_resamples_zero_var_groups():
    gen = _ScriptedGenerator()
    reward = _ScriptedReward()
    runner = RolloutRunner(
        generator=gen,
        reward_model=reward,
        dynamic_sampling=True,
        dynamic_sampling_max_retries=2,
    )
    batch = {
        "messages": [
            [{"role": "user", "content": "p0"}],
            [{"role": "user", "content": "p1"}],
            [{"role": "user", "content": "p2"}],
        ]
    }
    result = runner(batch)
    # Call 1: [p0, p1, p2]; Call 2: [p1, p2]; Call 3: [p2]
    assert gen.calls == [["p0", "p1", "p2"], ["p1", "p2"], ["p2"]]
    assert result.prompt_texts == ["p0", "p1", "p2"]
    # p0 kept from call 1, p1 updated from call 2, p2 kept as fallback
    assert result.responses[0, 0, 0].item() == 1
    assert result.responses[1, 0, 0].item() == 2
    assert result.rewards[0].tolist() == [0.0, 1.0]
    assert result.rewards[1].tolist() == [0.0, 1.0]
    assert result.rewards[2].tolist() == [0.0, 0.0]


def test_rollout_config_stability_fields_and_val_overrides():
    cfg = RolloutConfig(
        ensure_token_closure=True,
        thinking_budget=2048,
        enable_thinking=True,
        val_thinking_budget=1024,
        val_enable_thinking=False,
        dynamic_sampling=True,
        dynamic_sampling_max_retries=4,
        dynamic_sampling_min_std=1e-5,
    )
    assert cfg.val_overrides() == {
        "thinking_budget": 1024,
        "enable_thinking": False,
    }
    with pytest.raises(ValueError, match="thinking_budget"):
        RolloutConfig(thinking_budget=0)
    with pytest.raises(ValueError, match="dynamic_sampling_max_retries"):
        RolloutConfig(dynamic_sampling_max_retries=0)
    with pytest.raises(ValueError, match="dynamic_sampling_min_std"):
        RolloutConfig(dynamic_sampling_min_std=-0.1)


def test_rollout_generator_forwards_tools_and_enable_thinking():
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {}}}

    class _RecordingTemplateTokenizer:
        def __init__(self):
            self.calls: List[Dict[str, Any]] = []

        def get_added_vocab(self) -> Dict[str, int]:
            return {"<|im_start|>": 100, "<think>": 101, "</think>": 102}

        def apply_chat_template(
            self,
            messages,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            tools=None,
            enable_thinking=None,
        ):
            self.calls.append({"tools": tools, "enable_thinking": enable_thinking})
            suffix = "<think>\n" if enable_thinking is True else ""
            text = f"{messages[-1]['content']}\n<|im_start|>assistant\n{suffix}"
            return self.encode(text) if tokenize else text

        def encode(self, texts, add_special_tokens: bool = False):
            if isinstance(texts, str):
                return [1, 2, 3]
            return [[1, 2, 3] for _ in texts]

        def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
            return "ok"

    tok = _RecordingTemplateTokenizer()
    backend = _RecordingBackend()
    gen = RolloutGenerator(
        backend,
        tok,
        SamplingParams(max_tokens=32, group_size=2, enable_thinking=True),
    )
    raw = gen.generate(
        {
            "messages": [
                [{"role": "user", "content": "2+2?"}],
                [{"role": "user", "content": "weather?"}],
            ],
            "tools": [None, [tool]],
            "enable_thinking": [False, None],
            "extra_info": [{"domain": "math"}, {"domain": "tool"}],
        }
    )

    assert tok.calls == [
        {"tools": None, "enable_thinking": False},
        {"tools": [tool], "enable_thinking": True},
    ]
    assert raw.extra_info == [
        {"domain": "math"},
        {"domain": "tool", "tools": [tool], "prefilled_think": True},
    ]


def test_train_cli_parses_rollout_thinking_and_closure_flags(
    tmp_path: Path, monkeypatch
):
    make_rollout_config(max_position_embeddings=64).to_file(tmp_path / "config.json")
    data_file = tmp_path / "prompts.jsonl"
    data_file.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "1+1?"}], "ground_truth": "2"}
        )
        + "\n",
        encoding="utf-8",
    )
    yaml_path = tmp_path / "rl.yaml"
    yaml_path.write_text(
        f"training:\n"
        f"  train_type: online_grpo\n"
        f"  param_path: {tmp_path}\n"
        f"  data_root_path: {data_file}\n"
        f"  reward_model: tests.support.rollout:LengthRewardModel\n"
        f"  dp_mode: none\n"
        f"  rollout_enable_thinking: true\n"
        f"  rollout_thinking_budget: 768\n"
        f"  rollout_ensure_token_closure: true\n",
        encoding="utf-8",
    )
    captured = []
    monkeypatch.setattr(
        train_module,
        "Trainer",
        lambda config, **_kwargs: (
            captured.append(config)
            or type("T", (), {"train": lambda self, **kw: None})()
        ),
    )
    result = CliRunner().invoke(
        train_module.train_command, ["--config", str(yaml_path)]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(captured) == 1
    assert captured[0].dataset.type == "packed"
    assert captured[0].dataset.params["train_type"] == "online_grpo"
    assert captured[0].rollout.enable_thinking is True
    assert captured[0].rollout.thinking_budget == 768
    assert captured[0].rollout.ensure_token_closure is True
