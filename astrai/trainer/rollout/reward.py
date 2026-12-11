"""Reward scoring, dynamic reward script loading, and OpenAI judge reward."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

import torch
from torch import Tensor

from astrai.trainer.rollout.types import BaseRewardModel, RawRollout


def score_rollout_rewards(reward_model: BaseRewardModel, raw: RawRollout) -> Tensor:
    """Score a rollout's trajectories, validating shape and finiteness."""
    messages = raw.messages or [
        [
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]
            for response in group
        ]
        for prompt, group in zip(raw.prompt_texts, raw.response_texts)
    ]
    call_kwargs: Dict[str, Any] = {}
    if raw.extra_info:
        call_kwargs["extra_info"] = raw.extra_info
    if raw.finish_reasons:
        call_kwargs["finish_reasons"] = raw.finish_reasons
    rewards = reward_model.score(
        messages, ground_truths=raw.ground_truths or None, **call_kwargs
    )
    if not isinstance(rewards, Tensor):
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
    expected_shape = raw.responses.shape[:2]
    if rewards.shape != expected_shape:
        raise ValueError(
            f"Reward model returned shape {tuple(rewards.shape)}, "
            f"expected {tuple(expected_shape)}"
        )
    if not torch.isfinite(rewards).all():
        raise ValueError("Reward model returned non-finite values")
    return rewards


def load_extern_object(path_or_module: str, object_name: str) -> Any:
    """Load an attribute from a Python file path or importable module."""
    candidate = Path(path_or_module)
    if path_or_module.endswith(".py") or candidate.is_file():
        if not candidate.is_file():
            raise FileNotFoundError(f"Reward script not found: {path_or_module}")
        digest = hashlib.sha256(str(candidate.resolve()).encode("utf-8")).hexdigest()[
            :12
        ]
        mod_name = f"_astrai_ext_reward_{candidate.stem}_{digest}"
        spec = importlib.util.spec_from_file_location(mod_name, str(candidate))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load reward script: {path_or_module}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(path_or_module)

    obj: Any = module
    for attr in object_name.split("."):
        obj = getattr(obj, attr)
    return obj


class FunctionRewardModel(BaseRewardModel):
    """Wrap a per-trajectory ``compute_score(messages, ...)`` callable."""

    def __init__(self, compute_score: Callable[..., Any], **reward_kwargs: Any):
        self._fn = compute_score
        self._kwargs = dict(reward_kwargs)

    def score(
        self,
        messages: List[List[List[Dict[str, Any]]]],
        ground_truths: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> Tensor:
        if not messages:
            return torch.empty((0, 0), dtype=torch.float32)
        extra_info = kwargs.pop("extra_info", None)
        finish_reasons = kwargs.pop("finish_reasons", None)
        base_kw = {**kwargs, **self._kwargs}

        rows: List[List[float]] = []
        for i, group in enumerate(messages):
            gt = (
                ground_truths[i]
                if ground_truths is not None and i < len(ground_truths)
                else None
            )
            info = (
                extra_info[i]
                if extra_info is not None and i < len(extra_info)
                else None
            )
            row: List[float] = []
            for j, traj in enumerate(group):
                call_kw = dict(base_kw)
                if info is not None:
                    call_kw["extra_info"] = info
                if (
                    finish_reasons is not None
                    and i < len(finish_reasons)
                    and j < len(finish_reasons[i])
                ):
                    call_kw["finish_reason"] = finish_reasons[i][j]
                raw_score = self._fn(traj, ground_truth=gt, **call_kw)
                if isinstance(raw_score, Mapping):
                    if "score" not in raw_score:
                        raise ValueError(
                            "Reward dict output must contain a 'score' key"
                        )
                    raw_score = raw_score["score"]
                row.append(float(raw_score))
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32).reshape(
            len(messages), len(messages[0])
        )


def build_reward_factory(
    spec: Union[str, Mapping[str, Any]],
) -> Callable[[], BaseRewardModel]:
    """Build a zero-arg reward model factory from a CLI string or YAML dict."""
    reward_kwargs: Dict[str, Any] = {}
    if isinstance(spec, Mapping):
        path_or_module = str(spec.get("path") or spec.get("module") or "").strip()
        object_name = str(spec.get("name") or "compute_score").strip()
        if not path_or_module or not object_name:
            raise ValueError(
                "reward_model mapping requires 'path' (or 'module') and 'name'"
            )
        reward_kwargs = dict(spec.get("kwargs") or {})
    elif isinstance(spec, str):
        path_or_module, sep, object_name = spec.rpartition(":")
        if not sep or not path_or_module or not object_name:
            raise ValueError(
                "reward_model must use module:qualified_name or path.py:name"
            )
    else:
        raise ValueError("reward_model must be a string or mapping")

    target = load_extern_object(path_or_module, object_name)
    if not callable(target):
        raise ValueError(
            "reward_model must resolve to a callable factory or score function"
        )
    if isinstance(target, type) and issubclass(target, BaseRewardModel):
        return lambda: target(**reward_kwargs)

    def _factory() -> BaseRewardModel:
        if isinstance(target, BaseRewardModel):
            return target
        req_pos = [
            p
            for p in inspect.signature(target).parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            and p.default is inspect.Parameter.empty
            and p.name not in reward_kwargs
        ]
        if not req_pos:
            instance = target(**reward_kwargs)
            if isinstance(instance, BaseRewardModel):
                return instance
            if callable(instance):
                return FunctionRewardModel(instance)
            raise ValueError(
                "reward_model factory must return a BaseRewardModel or callable"
            )
        return FunctionRewardModel(target, **reward_kwargs)

    return _factory


_DEFAULT_JUDGE_SYSTEM = (
    "You are a strict, impartial evaluator. Score the assistant's response to the "
    "conversation on a continuous scale from 0.0 (completely wrong/unhelpful) to "
    "1.0 (accurate, well-structured, and fully helpful). If a reference answer is "
    "provided, prioritize factual/mathematical agreement with it. "
    'Respond ONLY with a JSON object like {"score": 0.85}.'
)


def _format_trajectory(messages: List[Dict[str, Any]], ground_truth: Any = None) -> str:
    lines = []
    for msg in messages:
        content = msg.get("content") or ""
        if msg.get("tool_calls"):
            content = f"{content}\n<tool_calls>{msg['tool_calls']}</tool_calls>".strip()
        lines.append(f"[{msg.get('role', 'unknown')}]: {content}")
    if ground_truth is not None:
        lines.append(f"\n[reference_answer]: {ground_truth}")
    return "\n".join(lines)


def _parse_judge_score(text: str, default: float = 0.0) -> float:
    text = (text or "").strip()
    if not text:
        return default
    m_json = re.search(r'\{[^{}]*"score"[^{}]*\}', text, re.S)
    if m_json:
        try:
            return max(0.0, min(1.0, float(json.loads(m_json.group(0))["score"])))
        except Exception:
            pass
    m_num = re.search(r"(?:score\s*[:=]?\s*)?([0-9]+(?:\.[0-9]+)?)", text, re.I)
    if m_num:
        val = float(m_num.group(1))
        if 1.0 < val <= 10.0:
            val /= 10.0
        return max(0.0, min(1.0, val))
    return default


class OpenAIJudgeRewardModel(BaseRewardModel):
    """LLM-as-a-Judge reward model over any OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        system_prompt: str = _DEFAULT_JUDGE_SYSTEM,
        temperature: float = 0.0,
        max_tokens: int = 64,
        max_workers: int = 8,
        timeout_s: float = 30.0,
        default_score: float = 0.0,
    ):
        url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.endpoint = (
            url if url.endswith("/chat/completions") else f"{url}/chat/completions"
        )
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self.system_prompt = system_prompt
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_workers = max(1, int(max_workers))
        self.timeout_s = float(timeout_s)
        self.default_score = float(default_score)

    def _score_one(self, traj: List[Dict[str, Any]], ground_truth: Any = None) -> float:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": _format_trajectory(traj, ground_truth)},
            ],
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return _parse_judge_score(
                body["choices"][0]["message"]["content"], default=self.default_score
            )
        except Exception:
            return self.default_score

    def score(
        self,
        messages: List[List[List[Dict[str, Any]]]],
        ground_truths: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> Tensor:
        if not messages:
            return torch.empty((0, 0), dtype=torch.float32)
        tasks = [
            (
                traj,
                ground_truths[i]
                if ground_truths is not None and i < len(ground_truths)
                else None,
            )
            for i, group in enumerate(messages)
            for traj in group
        ]
        if self.max_workers == 1 or len(tasks) <= 1:
            flat = [self._score_one(t, gt) for t, gt in tasks]
        else:
            with ThreadPoolExecutor(
                max_workers=min(self.max_workers, len(tasks))
            ) as ex:
                flat = list(ex.map(lambda item: self._score_one(*item), tasks))
        return torch.tensor(flat, dtype=torch.float32).reshape(
            len(messages), len(messages[0])
        )
