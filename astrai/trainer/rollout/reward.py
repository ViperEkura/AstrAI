"""Dynamic reward script loading and function-based reward adapter."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

import torch
from torch import Tensor

from astrai.trainer.rollout.types import BaseRewardModel


def _call_with_kwargs(
    raw_fn: Callable, extra_kwargs: Dict[str, Any], *args: Any, **kwargs: Any
) -> Any:
    merged = {**kwargs, **extra_kwargs}
    return raw_fn(*args, **merged)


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
        self._fn = (
            partial(_call_with_kwargs, compute_score, dict(reward_kwargs))
            if reward_kwargs
            else compute_score
        )

    def score(
        self,
        messages: List[List[List[Dict[str, Any]]]],
        ground_truths: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> Tensor:
        batch_size = len(messages)
        if batch_size == 0:
            return torch.empty((0, 0), dtype=torch.float32)
        group_size = len(messages[0])
        extra_info = kwargs.pop("extra_info", None)
        finish_reasons = kwargs.pop("finish_reasons", None)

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
                call_kw = dict(kwargs)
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
                    val = float(raw_score["score"])
                else:
                    val = float(raw_score)
                row.append(val)
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32).reshape(batch_size, group_size)


def build_reward_factory(
    spec: Union[str, Mapping[str, Any]],
) -> Callable[[], BaseRewardModel]:
    """Build a zero-arg reward model factory from a CLI string or YAML dict.

    Supported forms:
    - ``"module:qualified_name"``
    - ``"/path/to/verifier.py:compute_score"``
    - ``{"path": "/path/to/verifier.py", "name": "compute_score", "kwargs": {...}}``
    """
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

    # Probe factory vs per-trajectory score function:
    # A BaseRewardModel factory takes 0 required args (or only reward_kwargs),
    # whereas compute_score(messages, ...) takes a positional trajectory arg.
    def _factory() -> BaseRewardModel:
        if isinstance(target, BaseRewardModel):
            return target
        import inspect

        sig = inspect.signature(target)
        req_pos = [
            p
            for p in sig.parameters.values()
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
