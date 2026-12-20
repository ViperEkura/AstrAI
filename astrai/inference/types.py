"""Public inference types, configuration, sampling parameters, and output events."""

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, FrozenSet, List, Literal, Optional, Sequence, Tuple, Union

import torch

from astrai.config.inference_config import resolve_generation_parameters
from astrai.inference.caps import LogitCap

_UNSET: Any = object()


def normalize_hf_generation_config(generation_config: Any) -> Dict[str, Any]:
    """Convert an HF GenerationConfig or mapping into a plain dict copy."""
    if hasattr(generation_config, "to_dict"):
        return dict(generation_config.to_dict())
    return dict(generation_config or {})


@dataclass(frozen=True)
class GenerationResult:
    """Structured terminal result for one synchronous generation request."""

    token_ids: List[int]
    logprobs: List[float]
    finish_reason: Literal["stop", "length", "cancelled", "rejected"]
    error_reason: Optional[str] = None


@dataclass(frozen=True)
class SamplingParams:
    """Immutable per-request decoding parameters."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 50
    frequency_penalty: float = 0.0
    rep_window: int = 64
    seed: Optional[int] = None
    caps: Tuple[LogitCap, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be a non-negative finite number")
        if (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not math.isfinite(self.top_p)
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be in (0, 1]")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 0
        ):
            raise ValueError("top_k must be a non-negative integer")
        if (
            isinstance(self.rep_window, bool)
            or not isinstance(self.rep_window, int)
            or self.rep_window < 0
        ):
            raise ValueError("rep_window must be a non-negative integer")
        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**63
        ):
            raise ValueError("seed must be an integer in [0, 2**63)")
        if not isinstance(self.caps, tuple):
            object.__setattr__(self, "caps", tuple(self.caps))

    @classmethod
    def from_hf(
        cls,
        generation_config: Any = None,
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        do_sample: Optional[bool] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        seed: Optional[int] = None,
        caps: Sequence[LogitCap] = (),
    ) -> "SamplingParams":
        """Build validated ``SamplingParams`` from an HF generation_config and overrides."""
        defaults = normalize_hf_generation_config(generation_config)
        overrides: Dict[str, Any] = {}
        for name, value in (
            ("temperature", temperature),
            ("top_p", top_p),
            ("top_k", top_k),
            ("do_sample", do_sample),
        ):
            if value is not None:
                overrides[name] = value
        resolved = resolve_generation_parameters(
            defaults, overrides, prompt_length=1, max_seq_len=2
        )
        return cls(
            temperature=resolved["temperature"],
            top_p=resolved["top_p"],
            top_k=resolved["top_k"],
            frequency_penalty=frequency_penalty,
            rep_window=rep_window,
            seed=seed,
            caps=tuple(caps),
        )

    def with_overrides(
        self,
        *,
        seed: Any = _UNSET,
        caps: Any = _UNSET,
    ) -> "SamplingParams":
        """Return a copy with optional per-request ``seed`` or ``caps`` replaced."""
        updates: Dict[str, Any] = {}
        if seed is not _UNSET:
            updates["seed"] = seed
        if caps is not _UNSET:
            updates["caps"] = tuple(caps)
        return replace(self, **updates) if updates else self


@dataclass(frozen=True)
class RequestSpec:
    """Typed tokenized request contract accepted by :class:`EngineLoop`."""

    prompt_ids: Tuple[int, ...]
    max_tokens: Optional[int] = None
    sampling: SamplingParams = SamplingParams()
    request_id: Optional[str] = None
    eos_token_ids: Optional[FrozenSet[int]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.prompt_ids, tuple):
            object.__setattr__(self, "prompt_ids", tuple(self.prompt_ids))
        if self.eos_token_ids is not None and not isinstance(
            self.eos_token_ids, frozenset
        ):
            object.__setattr__(self, "eos_token_ids", frozenset(self.eos_token_ids))
        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int)
        ):
            raise ValueError("max_tokens must be an integer or None")


@dataclass(frozen=True)
class EngineConfig:
    """Typed runtime configuration shared by EngineLoop, InferenceEngine, and factories."""

    max_batch_size: int = 16
    max_seq_len: Optional[int] = None
    device: Optional[Union[str, torch.device]] = None
    dtype: Optional[torch.dtype] = None
    enable_cuda_graph: bool = True
    enable_overlap: bool = True
    policy_version: int = 0
    page_size: Optional[int] = None
    kv_tokens: Optional[int] = None
    token_budget: Optional[int] = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.policy_version, bool)
            or not isinstance(self.policy_version, int)
            or self.policy_version < 0
        ):
            raise ValueError("policy_version must be a non-negative integer")
        if (
            isinstance(self.max_batch_size, bool)
            or not isinstance(self.max_batch_size, int)
            or self.max_batch_size < 1
        ):
            raise ValueError("max_batch_size must be a positive integer")


# Finish reasons shared by every entry point.  Protocol adapters map these
# onto their own vocabularies (OpenAI ``finish_reason``, Anthropic
# ``stop_reason``); the core never invents protocol-specific reasons.
FINISH_STOP_TOKEN = "stop_token"  # a tokenizer stop id was sampled
FINISH_LENGTH = "length"  # max_tokens / sequence cap reached
FINISH_CANCELLED = "cancelled"  # user cancelled before completion
FINISH_ABORTED = "aborted"  # engine-side termination (KV cap…)
FINISH_REJECTED = "rejected"  # request refused before running


def map_finish_reason(reason: Optional[str]) -> str:
    """Internal event reasons -> protocol-neutral finish vocabulary."""
    mapping = {
        FINISH_STOP_TOKEN: "stop",
        FINISH_LENGTH: "length",
        FINISH_CANCELLED: "cancelled",
        FINISH_ABORTED: "aborted",
        FINISH_REJECTED: "rejected",
    }
    return mapping.get(reason or "", "stop")


@dataclass(frozen=True)
class TokenDelta:
    """One committed output token for a request.

    ``text`` is the incremental detokenized fragment (may be empty while a
    multi-byte character is still incomplete); it is filled by the
    frontend's OutputProcessor, not by the core.
    """

    request_id: str
    token_id: int
    sequence_no: int  # 1-based output position of this token
    text: str = ""


@dataclass(frozen=True)
class RequestFinished:
    """Terminal success event for a request."""

    request_id: str
    finish_reason: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Sampled token ids, filled when the consumer asked to keep them
    # (such as rollout); streaming consumers leave it empty.
    token_ids: Tuple = ()


@dataclass(frozen=True)
class RequestError:
    """Terminal failure event for a request."""

    request_id: str
    error_code: str
    message: str
    retryable: bool = False
    finish_reason: str = FINISH_ABORTED


OutputEvent = Union[TokenDelta, RequestFinished, RequestError]


class OutputEventSink:
    """Receive committed token events in order, followed by one terminal event per request."""

    def __call__(self, events: List[OutputEvent]) -> None:
        raise NotImplementedError
