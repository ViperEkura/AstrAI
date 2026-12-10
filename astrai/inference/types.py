"""Public inference types, sampling parameters, and output events."""

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple, Union


@dataclass(frozen=True)
class GenerationResult:
    """Structured terminal result for one synchronous generation request."""

    token_ids: List[int]
    logprobs: List[float]
    finish_reason: Literal["stop", "length", "cancelled", "rejected"]
    error_reason: Optional[str] = None


@dataclass(frozen=True)
class ThinkingConstraint:
    """Decoding-time logit constraint for guaranteed </think> closure and budget.

    - While in thinking (before ``think_end_id`` is emitted):
      - ``eos_token_ids`` and ``think_start_id`` (if set) are masked to ``-inf``
        so generation cannot terminate unclosed or nest ``<think>``.
      - Once generated tokens reach ``max_thinking_tokens`` (if set), every
        token except ``think_end_id`` is masked to ``-inf``, forcing closure.
    - After ``think_end_id`` is emitted:
      - ``think_start_id`` and ``think_end_id`` are masked to ``-inf`` so a
        response contains at most one thinking block.
    """

    think_end_id: int
    think_start_id: Optional[int] = None
    eos_token_ids: Tuple[int, ...] = ()
    max_thinking_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_thinking_tokens is not None and self.max_thinking_tokens < 0:
            raise ValueError("max_thinking_tokens must be >= 0")


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 50
    frequency_penalty: float = 0.0
    rep_window: int = 64
    seed: Optional[int] = None
    thinking: Optional[ThinkingConstraint] = None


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
