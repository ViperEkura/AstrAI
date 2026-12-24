import time
import uuid
from enum import Enum
from typing import FrozenSet, List, Optional, Sequence, Tuple

from astrai.config.inference_config import (
    DEFAULT_INFERENCE_CONFIG,
    normalize_eos_token_ids,
)
from astrai.inference.interface import ExecutionRequest, RequestIdentity
from astrai.inference.types import RequestSpec, SamplingParams

_config = DEFAULT_INFERENCE_CONFIG


def validate_prompt_ids(
    prompt_ids: Sequence[int],
    max_seq_len: int,
    *,
    truncate: bool = False,
    max_tokens: Optional[int] = None,
) -> Tuple[Optional[List[int]], Optional[int], Optional[str]]:
    """Validate prompt length and effective generation budget.

    Returns ``(ids, limit, error)``.  When ``truncate=True``, prompts longer
    than ``max_seq_len`` are left-truncated to the tail window; otherwise
    over-length prompts are rejected with ``error="prompt_too_long"``.
    """
    ids = list(prompt_ids)
    if not ids:
        return None, None, "prompt_empty"
    if truncate:
        if len(ids) >= max_seq_len:
            # Left-truncate the prompt while reserving room to generate.  An
            # explicit positive budget reserves up to that many tokens; when
            # the caller left the budget to generation defaults, keep at least
            # one token of headroom instead of filling the whole window.
            if max_tokens is not None:
                reserve = min(max_tokens, max(0, max_seq_len - 1))
            else:
                reserve = min(1, max(0, max_seq_len - 1))
            keep = max(1, max_seq_len - reserve)
            ids = ids[-keep:]
        return ids, max_tokens, None
    if len(ids) >= max_seq_len:
        return None, None, "prompt_too_long"
    limit = (
        max_seq_len - len(ids)
        if max_tokens is None
        else min(max_tokens, max_seq_len - len(ids))
    )
    if limit <= 0:
        return None, None, "max_tokens_non_positive"
    return ids, limit, None


class RequestStatus(Enum):
    """Request lifecycle states."""

    PENDING = "pending"
    RUNNING = "running"
    FINISHED = "finished"
    ABORTED = "aborted"


class Request:
    """Single generation request: prompt, sampling params, output state."""

    def __init__(
        self,
        request_id: str,
        prompt_ids: List[int],
        max_tokens: Optional[int] = None,
        sampling: Optional[SamplingParams] = None,
        *,
        eos_token_ids: Optional[Sequence[int]] = None,
    ):
        self.request_id = request_id
        self.identity = RequestIdentity(request_id, uuid.uuid4().hex)
        self.prompt_ids = list(prompt_ids)
        self._prompt_snapshot = tuple(prompt_ids)
        self.max_tokens = max_tokens
        self.eos_token_ids = (
            None
            if eos_token_ids is None
            else frozenset(normalize_eos_token_ids(eos_token_ids))
        )
        self.sampling = (
            sampling
            if sampling is not None
            else SamplingParams(rep_window=_config.default_rep_window)
        )

        # Scoring only: how many trailing tokens of ``prompt_ids`` form the
        # continuation to score.  Zero for generation requests.
        self.cont_len: int = 0

        self.status = RequestStatus.PENDING
        self.output_ids: List[int] = []
        self.output_logprobs: List[float] = []
        self.cache_slot = -1
        self.cached_tokens = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.num_computed_tokens: int = 0
        self.num_materialized_tokens: int = 0
        self.finish_reason: Optional[str] = None
        self.error_reason: Optional[str] = None
        self.terminal_emitted = False
        self.emit_events = True

    @classmethod
    def from_spec(
        cls,
        spec: RequestSpec,
        *,
        max_seq_len: int,
        default_eos_ids: FrozenSet[int] = frozenset(),
        truncate_prompt: bool = False,
        emit_events: bool = True,
        id_prefix: str = "req",
    ) -> "Request":
        """Materialize a mutable :class:`Request` from an immutable :class:`RequestSpec`."""
        prompt_ids, limit, error = validate_prompt_ids(
            spec.prompt_ids,
            max_seq_len,
            truncate=truncate_prompt,
            max_tokens=spec.max_tokens,
        )
        if error is not None or prompt_ids is None:
            raise ValueError(f"invalid request prompt: {error}")
        if truncate_prompt:
            remaining = max(0, max_seq_len - len(prompt_ids))
            limit = (
                remaining
                if spec.max_tokens is None
                else max(0, min(spec.max_tokens, remaining))
            )
        eos_ids = default_eos_ids if spec.eos_token_ids is None else spec.eos_token_ids
        sampling = spec.sampling
        if sampling.caps:
            eos_tuple = tuple(sorted(eos_ids))
            sampling = sampling.with_overrides(
                caps=tuple(cap.with_eos(eos_tuple) for cap in sampling.caps)
            )
        request_id = (
            spec.request_id
            if spec.request_id is not None
            else f"{id_prefix}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        )
        request = cls(
            request_id=request_id,
            prompt_ids=prompt_ids,
            max_tokens=limit,
            sampling=sampling,
            eos_token_ids=tuple(sorted(eos_ids)),
        )
        request.emit_events = emit_events
        return request

    def execution(self, phase: str, position: int, num_tokens: int) -> ExecutionRequest:
        """Detach all mutable request state at the core/worker boundary."""
        return ExecutionRequest(
            identity=self.identity,
            cache_slot=self.cache_slot,
            prompt_ids=self._prompt_snapshot,
            input_token_id=self.output_ids[-1]
            if self.output_ids
            else self.prompt_ids[-1],
            position=position,
            num_tokens=num_tokens,
            phase=phase,
            sampling=self.sampling,
            output_ids=tuple(self.output_ids)
            if (self.sampling.frequency_penalty or self.sampling.caps)
            else (),
            cont_len=self.cont_len,
        )

    @property
    def next_pos(self) -> int:
        """KV position where the next decode step will write."""
        return self.num_computed_tokens

    @property
    def prefill_complete(self) -> bool:
        """True when all prompt KV entries are materialized."""
        return self.num_computed_tokens >= self.input_tokens > 0

    def is_finished(self, stop_ids) -> bool:
        """Terminal check; ``stop_ids`` may be a set (O(1) membership)."""
        if self.max_tokens is not None and self.output_tokens >= self.max_tokens:
            return True
        return bool(self.output_ids and self.output_ids[-1] in stop_ids)
