"""Frontend-side input and output processing.

Input processing tokenizes and validates generation inputs on the caller's
thread, minting the request id before anything is handed to the scheduler.
Output processing consumes :mod:`astrai.inference.types` output events for one
request and produces the user-visible stream (detokenization, stop matching,
and token usage accounting) off the GPU-submit path.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from astrai.inference.core.request import validate_prompt_ids
from astrai.inference.types import (
    FINISH_ABORTED,
    FINISH_REJECTED,
    FINISH_STOP_TOKEN,
    RequestError,
    RequestFinished,
    TokenDelta,
)
from astrai.tokenize.tokenizer import AutoTokenizer, StreamDecoder


def encode_one(tokenizer, text: str, **kwargs) -> List[int]:
    """Encode a single string, unwrapping batched ``[[ids]]`` tokenizer outputs."""
    ids = tokenizer.encode(text, **kwargs)
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


@dataclass(frozen=True)
class ProcessedInput:
    """Normalized input for one generation request."""

    request_id: str
    prompt_ids: List[int]
    # Text form kept for callbacks that render the prompt side.
    prompt_text: Optional[str] = None


class InputProcessor:
    """Tokenize prompts and mint request ids (frontend side)."""

    def __init__(self, tokenizer: AutoTokenizer, max_seq_len: int):
        self._tokenizer = tokenizer
        self._max_seq_len = max_seq_len

    def process(
        self,
        prompt: str,
        *,
        add_special_tokens: bool = True,
        max_tokens: Optional[int] = None,
    ) -> ProcessedInput:
        """Tokenize one prompt into a :class:`ProcessedInput`.

        Empty encodes are refused (a zero-token prompt never completes prefill),
        and prompts that fill or exceed the window are left-truncated while
        reserving headroom for ``max_tokens`` (or for the configured default
        generation budget when ``max_tokens`` is omitted).
        """
        ids = encode_one(self._tokenizer, prompt, add_special_tokens=add_special_tokens)
        return self._make_processed_input(prompt, ids, max_tokens=max_tokens)

    def _make_processed_input(
        self,
        prompt: str,
        ids: List[int],
        *,
        max_tokens: Optional[int] = None,
    ) -> ProcessedInput:
        validated, _, error = validate_prompt_ids(
            ids, self._max_seq_len, truncate=True, max_tokens=max_tokens
        )
        if error is not None or validated is None:
            raise ValueError("prompt encoded to zero tokens; refusing to schedule")
        return ProcessedInput(
            request_id=f"req_{int(time.time())}_{uuid.uuid4().hex[:8]}",
            prompt_ids=validated,
            prompt_text=prompt,
        )

    def process_batch(
        self, prompts: List[str], *, max_tokens: Optional[int] = None
    ) -> List[ProcessedInput]:
        """Batched variant: one ``encode`` call for the whole list."""
        if not prompts:
            return []
        encoded = self._tokenizer.encode(list(prompts))
        if not isinstance(encoded, list):
            raise ValueError("batch tokenizer returned unexpected shape")
        # Tokenizers return either [[ids], ...] (batched) or a flat [ids]
        # when they do not distinguish single from batch input; accept both
        # by re-encoding per-prompt in the flat case.
        if len(encoded) != len(prompts) or not all(
            isinstance(ids, list) for ids in encoded
        ):
            encoded = [encode_one(self._tokenizer, p) for p in prompts]
        return [
            self._make_processed_input(prompt, ids, max_tokens=max_tokens)
            for prompt, ids in zip(prompts, encoded)
        ]


class StopSequenceChecker:
    """Incremental stop-sequence matching over a growing text buffer.

    Matches may straddle token boundaries, so the checker keeps the
    un-yielded tail buffered: text is only released once it can no longer
    be part of a stop sequence (classic ``len - max_stop_len + 1`` window).
    """

    def __init__(self, sequences: List[str]):
        self._sequences = [s for s in sequences if s]
        self._max_len = max((len(s) for s in self._sequences), default=0)
        self._buffer = ""
        self.matched: Optional[str] = None

    def push(self, text: str) -> Tuple[str, bool]:
        """Append ``text``; return ``(releasable_text, stopped)``.

        ``releasable_text`` is what may safely be forwarded downstream
        (everything except the ambiguous tail).  ``stopped`` is True when a
        stop sequence completed within the pushed text; the caller must
        drop the remainder of the generation.
        """
        if not self._sequences:
            return text, False
        if self.matched is not None:
            return "", True
        self._buffer += text
        first = len(self._buffer)
        for seq in self._sequences:
            position = self._buffer.find(seq)
            if 0 <= position < first:
                first = position
                self.matched = seq
        if self.matched is not None:
            head, self._buffer = self._buffer[:first], ""
            return head, True
        if self._max_len <= 1:
            return self.flush(), False
        keep = self._max_len - 1
        if len(self._buffer) > keep:
            release, self._buffer = (
                self._buffer[:-keep],
                self._buffer[-keep:],
            )
            return release, False
        return "", False

    def flush(self) -> str:
        """Release the buffered tail (terminal, no stop matched)."""
        out, self._buffer = self._buffer, ""
        return out


@dataclass
class ProcessedOutput:
    """User-visible output state for one request."""

    request_id: str
    token_ids: List[int] = field(default_factory=list)
    prompt_tokens: int = 0
    finish_reason: Optional[str] = None
    # Populated when a text stop sequence matched.
    stop_sequence: Optional[str] = None
    error_message: Optional[str] = None


class OutputProcessor:
    """Per-request event folder: events in, text + terminal state out.

    One instance per active request; the frontend (engine / protocol
    adapters) drives it from the event stream::

        proc = OutputProcessor("req-1", tokenizer, stop_sequences=["\\n\\n"])
        for event in events:
            text, stopped = proc.push(event)
            ...forward text...
            if proc.finished: break
    """

    def __init__(
        self,
        request_id: str,
        tokenizer: AutoTokenizer,
        stop_sequences: Optional[List[str]] = None,
        *,
        prompt_tokens: int = 0,
    ):
        self._decoder = StreamDecoder(tokenizer)
        self._stop = StopSequenceChecker(stop_sequences or [])
        # Text-level stops can finish before any core terminal event arrives.
        self.state = ProcessedOutput(request_id=request_id, prompt_tokens=prompt_tokens)

    @property
    def finished(self) -> bool:
        return self.state.finish_reason is not None

    def push(self, event) -> Tuple[str, bool]:
        """Fold one event; return ``(new_text, stopped_now)``."""
        if self.finished:
            return "", False
        if isinstance(event, TokenDelta):
            try:
                raw = self._decoder.push(event.token_id)
            except Exception:
                # A broken decoder (e.g. a mock or exotic tokenizer without
                # the Rust streaming handle) must not kill the fold: fall
                # back to the token's string form so the stream still
                # terminates and usage stays exact.
                raw = str(event.token_id)
            self.state.token_ids.append(event.token_id)
            text, stopped = self._stop.push(raw)
            if stopped:
                self._finish(FINISH_STOP_TOKEN)
            return text, stopped
        if isinstance(event, (RequestFinished, RequestError)):
            if isinstance(event, RequestFinished):
                self.state.prompt_tokens = event.prompt_tokens
                self.state.token_ids = list(event.token_ids) or self.state.token_ids
                reason = event.finish_reason
            else:
                self.state.error_message = event.message
                # A RequestError is always an abnormal terminal, regardless of
                # which finish reason string a producer attached to it.
                reason = (
                    event.finish_reason
                    if event.finish_reason in (FINISH_ABORTED, FINISH_REJECTED)
                    else FINISH_ABORTED
                )
            self._finish(reason)
            # A sampled EOS is not a matched text stop: its ambiguous tail
            # still belongs to the response, just as on length/cancellation.
            tail = self._stop.flush()
            return tail, False
        return "", False

    def usage(self) -> Tuple[int, int]:
        """(prompt_tokens, completion_tokens) for protocol responses."""
        return self.state.prompt_tokens, len(self.state.token_ids)

    def _finish(self, reason: str) -> None:
        self.state.finish_reason = reason
        self.state.stop_sequence = self._stop.matched
