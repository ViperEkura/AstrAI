"""Shared output parser data contracts, abstract base class, and token helpers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ToolCallDelta:
    """One tool-call delta (streaming) or completed call (offline)."""

    index: int
    id: Optional[str] = None
    name: Optional[str] = None
    arguments: str = ""


@dataclass(frozen=True)
class ParsedDelta:
    """Protocol-neutral output chunk (streaming delta or complete message)."""

    reasoning: str = ""
    content: str = ""
    tool_calls: Tuple[ToolCallDelta, ...] = ()


def resolve_token_id(tokenizer: Optional[Any], token: str) -> Optional[int]:
    """Resolve a single token string to its vocab/added-token ID without encoding."""
    if tokenizer is None or not token:
        return None
    if hasattr(tokenizer, "get_added_vocab"):
        added = tokenizer.get_added_vocab()
        if isinstance(added, Mapping):
            tid = added.get(token)
            if type(tid) is int:
                return tid
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None and hasattr(inner, "get_added_tokens_decoder"):
        decoder = inner.get_added_tokens_decoder()
        if isinstance(decoder, Mapping):
            for tid, added_tok in decoder.items():
                if getattr(added_tok, "content", None) == token and type(tid) is int:
                    return tid
    if hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        if isinstance(vocab, Mapping):
            tid = vocab.get(token)
            if type(tid) is int:
                return tid
    return None


def trailing_prefix_len(text: str, needle: str) -> int:
    """Return length of the longest suffix of *text* that is a strict prefix of *needle*."""
    if not text or len(needle) <= 1:
        return 0
    max_k = min(len(text), len(needle) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(needle[:k]):
            return k
    return 0


class StreamParser(ABC):
    """Unified interface for incremental and offline model output parsers."""

    def __init__(self, tokenizer: Optional[Any] = None) -> None:
        self.tokenizer = tokenizer

    @property
    def in_reasoning(self) -> bool:
        """True while the parser is currently inside a reasoning block."""
        return False

    @property
    def has_tool_calls(self) -> bool:
        """True if at least one tool call has been detected in the stream."""
        return False

    def is_reasoning_end(self, token_ids: Sequence[int]) -> bool:
        """Return True if *token_ids* contains the reasoning end token."""
        return False

    @abstractmethod
    def feed(
        self,
        text: str,
        delta_token_ids: Optional[Sequence[int]] = None,
    ) -> List[ParsedDelta]:
        """Consume an incremental text/token-ID chunk and emit parsed deltas."""

    @abstractmethod
    def finalize(self) -> List[ParsedDelta]:
        """Flush any buffered text once generation finishes."""

    @abstractmethod
    def parse_complete(self, text: str) -> ParsedDelta:
        """Parse complete model output without mutating streaming state."""
