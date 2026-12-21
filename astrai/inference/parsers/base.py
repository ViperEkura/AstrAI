"""Shared output parser data contracts, abstract base class, and token helpers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from astrai.config.inference_config import DEFAULT_PARSER_CONFIG, ParserConfig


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


def _tokenizer_special_map(tokenizer: Any) -> Mapping[str, Any]:
    raw = getattr(tokenizer, "_special_token_map", None)
    return raw if isinstance(raw, Mapping) else {}


def resolve_turn_start_token(tokenizer: Optional[Any]) -> Optional[str]:
    """Read the turn-start delimiter token from a loaded model's tokenizer."""
    if tokenizer is None:
        return None
    specials = _tokenizer_special_map(tokenizer)
    for key in ("im_start_token", "turn_start_token"):
        val = specials.get(key)
        if isinstance(val, str) and val:
            return val
        attr = getattr(tokenizer, key, None)
        if isinstance(attr, str) and attr:
            return attr

    excluded = {
        v
        for k in ("bos_token", "eos_token", "pad_token", "unk_token")
        for v in (specials.get(k), getattr(tokenizer, k, None))
        if isinstance(v, str) and v
    }
    additional = specials.get("additional_special_tokens")
    if not isinstance(additional, (list, tuple)):
        additional = getattr(tokenizer, "additional_special_tokens", None)
    if isinstance(additional, (list, tuple)):
        for tok in additional:
            if isinstance(tok, str) and tok and tok not in excluded:
                if "start" in tok.lower():
                    return tok
    return None


def resolve_parser_config(
    config: Optional[ParserConfig] = None,
    tokenizer: Optional[Any] = None,
) -> ParserConfig:
    """Fill unset token fields in *config* from a loaded model's tokenizer."""
    cfg = config if config is not None else DEFAULT_PARSER_CONFIG
    if tokenizer is None:
        return cfg
    specials = _tokenizer_special_map(tokenizer)
    updates: Dict[str, Any] = {}
    if cfg.turn_start_token is None:
        turn_start = resolve_turn_start_token(tokenizer)
        if turn_start is not None:
            updates["turn_start_token"] = turn_start
    for field_name in (
        "think_start_token",
        "think_end_token",
        "tool_call_start_token",
        "tool_call_end_token",
    ):
        if getattr(cfg, field_name) == getattr(DEFAULT_PARSER_CONFIG, field_name):
            tok_val = specials.get(field_name)
            if isinstance(tok_val, str) and tok_val:
                updates[field_name] = tok_val
    return replace(cfg, **updates) if updates else cfg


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

    @property
    def in_reasoning(self) -> bool:
        """True while the parser is currently inside a reasoning block."""
        return False

    @property
    def has_tool_calls(self) -> bool:
        """True if at least one tool call has been detected in the stream."""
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
