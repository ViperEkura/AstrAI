"""Streaming and offline parsers for separating reasoning blocks."""

from abc import ABC, abstractmethod
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from astrai.config.inference_config import DEFAULT_PARSER_CONFIG, ParserConfig
from astrai.inference.parsers.events import ParsedDelta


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


def prompt_starts_in_thinking(
    prompt: str,
    config: Optional[ParserConfig] = None,
) -> bool:
    """Return True if the last turn of *prompt* has an unclosed opening think token."""
    cfg = config if config is not None else DEFAULT_PARSER_CONFIG
    tail = prompt
    for marker in cfg.turn_start_tokens:
        idx = tail.rfind(marker)
        if idx != -1:
            tail = tail[idx + len(marker) :]
    last_open = tail.rfind(cfg.think_start_token)
    if last_open == -1:
        return False
    last_close = tail.rfind(cfg.think_end_token)
    return last_open > last_close


def split_thinking(
    raw: str,
    *,
    starts_in_thinking: bool = False,
    config: Optional[ParserConfig] = None,
) -> Tuple[str, str]:
    """Split complete model output into ``(reasoning, content)``."""
    if not raw:
        return "", ""

    cfg = config if config is not None else DEFAULT_PARSER_CONFIG
    open_tag = cfg.think_start_token
    close_tag = cfg.think_end_token

    if starts_in_thinking:
        if close_tag in raw:
            rc, rest = raw.split(close_tag, 1)
            return rc.strip(), rest.lstrip("\r\n")
        return raw.strip(), ""

    stripped = raw.lstrip()
    if stripped.startswith(open_tag):
        after_open = stripped[len(open_tag) :]
        if close_tag in after_open:
            rc, rest = after_open.split(close_tag, 1)
            return rc.strip(), rest.lstrip("\r\n")
        return after_open.strip(), ""

    return "", raw


class ReasoningParser(ABC):
    """Abstract incremental + offline reasoning parser."""

    @property
    @abstractmethod
    def in_reasoning(self) -> bool:
        """True while the parser is currently inside a reasoning block."""

    @abstractmethod
    def feed(
        self,
        text: str,
        delta_token_ids: Optional[Sequence[int]] = None,
    ) -> List[ParsedDelta]:
        """Consume an incremental text/token-ID chunk and emit typed events."""

    @abstractmethod
    def finalize(self) -> List[ParsedDelta]:
        """Flush any buffered text once generation finishes."""

    @abstractmethod
    def parse_complete(self, text: str) -> Tuple[str, str]:
        """Split a complete response into ``(reasoning, content)``."""


class ThinkTagParser(ReasoningParser):
    """Tag-delimited reasoning parser configured via :class:`ParserConfig`."""

    def __init__(
        self,
        config: Optional[ParserConfig] = None,
        *,
        tokenizer: Optional[Any] = None,
        open_id: Optional[int] = None,
        close_id: Optional[int] = None,
        starts_in_thinking: bool = False,
    ) -> None:
        self.config = config if config is not None else DEFAULT_PARSER_CONFIG
        self.open_tag = self.config.think_start_token
        self.close_tag = self.config.think_end_token
        self.open_id = (
            open_id
            if open_id is not None
            else resolve_token_id(tokenizer, self.open_tag)
        )
        self.close_id = (
            close_id
            if close_id is not None
            else resolve_token_id(tokenizer, self.close_tag)
        )
        self.starts_in_thinking = starts_in_thinking
        self._state = "think" if starts_in_thinking else "detect"
        self._buf = ""
        self._trim_think_lead = starts_in_thinking
        self._trim_content_lead = False

    @property
    def in_reasoning(self) -> bool:
        return self._state == "think"

    def _consume_token_ids(self, delta_token_ids: Sequence[int]) -> List[ParsedDelta]:
        events: List[ParsedDelta] = []
        for tid in delta_token_ids:
            if (
                self._state == "detect"
                and self.open_id is not None
                and tid == self.open_id
            ):
                if self._buf and not self._buf.strip(" \t\r\n"):
                    self._buf = ""
                elif self._buf and not self.open_tag.startswith(
                    self._buf.lstrip(" \t\r\n")
                ):
                    events.append(ParsedDelta(content=self._buf))
                    self._buf = ""
                else:
                    self._buf = ""
                self._state = "think"
                self._trim_think_lead = True
            elif (
                self._state == "think"
                and self.close_id is not None
                and tid == self.close_id
            ):
                if self._buf:
                    text = (
                        self._buf.lstrip("\r\n") if self._trim_think_lead else self._buf
                    )
                    if text:
                        events.append(ParsedDelta(reasoning=text))
                    self._buf = ""
                self._state = "content"
                self._trim_think_lead = False
                self._trim_content_lead = True
        return events

    def feed(
        self,
        text: str,
        delta_token_ids: Optional[Sequence[int]] = None,
    ) -> List[ParsedDelta]:
        if not text:
            if delta_token_ids:
                return self._consume_token_ids(delta_token_ids)
            return []

        self._buf += text
        events: List[ParsedDelta] = []

        while self._buf:
            if self._state == "detect":
                ws_len = len(self._buf) - len(self._buf.lstrip(" \t\r\n"))
                rest = self._buf[ws_len:]
                if not rest:
                    break
                if rest.startswith(self.open_tag):
                    self._buf = rest[len(self.open_tag) :]
                    self._state = "think"
                    self._trim_think_lead = True
                    continue
                if self.open_tag.startswith(rest):
                    break
                self._state = "content"
                events.append(ParsedDelta(content=self._buf))
                self._buf = ""
                break

            if self._state == "think":
                if self._trim_think_lead:
                    trimmed = self._buf.lstrip("\r\n")
                    if not trimmed:
                        self._buf = ""
                        break
                    self._buf = trimmed
                    self._trim_think_lead = False

                close_idx = self._buf.find(self.close_tag)
                if close_idx != -1:
                    before = self._buf[:close_idx]
                    if before:
                        events.append(ParsedDelta(reasoning=before))
                    self._buf = self._buf[close_idx + len(self.close_tag) :]
                    self._state = "content"
                    self._trim_content_lead = True
                    continue

                keep = trailing_prefix_len(self._buf, self.close_tag)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    events.append(ParsedDelta(reasoning=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            if self._trim_content_lead:
                trimmed = self._buf.lstrip("\r\n")
                if not trimmed:
                    self._buf = ""
                    break
                self._buf = trimmed
                self._trim_content_lead = False

            events.append(ParsedDelta(content=self._buf))
            self._buf = ""
            break

        return events

    def finalize(self) -> List[ParsedDelta]:
        if not self._buf:
            return []
        text = self._buf
        self._buf = ""
        if self._state == "think":
            if self._trim_think_lead:
                text = text.lstrip("\r\n")
            return [ParsedDelta(reasoning=text)] if text else []
        return [ParsedDelta(content=text)]

    def parse_complete(self, text: str) -> Tuple[str, str]:
        return split_thinking(
            text,
            starts_in_thinking=self.starts_in_thinking,
            config=self.config,
        )
