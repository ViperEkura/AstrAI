"""Streaming and offline reasoning parsers modeled after vLLM's BaseThinkingReasoningParser."""

from abc import abstractmethod
from typing import Any, List, Optional, Sequence, Tuple

from astrai.inference.parsers.base import (
    ParsedDelta,
    ParserManager,
    StreamParser,
    resolve_token_id,
    trailing_prefix_len,
)


def prompt_starts_in_thinking(
    prompt: str,
    *,
    start_token: str = "<think>",
) -> bool:
    """Return True if *prompt* ends with a prefilled opening think token."""
    return bool(start_token) and prompt.rstrip().endswith(start_token)


def split_thinking(
    raw: str,
    *,
    starts_in_thinking: bool = False,
    start_token: str = "<think>",
    end_token: str = "</think>",
) -> Tuple[str, str]:
    """Split complete model output into ``(reasoning, content)``."""
    if not raw:
        return "", ""

    if starts_in_thinking:
        if end_token in raw:
            rc, rest = raw.split(end_token, 1)
            return rc.strip(), rest.lstrip("\r\n")
        return raw.strip(), ""

    stripped = raw.lstrip()
    if stripped.startswith(start_token):
        after_open = stripped[len(start_token) :]
        if end_token in after_open:
            rc, rest = after_open.split(end_token, 1)
            return rc.strip(), rest.lstrip("\r\n")
        return after_open.strip(), ""

    return "", raw


class BaseThinkingParser(StreamParser):
    """Base tag-delimited reasoning parser resolving token IDs from *tokenizer*.

    Subclasses only declare :attr:`start_token` and :attr:`end_token`. When a
    tokenizer does not define single-token IDs for those tags (e.g. pretrained
    or BPE-split tokenizers), ``start_token_id`` / ``end_token_id`` stay
    ``None`` and parsing falls back cleanly to incremental text matching.
    """

    @property
    @abstractmethod
    def start_token(self) -> str:
        """Opening delimiter string for a reasoning block."""

    @property
    @abstractmethod
    def end_token(self) -> str:
        """Closing delimiter string for a reasoning block."""

    def __init__(
        self,
        tokenizer: Optional[Any] = None,
        *,
        starts_in_thinking: bool = False,
        prompt: Optional[str] = None,
    ) -> None:
        super().__init__(tokenizer)
        self.start_token_id = resolve_token_id(tokenizer, self.start_token)
        self.end_token_id = resolve_token_id(tokenizer, self.end_token)
        if prompt is not None and not starts_in_thinking:
            starts_in_thinking = self.prompt_starts_in_thinking(prompt)
        self.starts_in_thinking = starts_in_thinking
        self._state = "think" if starts_in_thinking else "detect"
        self._buf = ""
        self._trim_think_lead = starts_in_thinking
        self._trim_content_lead = False

    def prompt_starts_in_thinking(self, prompt: str) -> bool:
        """Return True if *prompt* ends with a prefilled :attr:`start_token`."""
        return prompt_starts_in_thinking(prompt, start_token=self.start_token)

    def prepare_from_prompt(self, prompt: str) -> None:
        if not self.starts_in_thinking and self.prompt_starts_in_thinking(prompt):
            self.starts_in_thinking = True
            self._state = "think"
            self._trim_think_lead = True

    @property
    def in_reasoning(self) -> bool:
        return self._state == "think"

    def is_reasoning_end(self, token_ids: Sequence[int]) -> bool:
        return self.end_token_id is not None and self.end_token_id in token_ids

    def _consume_token_ids(self, delta_token_ids: Sequence[int]) -> List[ParsedDelta]:
        events: List[ParsedDelta] = []
        for tid in delta_token_ids:
            if (
                self._state == "detect"
                and self.start_token_id is not None
                and tid == self.start_token_id
            ):
                if self._buf and not self._buf.strip(" \t\r\n"):
                    self._buf = ""
                elif self._buf and not self.start_token.startswith(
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
                and self.end_token_id is not None
                and tid == self.end_token_id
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
                if rest.startswith(self.start_token):
                    self._buf = rest[len(self.start_token) :]
                    self._state = "think"
                    self._trim_think_lead = True
                    continue
                if self.start_token.startswith(rest):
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

                close_idx = self._buf.find(self.end_token)
                if close_idx != -1:
                    before = self._buf[:close_idx]
                    if before:
                        events.append(ParsedDelta(reasoning=before))
                    self._buf = self._buf[close_idx + len(self.end_token) :]
                    self._state = "content"
                    self._trim_content_lead = True
                    continue

                keep = trailing_prefix_len(self._buf, self.end_token)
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

    def parse_complete(self, text: str) -> ParsedDelta:
        rc, body = split_thinking(
            text,
            starts_in_thinking=self.starts_in_thinking,
            start_token=self.start_token,
            end_token=self.end_token,
        )
        return ParsedDelta(reasoning=rc, content=body)


@ParserManager.register_reasoning("think")
class ThinkTagParser(BaseThinkingParser):
    """Reasoning parser for standard ``<think>...</think>`` tags."""

    @property
    def start_token(self) -> str:
        return "<think>"

    @property
    def end_token(self) -> str:
        return "</think>"
