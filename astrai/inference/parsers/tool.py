"""Streaming and offline tool-call parsers backed by ``pydantic_core`` (Rust jiter)."""

import json
import re
import uuid
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence, Tuple

import pydantic_core

from astrai.config.inference_config import DEFAULT_PARSER_CONFIG, ParserConfig
from astrai.inference.parsers.events import ParsedDelta, ToolCallDelta
from astrai.inference.parsers.thinking import resolve_token_id, trailing_prefix_len

_POSSIBLE_NAME_PREFIX_RE = re.compile(r'^\s*"?(?:n|na|nam|name)?"?\s*:?\s*$')


class _JsonBraceTracker:
    """O(len(chunk)) incremental brace/string tracker for a single JSON object."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.depth = 0
        self.in_string = False
        self.escape = False
        self.started = False
        self.closed = False

    def advance(self, chunk: str) -> int:
        """Advance through *chunk*, stopping immediately when the object closes.

        Returns the number of characters consumed from *chunk*.
        """
        for idx, ch in enumerate(chunk):
            if self.escape:
                self.escape = False
                continue
            if self.in_string:
                if ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
                continue
            if ch == '"':
                self.in_string = True
            elif ch == "{":
                self.depth += 1
                self.started = True
            elif ch == "}":
                self.depth -= 1
                if self.started and self.depth == 0:
                    self.closed = True
                    return idx + 1
        return len(chunk)


def _scan_container(text: str, start: int) -> Tuple[int, bool]:
    """Scan a JSON ``{...}`` or ``[...]`` value starting at *start*."""
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in ("{", "["):
            depth += 1
        elif ch in ("}", "]"):
            depth -= 1
            if depth == 0:
                return idx + 1, True
    return len(text), False


def _scan_json_string_end(text: str, start: int) -> Optional[int]:
    """Return index of closing quote for a JSON string starting at *start*, or None."""
    escape = False
    for idx in range(start + 1, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
        elif ch == '"':
            return idx
    return None


def _find_arguments_value_start(json_str: str) -> Optional[int]:
    """Return the index of the top-level ``"arguments"`` value in *json_str*."""
    n = len(json_str)
    i = 0
    while i < n and json_str[i].isspace():
        i += 1
    if i >= n or json_str[i] != "{":
        return None
    i += 1

    while i < n:
        while i < n and (json_str[i].isspace() or json_str[i] == ","):
            i += 1
        if i >= n or json_str[i] == "}" or json_str[i] != '"':
            return None
        key_end = _scan_json_string_end(json_str, i)
        if key_end is None:
            return None
        is_args = json_str[i : key_end + 1] == '"arguments"'
        i = key_end + 1
        while i < n and json_str[i].isspace():
            i += 1
        if i >= n or json_str[i] != ":":
            return None
        i += 1
        while i < n and json_str[i].isspace():
            i += 1
        if i >= n:
            return None
        if is_args:
            return i
        ch = json_str[i]
        if ch == '"':
            val_end = _scan_json_string_end(json_str, i)
            if val_end is None:
                return None
            i = val_end + 1
        elif ch in ("{", "["):
            val_end, closed = _scan_container(json_str, i)
            if not closed:
                return None
            i = val_end
        else:
            while i < n and json_str[i] not in (",", "}") and not json_str[i].isspace():
                i += 1
    return None


def _parse_json(raw: str, *, allow_partial: str) -> Optional[Any]:
    try:
        return pydantic_core.from_json(raw, allow_partial=allow_partial)
    except ValueError:
        return None


def _extract_call_fields(
    json_str: str, *, complete: bool
) -> Tuple[Optional[str], str, bool]:
    """Extract ``(name, arguments_str, valid)`` from a complete or partial tool JSON."""
    if complete:
        parsed = _parse_json(json_str, allow_partial="off")
        if not isinstance(parsed, dict):
            return None, "", False
        name = parsed.get("name")
        if not isinstance(name, str) or not name:
            return None, "", False
        if "arguments" not in parsed:
            return name, "", True
        raw_args = parsed["arguments"]
        if isinstance(raw_args, str):
            return name, raw_args, True
        val_start = _find_arguments_value_start(json_str)
        if val_start is not None and json_str[val_start] in ("{", "["):
            val_end, closed = _scan_container(json_str, val_start)
            if closed:
                return name, json_str[val_start:val_end], True
        return name, json.dumps(raw_args, ensure_ascii=False), True

    # Streaming: use allow_partial="on" so "name" is only returned once its
    # closing quote arrives (never emitting a truncated function name).
    parsed_strict = _parse_json(json_str, allow_partial="on")
    if not isinstance(parsed_strict, dict):
        return None, "", False
    name = parsed_strict.get("name")
    if not isinstance(name, str) or not name:
        return None, "", False

    val_start = _find_arguments_value_start(json_str)
    if val_start is None or val_start >= len(json_str):
        return name, "", True

    first = json_str[val_start]
    if first == '"':
        parsed_str = _parse_json(json_str, allow_partial="trailing-strings")
        if isinstance(parsed_str, dict) and isinstance(
            parsed_str.get("arguments"), str
        ):
            return name, parsed_str["arguments"], True
        return name, "", True

    if first in ("{", "["):
        val_end, closed = _scan_container(json_str, val_start)
        if closed:
            return name, json_str[val_start:val_end], True
        return name, json_str[val_start:].rstrip(), True

    if "arguments" in parsed_strict:
        return name, json.dumps(parsed_strict["arguments"], ensure_ascii=False), True
    return name, "", True


class ToolParser(ABC):
    """Abstract incremental + offline tool-call parser."""

    @property
    @abstractmethod
    def has_tool_calls(self) -> bool:
        """True if at least one tool call has been detected in the stream."""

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
    def parse_complete(self, text: str) -> Tuple[str, Tuple[ToolCallDelta, ...]]:
        """Parse complete model output into ``(content, tool_calls)``."""


class JsonToolParser(ToolParser):
    """O(1)-buffered JSON tool-call parser supporting tagged and bare JSON calls.

    - ``allow_bare_json=True`` (``"json"``): parses both ``<tool_call>{...}</tool_call>``
      and bare ``{"name": "...", "arguments": ...}`` objects.
    - ``allow_bare_json=False`` (``"hermes"``): parses ``<tool_call>{...}</tool_call>``
      blocks only, passing bare prose braces through without buffering.
    """

    def __init__(
        self,
        config: Optional[ParserConfig] = None,
        *,
        tokenizer: Optional[Any] = None,
        open_id: Optional[int] = None,
        close_id: Optional[int] = None,
        allow_bare_json: Optional[bool] = None,
    ) -> None:
        self.config = config if config is not None else DEFAULT_PARSER_CONFIG
        self.open_tag = self.config.tool_call_start_token
        self.close_tag = self.config.tool_call_end_token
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
        self.allow_bare_json = (
            self.config.allow_bare_json if allow_bare_json is None else allow_bare_json
        )

        self._state = "plain"
        self._plain_buf = ""
        self._raw_prefix = ""
        self._tag_ws = ""
        self._call_buf = ""
        self._close_buf = ""
        self._tracker = _JsonBraceTracker()

        self._call_index = 0
        self._call_id = ""
        self._start_emitted = False
        self._args_emitted = 0
        self._has_tool_calls = False
        self._seen_bare_tool_call = False

    @property
    def has_tool_calls(self) -> bool:
        return self._has_tool_calls

    def _reset_current_call(self) -> None:
        self._call_buf = ""
        self._raw_prefix = ""
        self._tag_ws = ""
        self._close_buf = ""
        self._tracker.reset()
        self._call_id = ""
        self._start_emitted = False
        self._args_emitted = 0

    def _emit_content(self, text: str, events: List[ParsedDelta]) -> None:
        if text and not self._seen_bare_tool_call:
            events.append(ParsedDelta(content=text))

    def _emit_call_progress(
        self,
        name: str,
        args: str,
        *,
        bare: bool,
        events: List[ParsedDelta],
    ) -> None:
        emitted_start = False
        if not self._start_emitted:
            self._call_id = f"call_{uuid.uuid4().hex[:12]}"
            self._start_emitted = True
            self._has_tool_calls = True
            if bare:
                self._seen_bare_tool_call = True
            emitted_start = True
        diff = ""
        if len(args) > self._args_emitted:
            diff = args[self._args_emitted :]
            self._args_emitted = len(args)
        if emitted_start:
            events.append(
                ParsedDelta(
                    tool_calls=(
                        ToolCallDelta(
                            index=self._call_index,
                            id=self._call_id,
                            name=name,
                            arguments=diff,
                        ),
                    )
                )
            )
        elif diff:
            events.append(
                ParsedDelta(
                    tool_calls=(ToolCallDelta(index=self._call_index, arguments=diff),)
                )
            )

    def _consume_token_ids(self, delta_token_ids: Sequence[int]) -> List[ParsedDelta]:
        events: List[ParsedDelta] = []
        for tid in delta_token_ids:
            if (
                self._state == "plain"
                and self.open_id is not None
                and tid == self.open_id
            ):
                if self._plain_buf:
                    self._emit_content(self._plain_buf, events)
                    self._plain_buf = ""
                self._reset_current_call()
                self._state = "tag_open"
            elif (
                self._state == "tag_close"
                and self.close_id is not None
                and tid == self.close_id
            ):
                self._close_buf = ""
                self._state = "plain"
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

        events: List[ParsedDelta] = []
        pending = text

        while pending:
            if self._state == "plain":
                self._plain_buf += pending
                pending = ""

                tag_idx = self._plain_buf.find(self.open_tag) if self.open_tag else -1
                brace_idx = self._plain_buf.find("{") if self.allow_bare_json else -1

                trigger_tag = tag_idx != -1 and (brace_idx == -1 or tag_idx < brace_idx)
                trigger_brace = brace_idx != -1 and not trigger_tag

                if trigger_tag:
                    self._emit_content(self._plain_buf[:tag_idx], events)
                    pending = self._plain_buf[tag_idx + len(self.open_tag) :]
                    self._plain_buf = ""
                    self._reset_current_call()
                    self._raw_prefix = self.open_tag
                    self._state = "tag_open"
                    continue

                if trigger_brace:
                    self._emit_content(self._plain_buf[:brace_idx], events)
                    pending = self._plain_buf[brace_idx:]
                    self._plain_buf = ""
                    self._reset_current_call()
                    self._state = "bare_json"
                    continue

                keep = (
                    trailing_prefix_len(self._plain_buf, self.open_tag)
                    if self.open_tag
                    else 0
                )
                emit_len = len(self._plain_buf) - keep
                if emit_len > 0:
                    self._emit_content(self._plain_buf[:emit_len], events)
                    self._plain_buf = self._plain_buf[emit_len:]
                break

            if self._state == "tag_open":
                self._tag_ws += pending
                pending = ""
                stripped = self._tag_ws.lstrip()
                if not stripped:
                    break
                ws_len = len(self._tag_ws) - len(stripped)
                if stripped[0] == "{":
                    self._raw_prefix += self._tag_ws[:ws_len]
                    self._tag_ws = ""
                    self._state = "tag_json"
                    pending = stripped
                    continue
                self._emit_content(self._raw_prefix, events)
                pending = self._tag_ws
                self._reset_current_call()
                self._state = "plain"
                continue

            if self._state == "tag_json":
                consumed = self._tracker.advance(pending)
                self._call_buf += pending[:consumed]
                pending = pending[consumed:]

                if self._tracker.closed:
                    name, args, valid = _extract_call_fields(
                        self._call_buf, complete=True
                    )
                    if valid and name is not None:
                        self._emit_call_progress(name, args, bare=False, events=events)
                        self._call_index += 1
                        self._reset_current_call()
                        self._state = "tag_close"
                    else:
                        if not self._start_emitted:
                            self._emit_content(
                                self._raw_prefix + self._call_buf, events
                            )
                        self._reset_current_call()
                        self._state = "plain"
                    continue

                if '"name"' in self._call_buf:
                    name, args, valid = _extract_call_fields(
                        self._call_buf, complete=False
                    )
                    if valid and name is not None:
                        self._emit_call_progress(name, args, bare=False, events=events)
                break

            if self._state == "tag_close":
                self._close_buf += pending
                pending = ""
                stripped = self._close_buf.lstrip()
                if not stripped:
                    break
                if self.close_tag and stripped.startswith(self.close_tag):
                    pending = stripped[len(self.close_tag) :]
                    self._close_buf = ""
                    self._state = "plain"
                    continue
                if self.close_tag and self.close_tag.startswith(stripped):
                    break
                pending = self._close_buf
                self._close_buf = ""
                self._state = "plain"
                continue

            # self._state == "bare_json"
            consumed = self._tracker.advance(pending)
            self._call_buf += pending[:consumed]
            pending = pending[consumed:]

            if self._tracker.closed:
                name, args, valid = _extract_call_fields(self._call_buf, complete=True)
                if valid and name is not None:
                    self._emit_call_progress(name, args, bare=True, events=events)
                    self._call_index += 1
                    self._reset_current_call()
                    self._state = "plain"
                else:
                    if not self._start_emitted:
                        self._emit_content(self._call_buf[0], events)
                        pending = self._call_buf[1:] + pending
                    self._reset_current_call()
                    self._state = "plain"
                continue

            if not self._start_emitted:
                inner = self._call_buf[1:]
                if (
                    inner
                    and '"name"' not in self._call_buf
                    and _POSSIBLE_NAME_PREFIX_RE.match(inner) is None
                ):
                    self._emit_content(self._call_buf[0], events)
                    pending = self._call_buf[1:] + pending
                    self._reset_current_call()
                    self._state = "plain"
                    continue

            if '"name"' in self._call_buf:
                name, args, valid = _extract_call_fields(self._call_buf, complete=False)
                if valid and name is not None:
                    self._emit_call_progress(name, args, bare=True, events=events)

        return events

    def finalize(self) -> List[ParsedDelta]:
        events: List[ParsedDelta] = []
        if self._state == "plain":
            if self._plain_buf:
                self._emit_content(self._plain_buf, events)
                self._plain_buf = ""
        elif self._state == "tag_open":
            self._emit_content(self._raw_prefix + self._tag_ws, events)
            self._reset_current_call()
            self._state = "plain"
        elif self._state in ("tag_json", "bare_json"):
            if not self._start_emitted:
                self._emit_content(self._raw_prefix + self._call_buf, events)
            self._reset_current_call()
            self._state = "plain"
        elif self._state == "tag_close":
            self._close_buf = ""
            self._state = "plain"
        return events

    def parse_complete(self, text: str) -> Tuple[str, Tuple[ToolCallDelta, ...]]:
        if not text:
            return "", ()

        calls: List[ToolCallDelta] = []
        content_parts: List[str] = []
        seen_bare = False
        pos = 0
        n = len(text)

        while pos < n:
            tag_idx = text.find(self.open_tag, pos) if self.open_tag else -1
            brace_idx = text.find("{", pos) if self.allow_bare_json else -1

            if tag_idx == -1 and brace_idx == -1:
                if not seen_bare:
                    content_parts.append(text[pos:])
                break

            use_tag = tag_idx != -1 and (brace_idx == -1 or tag_idx < brace_idx)
            if use_tag:
                after_open = tag_idx + len(self.open_tag)
                json_start = after_open
                while json_start < n and text[json_start].isspace():
                    json_start += 1
                if json_start < n and text[json_start] == "{":
                    json_end, closed = _scan_container(text, json_start)
                    if closed:
                        name, args, valid = _extract_call_fields(
                            text[json_start:json_end], complete=True
                        )
                        if valid and name is not None:
                            if not seen_bare:
                                content_parts.append(text[pos:tag_idx])
                            calls.append(
                                ToolCallDelta(
                                    index=len(calls),
                                    id=f"call_{uuid.uuid4().hex[:12]}",
                                    name=name,
                                    arguments=args,
                                )
                            )
                            end_pos = json_end
                            tail = text[json_end:]
                            stripped = tail.lstrip()
                            if self.close_tag and stripped.startswith(self.close_tag):
                                end_pos += (
                                    len(tail) - len(stripped) + len(self.close_tag)
                                )
                            pos = end_pos
                            continue
                if not seen_bare:
                    content_parts.append(text[pos:after_open])
                pos = after_open
                continue

            # Bare JSON candidate
            json_end, closed = _scan_container(text, brace_idx)
            if closed:
                name, args, valid = _extract_call_fields(
                    text[brace_idx:json_end], complete=True
                )
                if valid and name is not None:
                    if not seen_bare:
                        content_parts.append(text[pos:brace_idx])
                    seen_bare = True
                    calls.append(
                        ToolCallDelta(
                            index=len(calls),
                            id=f"call_{uuid.uuid4().hex[:12]}",
                            name=name,
                            arguments=args,
                        )
                    )
                    pos = json_end
                    continue
            if not seen_bare:
                content_parts.append(text[pos : brace_idx + 1])
            pos = brace_idx + 1

        if not calls:
            return text, ()
        return "".join(content_parts).strip(), tuple(calls)
