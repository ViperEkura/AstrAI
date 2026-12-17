"""Streaming and offline parser for separating ``<think>...</think>`` blocks.

Works regardless of whether ``<think>`` / ``</think>`` are registered as single
special tokens or split across multiple BPE tokens, and regardless of whether
the chat template pre-fills ``<think>`` in the prompt.
"""

from __future__ import annotations

from typing import List, Tuple

OPEN_TAG = "<think>"
CLOSE_TAG = "</think>"


def _trailing_prefix_len(text: str, needle: str) -> int:
    """Return length of the longest suffix of *text* that is a strict prefix of *needle*."""
    max_k = min(len(text), len(needle) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(needle[:k]):
            return k
    return 0


def prompt_starts_in_thinking(prompt: str) -> bool:
    """Return True if the last turn of *prompt* has an unclosed ``<think>`` tag."""
    tail = prompt
    for marker in ("<｜im▁start｜>", "<|im_start|>"):
        idx = tail.rfind(marker)
        if idx != -1:
            tail = tail[idx + len(marker) :]
    last_open = tail.rfind(OPEN_TAG)
    if last_open == -1:
        return False
    last_close = tail.rfind(CLOSE_TAG)
    return last_open > last_close


def split_thinking(raw: str, *, starts_in_thinking: bool = False) -> Tuple[str, str]:
    """Split complete model output into ``(reasoning_content, content)``."""
    if not raw:
        return "", ""

    if starts_in_thinking:
        if CLOSE_TAG in raw:
            rc, rest = raw.split(CLOSE_TAG, 1)
            return rc.strip(), rest.lstrip("\r\n")
        return raw.strip(), ""

    stripped = raw.lstrip()
    if stripped.startswith(OPEN_TAG):
        after_open = stripped[len(OPEN_TAG) :]
        if CLOSE_TAG in after_open:
            rc, rest = after_open.split(CLOSE_TAG, 1)
            return rc.strip(), rest.lstrip("\r\n")
        return after_open.strip(), ""

    return "", raw


class ThinkingStreamParser:
    """Incremental parser yielding ``("reasoning_content" | "content", text)`` pairs."""

    def __init__(self, *, starts_in_thinking: bool = False) -> None:
        self._state = "think" if starts_in_thinking else "detect"
        self._buf = ""
        self._trim_think_lead = starts_in_thinking
        self._trim_content_lead = False

    @property
    def in_thinking(self) -> bool:
        return self._state == "think"

    def feed(self, piece: str) -> List[Tuple[str, str]]:
        if not piece:
            return []
        self._buf += piece
        events: List[Tuple[str, str]] = []

        while self._buf:
            if self._state == "detect":
                # Allow leading whitespace before an opening <think> tag.
                ws_len = len(self._buf) - len(self._buf.lstrip(" \t\r\n"))
                rest = self._buf[ws_len:]
                if not rest:
                    # Wait for non-whitespace before deciding.
                    break
                if rest.startswith(OPEN_TAG):
                    self._buf = rest[len(OPEN_TAG) :]
                    self._state = "think"
                    self._trim_think_lead = True
                    continue
                if OPEN_TAG.startswith(rest):
                    # Could still complete into <think>.
                    break
                # Confirmed plain content (no leading <think>).
                self._state = "content"
                events.append(("content", self._buf))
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

                close_idx = self._buf.find(CLOSE_TAG)
                if close_idx != -1:
                    before = self._buf[:close_idx]
                    if before:
                        events.append(("reasoning_content", before))
                    self._buf = self._buf[close_idx + len(CLOSE_TAG) :]
                    self._state = "content"
                    self._trim_content_lead = True
                    continue

                keep = _trailing_prefix_len(self._buf, CLOSE_TAG)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    events.append(("reasoning_content", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            # self._state == "content"
            if self._trim_content_lead:
                trimmed = self._buf.lstrip("\r\n")
                if not trimmed:
                    self._buf = ""
                    break
                self._buf = trimmed
                self._trim_content_lead = False

            events.append(("content", self._buf))
            self._buf = ""
            break

        return events

    def finalize(self) -> List[Tuple[str, str]]:
        if not self._buf:
            return []
        text = self._buf
        self._buf = ""
        if self._state == "think":
            return [("reasoning_content", text)]
        return [("content", text)]
