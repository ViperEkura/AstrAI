"""Anthropic message completion response builder."""

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field

from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.parsers import (
    DEFAULT_PARSER_CONFIG,
    OutputParser,
    ParsedDelta,
    ParserConfig,
    prompt_starts_in_thinking,
)
from astrai.inference.server.sse import (
    GenContext,
    ResponseBuilder,
    StopInfo,
    sse_event,
)


class AnthropicMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]


class MessagesRequest(BaseModel):
    """Anthropic Messages API request body."""

    model: str = "astrai"
    max_tokens: int = Field(default=1024, ge=1)
    messages: List[AnthropicMessage]
    system: Optional[str] = None
    temperature: Optional[float] = Field(default=1.0, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=50, ge=1)
    stream: Optional[bool] = False
    stop_sequences: Optional[List[str]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Dict[str, Any]] = None


def _extract_text(content: Union[str, List[Dict[str, Any]]]) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _normalize_tools(
    raw_tools: Optional[List[Dict[str, Any]]],
) -> Optional[List[Dict[str, Any]]]:
    if not raw_tools:
        return None
    normalized: List[Dict[str, Any]] = []
    for tool in raw_tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            normalized.append(tool)
        elif isinstance(tool.get("name"), str):
            fn: Dict[str, Any] = {"name": tool["name"]}
            if tool.get("description") is not None:
                fn["description"] = tool["description"]
            if tool.get("input_schema") is not None:
                fn["parameters"] = tool["input_schema"]
            normalized.append({"type": "function", "function": fn})
    return normalized or None


def _parse_tool_input(arguments: str) -> Dict[str, Any]:
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return {"raw": arguments}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def _stop_reason(stop: StopInfo, *, has_tool_calls: bool = False) -> str:
    if has_tool_calls:
        return "tool_use"
    if stop.matched:
        return "stop_sequence"
    return "max_tokens" if stop.finish_reason == "length" else "end_turn"


class AnthropicResponseBuilder(ResponseBuilder):
    def __init__(self, parser_config: Optional[ParserConfig] = None) -> None:
        self._parser_config = (
            parser_config if parser_config is not None else DEFAULT_PARSER_CONFIG
        )
        self._parser = OutputParser.from_config(self._parser_config, enable_tools=False)
        self._block_index = -1
        self._open_block_kind: Optional[str] = None
        self._open_tool_index: Optional[int] = None

    def prepare(
        self, request: BaseModel, engine: InferenceEngine
    ) -> Tuple[str, GenContext, List[str]]:
        messages: List[Dict[str, str]] = []
        system = getattr(request, "system", None)
        if system:
            messages.append({"role": "system", "content": system})
        for m in request.messages:
            text = _extract_text(m.content)
            if text:
                messages.append({"role": m.role, "content": text})

        tools = _normalize_tools(getattr(request, "tools", None))
        if tools:
            prompt = engine.tokenizer.apply_chat_template(
                messages, tokenize=False, tools=tools
            )
        else:
            prompt = engine.tokenizer.apply_chat_template(messages, tokenize=False)

        tool_choice = getattr(request, "tool_choice", None)
        tool_disabled = (
            isinstance(tool_choice, dict) and tool_choice.get("type") == "none"
        )
        enable_tools = bool(tools) and not tool_disabled

        self._parser = OutputParser.from_config(
            self._parser_config,
            tokenizer=engine.tokenizer,
            starts_in_thinking=prompt_starts_in_thinking(
                prompt, self._parser_config, tokenizer=engine.tokenizer
            ),
            enable_tools=enable_tools,
        )
        self._block_index = -1
        self._open_block_kind = None
        self._open_tool_index = None

        ctx = GenContext(
            resp_id=f"msg_{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=request.model,
        )
        stop_sequences = getattr(request, "stop_sequences", None) or []
        return prompt, ctx, stop_sequences

    def _close_block(self, events: List[str]) -> None:
        if self._open_block_kind is not None:
            events.append(
                sse_event(
                    {"type": "content_block_stop", "index": self._block_index},
                    event="content_block_stop",
                )
            )
            self._open_block_kind = None
            self._open_tool_index = None

    def _ensure_block(
        self,
        kind: str,
        content_block: Dict[str, Any],
        events: List[str],
        *,
        tool_index: Optional[int] = None,
    ) -> None:
        if self._open_block_kind == kind and self._open_tool_index == tool_index:
            return
        self._close_block(events)
        self._block_index += 1
        self._open_block_kind = kind
        self._open_tool_index = tool_index
        events.append(
            sse_event(
                {
                    "type": "content_block_start",
                    "index": self._block_index,
                    "content_block": content_block,
                },
                event="content_block_start",
            )
        )

    def _format_deltas(self, deltas: List[ParsedDelta]) -> List[str]:
        events: List[str] = []
        for delta in deltas:
            if delta.reasoning:
                self._ensure_block(
                    "thinking", {"type": "thinking", "thinking": ""}, events
                )
                events.append(
                    sse_event(
                        {
                            "type": "content_block_delta",
                            "index": self._block_index,
                            "delta": {
                                "type": "thinking_delta",
                                "thinking": delta.reasoning,
                            },
                        },
                        event="content_block_delta",
                    )
                )
            if delta.content:
                self._ensure_block("text", {"type": "text", "text": ""}, events)
                events.append(
                    sse_event(
                        {
                            "type": "content_block_delta",
                            "index": self._block_index,
                            "delta": {"type": "text_delta", "text": delta.content},
                        },
                        event="content_block_delta",
                    )
                )
            for tc in delta.tool_calls:
                if tc.name is not None:
                    self._ensure_block(
                        "tool_use",
                        {"type": "tool_use", "id": tc.id, "name": tc.name, "input": {}},
                        events,
                        tool_index=tc.index,
                    )
                if tc.arguments:
                    events.append(
                        sse_event(
                            {
                                "type": "content_block_delta",
                                "index": self._block_index,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": tc.arguments,
                                },
                            },
                            event="content_block_delta",
                        )
                    )
        return events

    def format_stream_start(self, ctx: GenContext) -> List[str]:
        return [
            sse_event(
                {
                    "type": "message_start",
                    "message": {
                        "id": ctx.resp_id,
                        "type": "message",
                        "role": "assistant",
                        "model": ctx.model,
                        "content": [],
                        "usage": {"input_tokens": ctx.prompt_tokens},
                    },
                },
                event="message_start",
            )
        ]

    def format_chunk(self, token: str, **kwargs) -> List[str]:
        parsed = self._parser.feed(token, delta_token_ids=kwargs.get("delta_token_ids"))
        return self._format_deltas(parsed)

    def format_stream_end(self, ctx: GenContext, stop: StopInfo) -> List[str]:
        events = self._format_deltas(self._parser.finalize())
        self._close_block(events)
        events.append(
            sse_event(
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": _stop_reason(
                            stop, has_tool_calls=self._parser.has_tool_calls
                        ),
                        "stop_sequence": stop.matched,
                    },
                    "usage": {
                        "input_tokens": ctx.prompt_tokens,
                        "output_tokens": ctx.completion_tokens,
                    },
                },
                event="message_delta",
            )
        )
        events.append(sse_event({"type": "message_stop"}, event="message_stop"))
        return events

    def format_response(
        self, ctx: GenContext, content: str, stop: StopInfo
    ) -> Dict[str, Any]:
        parsed = self._parser.parse_complete(content)
        blocks: List[Dict[str, Any]] = []
        if parsed.reasoning:
            blocks.append({"type": "thinking", "thinking": parsed.reasoning})
        if parsed.content or (not parsed.reasoning and not parsed.tool_calls):
            blocks.append({"type": "text", "text": parsed.content})
        for tc in parsed.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": _parse_tool_input(tc.arguments),
                }
            )
        return {
            "id": ctx.resp_id,
            "type": "message",
            "role": "assistant",
            "model": ctx.model,
            "content": blocks,
            "stop_reason": _stop_reason(stop, has_tool_calls=bool(parsed.tool_calls)),
            "stop_sequence": stop.matched,
            "usage": {
                "input_tokens": ctx.prompt_tokens,
                "output_tokens": ctx.completion_tokens,
            },
        }
