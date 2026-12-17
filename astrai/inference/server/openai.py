"""OpenAI chat completion response builder."""

import logging
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from fastapi import HTTPException
from pydantic import BaseModel, Field, StrictBool

from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.server.sse import (
    GenContext,
    ResponseBuilder,
    StopInfo,
    sse_event,
)
from astrai.inference.server.thinking_parser import (
    ThinkingStreamParser,
    prompt_starts_in_thinking,
    split_thinking,
)
from astrai.inference.server.tool_parser import BaseToolParser, SimpleJsonToolParser
from astrai.tokenize.chat_template import ToolCallValidationError

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class FunctionDef(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class ToolDef(BaseModel):
    type: str = "function"
    function: FunctionDef


class ChatCompletionRequest(BaseModel):
    """OpenAI Chat Completion API request body."""

    model: str = "astrai"
    messages: List[ChatMessage]
    chat_template_kwargs: Optional[
        Dict[Literal["enable_thinking"], Optional[StrictBool]]
    ] = None
    temperature: Optional[float] = Field(default=1.0, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=50, ge=1)
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = Field(default=2048, ge=1)
    n: Optional[int] = Field(default=1, ge=1)
    presence_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    logit_bias: Optional[Dict[int, float]] = None
    user: Optional[str] = None
    tools: Optional[List[ToolDef]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = "auto"


_UNSUPPORTED_PARAMS = (
    "n",
    "presence_penalty",
    "logit_bias",
    "user",
)


def _resolve_tool_choice(
    request: BaseModel,
) -> Union[str, Dict[str, Any]]:
    tc = getattr(request, "tool_choice", None)
    if tc is None:
        return "auto"
    if isinstance(tc, str):
        return tc
    if isinstance(tc, dict):
        return tc
    return "auto"


def _resolve_tools(request: BaseModel) -> Optional[List[Dict[str, Any]]]:
    raw = getattr(request, "tools", None)
    if not raw:
        return None
    if isinstance(raw, list):
        return [t.model_dump() if hasattr(t, "model_dump") else t for t in raw]
    return None


class OpenAIResponseBuilder(ResponseBuilder):
    def prepare(
        self, request: BaseModel, engine: InferenceEngine
    ) -> Tuple[str, GenContext, List[str]]:
        messages = [m.model_dump(exclude_none=True) for m in request.messages]
        tools = _resolve_tools(request)
        try:
            prompt = engine.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                tools=tools or [],
                **(request.chat_template_kwargs or {}),
            )
        except ToolCallValidationError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        self._resp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        self._model = request.model

        for param in _UNSUPPORTED_PARAMS:
            value = getattr(request, param, None)
            fields = getattr(type(request), "model_fields", {})
            default = fields[param].default if param in fields else None
            if value is not None and value != default:
                logger.warning(
                    "ChatCompletionRequest param '%s'=%r is not supported"
                    " and will be ignored",
                    param,
                    value,
                )

        self._parser: Optional[BaseToolParser] = None
        if tools:
            tool_choice = _resolve_tool_choice(request)
            self._parser = SimpleJsonToolParser(tools=tools, tool_choice=tool_choice)
        self._starts_in_thinking = prompt_starts_in_thinking(prompt)
        self._thinking_parser = ThinkingStreamParser(
            starts_in_thinking=self._starts_in_thinking
        )
        self._content_started = False
        self._body = ""

        ctx = GenContext(
            resp_id=self._resp_id,
            created=int(time.time()),
            model=self._model,
        )
        stop = request.stop
        stop_sequences = (
            [] if stop is None else [stop] if isinstance(stop, str) else stop
        )
        return prompt, ctx, stop_sequences

    def _chunk(
        self,
        delta: Dict[str, Any],
        *,
        created: int = 0,
        finish_reason: Optional[str] = None,
    ) -> str:
        return sse_event(
            {
                "id": self._resp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self._model,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason}
                ],
            }
        )

    @staticmethod
    def _usage(ctx: GenContext) -> Dict[str, int]:
        return {
            "prompt_tokens": ctx.prompt_tokens,
            "completion_tokens": ctx.completion_tokens,
            "total_tokens": ctx.prompt_tokens + ctx.completion_tokens,
        }

    def format_stream_start(self, ctx: GenContext) -> List[str]:
        return [self._chunk({"role": "assistant"}, created=ctx.created)]

    def _emit_parsed_events(
        self,
        parsed_events: List[Tuple[str, str]],
        *,
        created: int = 0,
        **kwargs,
    ) -> List[str]:
        events: List[str] = []
        for kind, text in parsed_events:
            if not text:
                continue
            if kind == "reasoning_content":
                events.append(self._chunk({"reasoning_content": text}, created=created))
            elif self._parser is not None:
                self._body += text
                events.extend(self._format_tool_chunk(**kwargs))
            else:
                events.append(self._chunk({"content": text}, created=created))
        return events

    def format_chunk(self, token: str, **kwargs) -> List[str]:
        parsed = self._thinking_parser.feed(token)
        return self._emit_parsed_events(parsed, **kwargs)

    def _format_tool_chunk(self, **kwargs) -> List[str]:
        deltas = self._parser.feed(
            self._body,
            delta_token_ids=kwargs.get("delta_token_ids"),
        )
        events: List[str] = []
        for d in deltas:
            for key in ("content", "tool_calls"):
                if key in d:
                    if not self._content_started:
                        events.append(self._chunk({"role": "assistant"}))
                        self._content_started = True
                    events.append(self._chunk({key: d[key]}))
                    break
        return events

    def format_stream_end(self, ctx: GenContext, stop: StopInfo) -> List[str]:
        events: List[str] = self._emit_parsed_events(
            self._thinking_parser.finalize(), created=ctx.created
        )
        if self._parser is not None:
            for d in self._parser.finalize(self._body):
                if "content" in d:
                    events.append(
                        self._chunk({"content": d["content"]}, created=ctx.created)
                    )
        finish_reason = "length" if stop.finish_reason == "length" else "stop"
        if self._parser is not None and self._parser.has_tool_calls:
            finish_reason = "tool_calls"
        return events + [
            self._chunk({}, created=ctx.created, finish_reason=finish_reason),
            sse_event(self._usage(ctx)),
        ]

    def format_response(
        self, ctx: GenContext, content: str, stop: StopInfo
    ) -> Dict[str, Any]:
        reasoning_content, final_content = split_thinking(
            content, starts_in_thinking=self._starts_in_thinking
        )
        message: Dict[str, Any] = {"role": "assistant", "content": final_content}
        if reasoning_content:
            message["reasoning_content"] = reasoning_content
        finish_reason = "length" if stop.finish_reason == "length" else "stop"
        if self._parser is not None:
            parsed = self._parser.parse_complete(final_content)
            if parsed and parsed.get("tool_calls"):
                message["content"] = parsed.get("content")
                message["tool_calls"] = parsed["tool_calls"]
                finish_reason = "tool_calls"
        return {
            "id": self._resp_id,
            "object": "chat.completion",
            "created": ctx.created,
            "model": self._model,
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            "usage": self._usage(ctx),
        }
