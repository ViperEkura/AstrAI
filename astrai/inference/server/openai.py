"""OpenAI chat completion response builder."""

import logging
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from fastapi import HTTPException
from pydantic import BaseModel, Field, StrictBool

from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.parsers import ParsedDelta, ParserManager
from astrai.inference.server.sse import (
    GenContext,
    ResponseBuilder,
    StopInfo,
    sse_event,
)
from astrai.inference.types import SamplingParams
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
    top_p: Optional[float] = Field(default=1.0, gt=0.0, le=1.0)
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


class OpenAIResponseBuilder(ResponseBuilder[ChatCompletionRequest]):
    def __init__(
        self,
        *,
        reasoning_parser: Optional[str] = None,
        tool_call_parser: Optional[str] = None,
    ) -> None:
        self._reasoning_parser = reasoning_parser
        self._tool_call_parser = tool_call_parser
        self._resp_id = ""
        self._model = ""
        self._created = 0
        self._parser = ParserManager.create_pipeline(
            reasoning_parser=reasoning_parser,
            tool_call_parser=None,
        )

    def build_sampling(self, request: ChatCompletionRequest) -> SamplingParams:
        return SamplingParams(
            temperature=1.0 if request.temperature is None else request.temperature,
            top_p=1.0 if request.top_p is None else request.top_p,
            top_k=50 if request.top_k is None else request.top_k,
            frequency_penalty=(
                0.0 if request.frequency_penalty is None else request.frequency_penalty
            ),
        )

    def prepare(
        self, request: ChatCompletionRequest, engine: InferenceEngine
    ) -> Tuple[str, GenContext, List[str]]:
        messages = [m.model_dump(exclude_none=True) for m in request.messages]
        tools = [t.model_dump() for t in request.tools] if request.tools else None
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
        self._created = int(time.time())

        for param, value, default in (
            ("n", request.n, 1),
            ("presence_penalty", request.presence_penalty, 0.0),
            ("logit_bias", request.logit_bias, None),
            ("user", request.user, None),
        ):
            if value is not None and value != default:
                logger.warning(
                    "ChatCompletionRequest param '%s'=%r is not supported"
                    " and will be ignored",
                    param,
                    value,
                )

        enable_tools = bool(tools) and request.tool_choice != "none"
        self._parser = ParserManager.create_pipeline(
            engine.tokenizer,
            reasoning_parser=self._reasoning_parser,
            tool_call_parser=self._tool_call_parser if enable_tools else None,
            prompt=prompt,
        )

        ctx = GenContext(
            resp_id=self._resp_id,
            created=self._created,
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
        created: Optional[int] = None,
        finish_reason: Optional[str] = None,
    ) -> str:
        ts = self._created if created is None else created
        return sse_event(
            {
                "id": self._resp_id,
                "object": "chat.completion.chunk",
                "created": ts,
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

    def _format_deltas(
        self,
        deltas: List[ParsedDelta],
        *,
        created: Optional[int] = None,
    ) -> List[str]:
        chunks: List[str] = []
        for delta in deltas:
            if delta.reasoning:
                chunks.append(
                    self._chunk({"reasoning_content": delta.reasoning}, created=created)
                )
            if delta.content:
                chunks.append(self._chunk({"content": delta.content}, created=created))
            for tc in delta.tool_calls:
                if tc.name is not None:
                    chunks.append(
                        self._chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": tc.index,
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {"name": tc.name, "arguments": ""},
                                    }
                                ]
                            },
                            created=created,
                        )
                    )
                if tc.arguments:
                    chunks.append(
                        self._chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": tc.index,
                                        "function": {"arguments": tc.arguments},
                                    }
                                ]
                            },
                            created=created,
                        )
                    )
        return chunks

    def format_chunk(self, token: str, **kwargs) -> List[str]:
        parsed = self._parser.feed(token, delta_token_ids=kwargs.get("delta_token_ids"))
        return self._format_deltas(parsed)

    def format_stream_end(self, ctx: GenContext, stop: StopInfo) -> List[str]:
        events = self._format_deltas(self._parser.finalize(), created=ctx.created)
        finish_reason = "length" if stop.finish_reason == "length" else "stop"
        if self._parser.has_tool_calls:
            finish_reason = "tool_calls"
        return events + [
            self._chunk({}, created=ctx.created, finish_reason=finish_reason),
            sse_event(
                {
                    "id": self._resp_id,
                    "object": "chat.completion.chunk",
                    "created": ctx.created,
                    "model": self._model,
                    "choices": [],
                    "usage": self._usage(ctx),
                }
            ),
        ]

    def format_response(
        self, ctx: GenContext, content: str, stop: StopInfo
    ) -> Dict[str, Any]:
        parsed = self._parser.parse_complete(content)
        message: Dict[str, Any] = {
            "role": "assistant",
            "content": (parsed.content or None)
            if parsed.tool_calls
            else parsed.content,
        }
        if parsed.reasoning:
            message["reasoning_content"] = parsed.reasoning
        finish_reason = "length" if stop.finish_reason == "length" else "stop"
        if parsed.tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in parsed.tool_calls
            ]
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
