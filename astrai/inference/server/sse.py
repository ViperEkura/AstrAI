"""Orchestration layer: ProtocolHandler, GenContext, StopInfo, ResponseBuilder, SSE utils.

ProtocolHandler orchestrates the async generation loop and delegates
protocol-specific formatting to a ResponseBuilder.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import (
    Any,
    AsyncGenerator,
    Dict,
    Generic,
    List,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.types import SamplingParams


def sse_event(data: Dict[str, Any], event: Optional[str] = None) -> str:
    lines: List[str] = []
    if event:
        lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data, ensure_ascii=False)}")
    # The SSE spec dispatches an event only at a blank line, so the frame
    # must end with "\n\n" (a single trailing newline keeps clients waiting
    # and concatenates consecutive events into one corrupt payload).
    return "\n".join(lines) + "\n\n"


@dataclass
class GenContext:
    """Per-generation metadata passed to builder format methods."""

    resp_id: str
    created: int
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class StopInfo:
    """Terminal metadata; body has already been trimmed by OutputProcessor."""

    matched: Optional[str] = None
    finish_reason: Optional[str] = None
    error_message: Optional[str] = None

    @property
    def is_error(self) -> bool:
        # Aborted, rejected, cancelled, or explicit error terminals must
        # surface as errors instead of masquerading as a normal stop/end_turn.
        return self.finish_reason in ("aborted", "rejected", "cancelled", "error")


ReqT = TypeVar("ReqT", bound=BaseModel)


class ResponseBuilder(ABC, Generic[ReqT]):
    """Interface for protocol-specific response formatting.

    A new protocol requires one concrete builder implementing 5 methods.
    """

    @abstractmethod
    def prepare(
        self, request: ReqT, engine: InferenceEngine
    ) -> Tuple[str, GenContext, List[str]]:
        """Return (prompt, ctx, stop_sequences) for a generation request."""

    @abstractmethod
    def build_sampling(self, request: ReqT) -> SamplingParams:
        """Extract typed :class:`SamplingParams` from the protocol request."""

    @abstractmethod
    def format_stream_start(self, ctx: GenContext) -> List[str]:
        """SSE events that open the stream."""

    @abstractmethod
    def format_chunk(self, token: str, **kwargs) -> List[str]:
        """SSE events for a single generated token.

        ``delta_token_ids`` contains new token IDs
        since the previous chunk, including tokens that decoded to no text.
        Returns a list of SSE event strings (may be empty).
        """

    @abstractmethod
    def format_stream_end(self, ctx: GenContext, stop: StopInfo) -> List[str]:
        """SSE events that close the stream."""

    def format_stream_error(self, ctx: GenContext, stop: StopInfo) -> List[str]:
        """SSE events reporting an engine-side abort or rejection mid-stream."""
        return [
            sse_event(
                {
                    "error": {
                        "message": stop.error_message
                        or f"Generation {stop.finish_reason}",
                        "type": "server_error",
                        "code": stop.finish_reason,
                    }
                }
            )
        ]

    @abstractmethod
    def format_response(
        self, ctx: GenContext, content: str, stop: StopInfo
    ) -> Dict[str, Any]:
        """JSON response body for non-streaming mode."""


class ProtocolHandler(Generic[ReqT]):
    """Orchestrates the generation loop, delegates formatting to a builder.

    Usage::

        handler = ProtocolHandler(request, engine, OpenAIResponseBuilder())
        response = await handler.handle()
    """

    def __init__(
        self, request: ReqT, engine: InferenceEngine, builder: ResponseBuilder[ReqT]
    ):
        self.request = request
        self.engine = engine
        self.builder = builder

    async def handle(self) -> Union[StreamingResponse, Dict[str, Any]]:
        prompt, ctx, stop_sequences = self.builder.prepare(self.request, self.engine)
        encoded = self.engine.tokenizer.encode(prompt)
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        ctx.prompt_tokens = len(encoded)
        if isinstance(encoded, (list, tuple)) and ctx.prompt_tokens == 0:
            raise HTTPException(
                status_code=400,
                detail="Prompt encoded to zero tokens",
            )

        try:
            sampling = self.builder.build_sampling(self.request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        agen = self.engine.stream(
            prompt,
            sampling=sampling,
            max_tokens=self.request.max_tokens,
            stop_sequences=stop_sequences,
            ensure_token_closure=True,
        )

        if self.request.stream:
            return self._handle_stream(agen, ctx)
        else:
            return await self._handle_non_stream(agen, ctx)

    def _handle_stream(
        self, agen: AsyncGenerator, ctx: GenContext
    ) -> StreamingResponse:
        async def event_stream():
            for event in self.builder.format_stream_start(ctx):
                yield event

            final = None
            try:
                async for chunk in agen:
                    ctx.completion_tokens += len(chunk.delta_token_ids)
                    if chunk.text or chunk.delta_token_ids:
                        for event in self.builder.format_chunk(
                            chunk.text,
                            delta_token_ids=chunk.delta_token_ids,
                        ):
                            yield event
                    if chunk.stopped or chunk.is_final:
                        final = chunk
                        break
            finally:
                await agen.aclose()

            # Terminal facts come from the chunk's folded state (usage was
            # counted from token ids, stop was matched incrementally).
            if final is not None:
                stop = StopInfo(
                    matched=final.stop_sequence,
                    finish_reason=final.finish_reason,
                    error_message=final.error_message,
                )
                ctx.prompt_tokens = final.prompt_tokens
                ctx.completion_tokens = final.completion_tokens
            else:
                stop = StopInfo()
            terminal_events = (
                self.builder.format_stream_error(ctx, stop)
                if stop.is_error
                else self.builder.format_stream_end(ctx, stop)
            )
            for event in terminal_events:
                yield event
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    async def _handle_non_stream(
        self, agen: AsyncGenerator, ctx: GenContext
    ) -> Dict[str, Any]:
        parts = []
        final = None

        try:
            async for chunk in agen:
                parts.append(chunk.text)
                ctx.completion_tokens += len(chunk.delta_token_ids)
                if chunk.stopped or chunk.is_final:
                    final = chunk
                    break
        finally:
            await agen.aclose()

        stop = (
            StopInfo(
                matched=final.stop_sequence,
                finish_reason=final.finish_reason,
                error_message=final.error_message,
            )
            if final is not None
            else StopInfo()
        )
        if final is not None:
            ctx.prompt_tokens = final.prompt_tokens
            ctx.completion_tokens = final.completion_tokens
        if stop.is_error:
            status_code = 503 if stop.finish_reason == "rejected" else 500
            raise HTTPException(
                status_code=status_code,
                detail=stop.error_message or f"Generation {stop.finish_reason}",
            )
        return self.builder.format_response(ctx, "".join(parts), stop)
