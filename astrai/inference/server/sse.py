"""Orchestration layer: ProtocolHandler, GenContext, StopInfo, ResponseBuilder, SSE utils.

ProtocolHandler orchestrates the async generation loop and delegates
protocol-specific formatting to a ResponseBuilder.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple, Union

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from astrai.inference.engine.engine import InferenceEngine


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
    error_code: Optional[str] = None
    error_message: Optional[str] = None

    @property
    def is_error(self) -> bool:
        return (
            self.error_code is not None
            or self.error_message is not None
            or self.finish_reason in ("aborted", "rejected")
        )


class ResponseBuilder(ABC):
    """Interface for protocol-specific response formatting.

    A new protocol requires one concrete builder implementing 5 methods.
    """

    @abstractmethod
    def prepare(
        self, request: BaseModel, engine: InferenceEngine
    ) -> Tuple[str, GenContext, List[str]]:
        """Return (prompt, ctx, stop_sequences) for a generation request."""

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
        """SSE error event(s) emitted when generation aborts or fails."""
        message = stop.error_message or f"Generation {stop.finish_reason or 'failed'}"
        code = stop.error_code or stop.finish_reason or "server_error"
        return [
            sse_event(
                {"error": {"message": message, "type": "server_error", "code": code}},
                event="error",
            )
        ]

    @abstractmethod
    def format_response(
        self, ctx: GenContext, content: str, stop: StopInfo
    ) -> Dict[str, Any]:
        """JSON response body for non-streaming mode."""


class ProtocolHandler:
    """Orchestrates the generation loop, delegates formatting to a builder.

    Usage::

        handler = ProtocolHandler(request, engine, OpenAIResponseBuilder())
        response = await handler.handle()
    """

    def __init__(
        self, request: BaseModel, engine: InferenceEngine, builder: ResponseBuilder
    ):
        self.request = request
        self.engine = engine
        self.builder = builder

    async def handle(self) -> Union[StreamingResponse, Dict[str, Any]]:
        prompt, ctx, stop_sequences = self.builder.prepare(self.request, self.engine)
        ctx.prompt_tokens = len(self.engine.tokenizer.encode(prompt))

        try:
            agen = self.engine.generate_events(
                prompt,
                max_tokens=self.request.max_tokens,
                temperature=self.request.temperature,
                do_sample=self.request.temperature is None
                or self.request.temperature > 0,
                top_p=self.request.top_p,
                top_k=self.request.top_k,
                frequency_penalty=getattr(self.request, "frequency_penalty", 0.0),
                stop_sequences=stop_sequences,
                ensure_token_closure=True,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        if self.request.stream:
            return self._handle_stream(agen, ctx)
        else:
            return await self._handle_non_stream(agen, ctx)

    @staticmethod
    def _stop_from_chunk(chunk) -> StopInfo:
        if chunk is None:
            return StopInfo()
        return StopInfo(
            matched=chunk.stop_sequence,
            finish_reason=chunk.finish_reason,
            error_code=getattr(chunk, "error_code", None),
            error_message=getattr(chunk, "error_message", None),
        )

    def _handle_stream(
        self, agen: AsyncGenerator, ctx: GenContext
    ) -> StreamingResponse:
        async def event_stream():
            started = False
            final = None
            stream_error: Optional[StopInfo] = None
            try:
                async for chunk in agen:
                    is_terminal_error = (
                        chunk.is_final and self._stop_from_chunk(chunk).is_error
                    )
                    ctx.completion_tokens += len(chunk.delta_token_ids)
                    if not is_terminal_error and (chunk.text or chunk.delta_token_ids):
                        if not started:
                            for event in self.builder.format_stream_start(ctx):
                                yield event
                            started = True
                        for event in self.builder.format_chunk(
                            chunk.text,
                            delta_token_ids=chunk.delta_token_ids,
                        ):
                            yield event
                    if chunk.stopped or chunk.is_final:
                        final = chunk
                        break
            except Exception as exc:
                stream_error = StopInfo(
                    finish_reason="aborted",
                    error_code=type(exc).__name__,
                    error_message=str(exc),
                )
            finally:
                await agen.aclose()

            if stream_error is not None:
                for event in self.builder.format_stream_error(ctx, stream_error):
                    yield event
                return

            # Terminal facts come from the chunk's folded state (usage was
            # counted from token ids, stop was matched incrementally).
            stop = self._stop_from_chunk(final)
            if final is not None:
                ctx.prompt_tokens = final.prompt_tokens
                ctx.completion_tokens = final.completion_tokens
            if stop.is_error:
                for event in self.builder.format_stream_error(ctx, stop):
                    yield event
                return
            if not started:
                for event in self.builder.format_stream_start(ctx):
                    yield event
            for event in self.builder.format_stream_end(ctx, stop):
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

        stop = self._stop_from_chunk(final)
        if final is not None:
            ctx.prompt_tokens = final.prompt_tokens
            ctx.completion_tokens = final.completion_tokens
        if stop.is_error:
            status_code = 503 if stop.finish_reason == "rejected" else 500
            detail = (
                stop.error_message or f"Generation {stop.finish_reason or 'failed'}"
            )
            raise HTTPException(status_code=status_code, detail=detail)
        return self.builder.format_response(ctx, "".join(parts), stop)
