"""OpenAI / Anthropic-compatible chat completion server.

Uses a FastAPI application factory (:func:`create_app`) with per-app state and
``Depends`` injection — no module-global singleton and no test flags in
production lifecycle code.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Union

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request

from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.parsers import DEFAULT_PARSER_CONFIG, ParserConfig
from astrai.inference.server.anthropic import (
    AnthropicResponseBuilder,
    MessagesRequest,
)
from astrai.inference.server.openai import (
    ChatCompletionRequest,
    OpenAIResponseBuilder,
)
from astrai.inference.server.sse import ProtocolHandler
from astrai.inference.types import EngineConfig

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_engine(request: Request) -> InferenceEngine:
    engine = request.app.state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine


def _get_parser_config(request: Request) -> ParserConfig:
    return request.app.state.parser_config


@router.get("/health")
async def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": request.app.state.engine is not None,
    }


@router.get("/stats")
async def get_stats(engine: InferenceEngine = Depends(_get_engine)):
    return engine.get_stats()


@router.post("/v1/chat/completions")
async def chat_completion(
    request: ChatCompletionRequest,
    engine: InferenceEngine = Depends(_get_engine),
    parser_config: ParserConfig = Depends(_get_parser_config),
):
    handler = ProtocolHandler(
        request, engine, OpenAIResponseBuilder(parser_config=parser_config)
    )
    return await handler.handle()


@router.post("/v1/messages")
async def create_message(
    request: MessagesRequest,
    engine: InferenceEngine = Depends(_get_engine),
    parser_config: ParserConfig = Depends(_get_parser_config),
):
    handler = ProtocolHandler(
        request, engine, AnthropicResponseBuilder(parser_config=parser_config)
    )
    return await handler.handle()


def create_app(
    *,
    engine: Optional[InferenceEngine] = None,
    param_path: Optional[Union[str, Path]] = None,
    engine_config: Optional[EngineConfig] = None,
    parser_config: Optional[ParserConfig] = None,
) -> FastAPI:
    """Create a FastAPI server instance with explicit dependency ownership.

    - Passing ``engine`` injects a caller-owned engine (not shut down by lifespan).
    - Passing ``param_path`` lets lifespan load and shut down the engine.
    - Passing neither creates an unloaded app (e.g. for unit tests or delayed wiring).
    """
    if engine is not None and param_path is not None:
        raise ValueError("Pass either 'engine' or 'param_path', not both")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_engine = False
        if app.state.engine is None and param_path is not None:
            try:
                app.state.engine = InferenceEngine.from_path(
                    param_path,
                    config=engine_config,
                )
                owns_engine = True
            except Exception as exc:
                logger.error("Failed to load model: %s", exc)
                raise
        try:
            yield
        finally:
            if owns_engine and app.state.engine is not None:
                app.state.engine.shutdown()
                app.state.engine = None
                logger.info("Inference engine shutdown complete")

    app = FastAPI(
        title="AstrAI Inference Server",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.parser_config = (
        parser_config if parser_config is not None else DEFAULT_PARSER_CONFIG
    )
    app.include_router(router)
    return app


def run_server(
    param_path: Union[str, Path],
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False,
    engine_config: Optional[EngineConfig] = None,
    parser_config: Optional[ParserConfig] = None,
) -> None:
    app = create_app(
        param_path=param_path,
        engine_config=engine_config,
        parser_config=parser_config,
    )
    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=reload,
    )
