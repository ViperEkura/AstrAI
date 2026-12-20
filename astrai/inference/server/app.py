"""
OpenAI / Anthropic-compatible chat completion server backed by continuous-batching inference.

Protocol-specific formatting is delegated to ``astrai.inference.server.sse``.
This module owns the FastAPI app, request/response schemas, and dependency wiring.

``app`` is lazily constructed — importing this module does NOT create a FastAPI instance.
Use :func:`get_app` to access the singleton.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException

from astrai.inference.engine.engine import InferenceEngine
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

_app_instance: Optional[FastAPI] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = app.state.server_config
    if not config.get("_test", False):
        try:
            app.state.engine = InferenceEngine.from_path(
                config["param_path"],
                config=EngineConfig(
                    max_batch_size=config.get("max_batch_size", 16),
                    max_seq_len=config.get("max_seq_len"),
                    device=config.get("device", "cuda"),
                    dtype=config.get("dtype", torch.bfloat16),
                ),
            )
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    yield
    if app.state.engine:
        app.state.engine.shutdown()
        logger.info("Inference engine shutdown complete")


router = APIRouter()


def get_app() -> FastAPI:
    """Return the singleton FastAPI instance (lazily created on first call)."""
    global _app_instance
    if _app_instance is None:
        _app_instance = FastAPI(
            title="AstrAI Inference Server",
            version="0.2.0",
            lifespan=lifespan,
        )
        _app_instance.include_router(router)
        _app_instance.state.server_config = {}
        _app_instance.state.engine = None
    return _app_instance


def _get_engine() -> InferenceEngine:
    engine = get_app().state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine


@router.get("/health")
async def health():
    app = get_app()
    return {
        "status": "ok",
        "model_loaded": app.state.engine is not None,
    }


@router.get("/stats")
async def get_stats():
    return _get_engine().get_stats()


@router.post("/v1/chat/completions")
async def chat_completion(request: ChatCompletionRequest):
    engine = _get_engine()
    handler = ProtocolHandler(request, engine, OpenAIResponseBuilder())
    return await handler.handle()


@router.post("/v1/messages")
async def create_message(request: MessagesRequest):
    engine = _get_engine()
    handler = ProtocolHandler(request, engine, AnthropicResponseBuilder())
    return await handler.handle()


def run_server(
    param_path: Path,
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    max_batch_size: int = 16,
    max_seq_len: Optional[int] = None,
):
    app = get_app()
    app.state.server_config = {
        "device": device,
        "dtype": dtype,
        "param_path": param_path,
        "max_batch_size": max_batch_size,
        "max_seq_len": max_seq_len,
    }
    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=reload,
    )
