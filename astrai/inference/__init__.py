"""Inference engine for continuous batching.

One-way layering: ``server`` -> ``engine`` -> ``core`` -> ``worker`` -> ``cache``.
Shared public contracts live in ``types.py``; internal scheduling/worker
contracts live in ``interface.py``.
"""

from astrai.inference.caps import BlockCap, LogitCap
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import Request, RequestStatus
from astrai.inference.core.scheduler import Scheduler
from astrai.inference.engine.engine import InferenceEngine, build_engine
from astrai.inference.engine.processor import InputProcessor, OutputProcessor
from astrai.inference.interface import ModelRunnerOutput, SchedulerOutput
from astrai.inference.server import get_app, run_server
from astrai.inference.types import (
    GenerationResult,
    RequestError,
    RequestFinished,
    SamplingParams,
    TokenDelta,
)
from astrai.inference.worker.model_runner import GPUModelRunner
from astrai.inference.worker.sampler import sample

__all__ = [
    "BlockCap",
    "CacheManager",
    "EngineLoop",
    "GPUModelRunner",
    "GenerationResult",
    "InferenceEngine",
    "InputProcessor",
    "LogitCap",
    "ModelRunnerOutput",
    "OutputProcessor",
    "Request",
    "RequestError",
    "RequestFinished",
    "RequestStatus",
    "SamplingParams",
    "Scheduler",
    "SchedulerOutput",
    "TokenDelta",
    "build_engine",
    "get_app",
    "run_server",
    "sample",
]
