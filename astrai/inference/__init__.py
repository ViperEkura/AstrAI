"""Inference engine for continuous batching.

One-way layering: ``server`` -> ``engine`` -> ``core`` -> ``worker`` -> ``cache``.
Shared public contracts live in ``types.py``; internal scheduling/worker
contracts live in ``interface.py``.
"""

from astrai.inference.caps import BlockCap, LogitCap
from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.server import get_app, run_server
from astrai.inference.types import (
    EngineConfig,
    GenerationResult,
    RequestSpec,
    SamplingParams,
)

__all__ = [
    "BlockCap",
    "EngineConfig",
    "GenerationResult",
    "InferenceEngine",
    "LogitCap",
    "RequestSpec",
    "SamplingParams",
    "get_app",
    "run_server",
]
