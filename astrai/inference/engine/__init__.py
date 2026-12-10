"""Frontend layer (vLLM: API process — AsyncLLM, Input/OutputProcessor).

Everything that faces the user: the engine facade, request-id minting,
tokenization, detokenization/stop handling, the output-event contract and
direct engine-core calls.  Frontend code never touches KV state or
model tensors directly.
"""

from astrai.inference.engine.engine import InferenceEngine, build_engine
from astrai.inference.engine.processor import InputProcessor, OutputProcessor

__all__ = [
    "InferenceEngine",
    "InputProcessor",
    "OutputProcessor",
    "build_engine",
]
