"""Reuse shared extension and CUDA fixtures for kernel verification tests."""

from tests.extension.conftest import _reset_dispatch_state, cuda_model
from tests.module.conftest import cuda_device

__all__ = ["_reset_dispatch_state", "cuda_device", "cuda_model"]
