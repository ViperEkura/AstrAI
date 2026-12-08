"""Independent SwiGLU dispatch for training and inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.kernel.swiglu import swiglu as fused_swiglu
from astrai.extension.runtime.loader import is_available
from astrai.extension.runtime.operation import (
    Backend,
    OpDispatcher,
    OpSpec,
    needs_backward,
)


def _torch_swiglu(up: Tensor, gate: Tensor) -> Tensor:
    return up * F.silu(gate)


@dataclass(frozen=True)
class SwiGLUSpec(OpSpec):
    hidden_dim: int
    layout: str

    @property
    def operation(self) -> str:
        return "swiglu"


def _cuda_supports(spec: SwiGLUSpec, up: Tensor, gate: Tensor) -> bool:
    return (
        spec.device.type == "cuda"
        and spec.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and up.shape == gate.shape
        and up.device == gate.device
        and up.dtype == gate.dtype
        and spec.layout == "contiguous"
        and is_available("swiglu")
    )


class SwiGLUDispatcher(OpDispatcher[SwiGLUSpec]):
    operation = "swiglu"
    backends = (
        Backend("cuda", fused_swiglu, _cuda_supports),
        Backend("torch", _torch_swiglu),
    )

    def build_spec(self, up: Tensor, gate: Tensor) -> SwiGLUSpec:
        return SwiGLUSpec(
            device=up.device,
            dtype=up.dtype,
            phase="train" if torch.is_grad_enabled() else "infer",
            needs_backward=needs_backward(up, gate),
            hidden_dim=up.shape[-1],
            layout="contiguous"
            if up.is_contiguous() and gate.is_contiguous()
            else "strided",
        )


_swiglu_dispatcher = SwiGLUDispatcher()


def swiglu(up: Tensor, gate: Tensor) -> Tensor:
    """Apply SiLU gating through the selected forward and autograd path."""
    return _swiglu_dispatcher.dispatch(up, gate)(up, gate)


__all__ = ["SwiGLUDispatcher", "SwiGLUSpec", "swiglu"]
