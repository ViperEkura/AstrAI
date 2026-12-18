"""Unit tests for resolve_dtype, unwrap_model, and optimizer protocol checks."""

from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn

from astrai.parallel.runtime.engine import (
    CheckpointContextOptimizer,
    MasterWeightOptimizer,
    NoneExecutor,
    supports_main_grad,
)
from astrai.torch_utils import resolve_dtype, unwrap_model


def test_resolve_dtype_valid_and_prefixed():
    assert resolve_dtype("float32") is torch.float32
    assert resolve_dtype("bfloat16") is torch.bfloat16
    assert resolve_dtype("torch.float16") is torch.float16
    assert resolve_dtype("int64") is torch.int64


@pytest.mark.parametrize("bad", ["nn", "tensor", "float128", "bogus", "torch.optim"])
def test_resolve_dtype_rejects_non_dtypes(bad: str):
    with pytest.raises(ValueError, match="Unsupported torch dtype"):
        resolve_dtype(bad)


def test_unwrap_model_compile_and_ddp():
    base = nn.Linear(2, 2)

    class _FakeCompile(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self._orig_mod = mod

    class _FakeDDP(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.module = mod

    wrapped = _FakeCompile(_FakeDDP(base))
    assert unwrap_model(wrapped) is wrapped._orig_mod
    assert unwrap_model(wrapped, strip_ddp=True) is base


def test_optimizer_protocols_and_validate_optimizer():
    class _PlainOpt:
        pass

    class _DisabledOpt:
        supports_main_grad = False

    class _PrecisionOpt:
        supports_main_grad = True

        def checkpoint_context(self):
            return nullcontext()

        def master_state_dict(self, named_parameters):
            return {}

    assert not supports_main_grad(_PlainOpt())
    assert not supports_main_grad(_DisabledOpt())
    assert supports_main_grad(_PrecisionOpt())
    assert isinstance(_PrecisionOpt(), CheckpointContextOptimizer)
    assert isinstance(_PrecisionOpt(), MasterWeightOptimizer)
    assert not isinstance(_PlainOpt(), CheckpointContextOptimizer)
    assert not isinstance(_PlainOpt(), MasterWeightOptimizer)

    model = nn.Linear(2, 2, dtype=torch.bfloat16)
    executor = NoneExecutor(grad_accum_dtype="float32")
    executor._prepare_gradients(model)
    assert executor._grad_accumulator is not None
    with pytest.raises(TypeError, match="supporting main_grad"):
        executor.validate_optimizer(_PlainOpt())  # type: ignore[arg-type]
    assert executor._grad_accumulator is None

    executor._prepare_gradients(model)
    executor.validate_optimizer(_PrecisionOpt())  # type: ignore[arg-type]
    assert executor._grad_accumulator is not None
    executor._grad_accumulator.close()
