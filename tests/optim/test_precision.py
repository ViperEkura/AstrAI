"""Single-device FP32-master precision wrapper and PrecisionConfig validation tests."""

import copy
import io
import json
from dataclasses import asdict

import pytest
import torch
from torch import nn

from astrai.config import (
    ComponentSpec,
    DPConfig,
    ParallelConfig,
    PrecisionConfig,
    TrainConfig,
)
from astrai.model.components.linear import Linear
from astrai.optimization.optimizer import OptimizerFactory
from astrai.optimization.optimizer.precision import PrecisionOptimizer
from astrai.parallel.runtime.parallelizer import validate_parallel_plan
from astrai.trainer.components import (
    build_optimizer_component,
    load_optimizer_state_dict,
)
from tests.support.capabilities import skip_no_cuda


class PrecisionModel(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.matrix = nn.Parameter(torch.full((8, 8), 0.02, dtype=dtype))
        self.norm = nn.Parameter(torch.ones(8, dtype=dtype))
        self.embed = nn.Embedding(8, 8, dtype=dtype)
        self.lm_head = nn.Linear(8, 8, bias=False, dtype=dtype)


def test_sub_ulp_updates_and_decay_survive_restart():
    model = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    optimizer = PrecisionOptimizer(torch.optim.SGD([model], lr=1e-5, weight_decay=0.1))
    reference = nn.Parameter(model.float())
    expected = torch.optim.SGD([reference], lr=1e-5, weight_decay=0.1)
    direct = model.detach().clone()
    for step in range(600):
        model.grad = torch.ones_like(model)
        reference.grad = torch.ones_like(reference)
        optimizer.step()
        expected.step()
        direct.mul_(1 - 1e-6).add_(-1e-5)
        if step == 299:
            payload = io.BytesIO()
            torch.save(optimizer.state_dict(), payload)
            payload.seek(0)
            saved = torch.load(payload, weights_only=True)
            restored = nn.Parameter(model.clone())
            optimizer = PrecisionOptimizer(
                torch.optim.SGD([restored], lr=1e-5, weight_decay=0.1)
            )
            optimizer.load_state_dict(saved)
            model = restored
    torch.testing.assert_close(
        optimizer.state_dict()["master_params"][0], reference, atol=0, rtol=0
    )
    torch.testing.assert_close(model, reference.bfloat16(), atol=0, rtol=0)
    assert torch.all(direct == 1)
    assert torch.all(model < 1)


@pytest.mark.parametrize("reuse_buffers", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=[pytest.mark.cuda, skip_no_cuda]),
    ],
)
def test_muon_and_adam_keep_fp32_state_and_resume(reuse_buffers, device):
    torch.manual_seed(9)
    model = PrecisionModel(torch.bfloat16).to(device)
    model.norm = nn.Parameter(model.norm.float())
    reference = copy.deepcopy(model).float()
    kwargs = dict(lr=2e-5, weight_decay=0.1, reuse_ns_buffers=reuse_buffers)
    optimizer = PrecisionOptimizer(
        OptimizerFactory.create("muon_adamw", model, **kwargs)
    )
    expected = OptimizerFactory.create("muon_adamw", reference, **kwargs)
    for step in range(120):
        for p, q in zip(model.parameters(), reference.parameters()):
            p.grad = torch.rand_like(p) * 0.25
            q.grad = p.grad.float()
        optimizer.step()
        expected.step()
        optimizer.zero_grad()
        expected.zero_grad()
        if step == 59:
            saved = copy.deepcopy(optimizer.state_dict())
            model = copy.deepcopy(model)
            optimizer = PrecisionOptimizer(
                OptimizerFactory.create("muon_adamw", model, **kwargs)
            )
            optimizer.load_state_dict(saved)
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, q.to(p.dtype), atol=0, rtol=0)
    assert torch.all(model.norm < 1)
    for master in optimizer.state_dict()["master_params"]:
        assert master.dtype == torch.float32
        assert master.device.type == device
    actual = optimizer.optimizer.state_dict()
    wanted = expected.state_dict()
    for child in ("muon", "adamw"):
        for key, state in actual[child]["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(
                    value.cpu(), wanted[child]["state"][key][name].cpu(), atol=0, rtol=0
                )


def test_factory_closure_missing_gradient_and_scheduler_options():
    model = nn.Linear(2, 1, bias=False).bfloat16()
    optimizer = build_optimizer_component(
        ComponentSpec(type="torch.optim:SGD", params={"lr": 1e-5}),
        model,
        PrecisionConfig(compute_dtype="bfloat16", master_dtype="float32"),
    )
    assert isinstance(optimizer, PrecisionOptimizer)
    calls = []

    def closure():
        calls.append(True)
        optimizer.zero_grad()
        loss = model.weight.float().sum()
        loss.backward()
        return loss

    assert optimizer.step(closure) is not None
    before = copy.deepcopy(optimizer.state_dict())
    optimizer.zero_grad()
    optimizer.step()
    assert len(calls) == 1
    torch.testing.assert_close(
        before["master_params"][0],
        optimizer.state_dict()["master_params"][0],
        atol=0,
        rtol=0,
    )
    optimizer.param_groups[0]["lr"] = 3e-5
    load_optimizer_state_dict(optimizer, before)
    assert optimizer.param_groups[0]["lr"] == 3e-5
    model.weight.grad = torch.ones(
        model.weight.numel(), dtype=model.weight.dtype
    ).view_as(model.weight)
    optimizer.zero_grad(set_to_none=False)
    assert torch.count_nonzero(model.weight.grad) == 0


def test_legacy_optimizer_cpu_offload_param_is_rejected():
    model = nn.Linear(2, 1, bias=False)
    with pytest.raises(TypeError):
        build_optimizer_component(
            ComponentSpec(
                type="torch.optim:SGD", params={"lr": 1e-3, "cpu_offload": True}
            ),
            model,
        )


def test_missing_or_mismatched_master_state_is_rejected():
    model = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    base = torch.optim.AdamW([model])
    legacy = base.state_dict()
    optimizer = PrecisionOptimizer(base)
    with pytest.raises(ValueError, match="no master"):
        optimizer.load_state_dict(legacy)
    saved = optimizer.state_dict()
    saved["master_params"] = [model.detach()]
    with pytest.raises(ValueError, match="do not match"):
        optimizer.load_state_dict(saved)


def test_master_state_dict_preserves_aliases_and_filters_unmanaged_parameters():
    model = nn.Linear(2, 2, bias=False).bfloat16()
    model.register_parameter("tied", model.weight)
    model.register_parameter("unmanaged", nn.Parameter(model.weight.detach()))
    optimizer = PrecisionOptimizer(torch.optim.SGD([model.weight], lr=1e-3))
    state = optimizer.master_state_dict(model.named_parameters(remove_duplicate=False))
    assert set(state) == {"weight", "tied"}
    assert all(not value.requires_grad for value in state.values())
    with torch.no_grad():
        state["weight"].fill_(0.75)
    torch.testing.assert_close(state["tied"], state["weight"], atol=0, rtol=0)
    torch.testing.assert_close(
        optimizer.state_dict()["master_params"][0], state["weight"], atol=0, rtol=0
    )


@pytest.mark.parametrize(
    ("model_dtype", "precision", "wrapped"),
    [
        (
            torch.float32,
            PrecisionConfig(compute_dtype="float32", master_dtype="float32"),
            False,
        ),
        (
            torch.bfloat16,
            PrecisionConfig(compute_dtype="bfloat16", master_dtype="bfloat16"),
            False,
        ),
        (
            torch.bfloat16,
            PrecisionConfig(compute_dtype="bfloat16", master_dtype="float32"),
            True,
        ),
    ],
)
def test_factory_wrapping_matches_precision_policy(model_dtype, precision, wrapped):
    model = nn.Linear(2, 1).to(model_dtype)
    actual = build_optimizer_component(
        ComponentSpec(type="torch.optim:SGD", params={"lr": 0.1, "momentum": 0.9}),
        model,
        precision,
    )
    assert isinstance(actual, PrecisionOptimizer) is wrapped


def test_precision_config_validation_and_roundtrip():
    with pytest.raises(ValueError, match="cannot combine"):
        PrecisionConfig(compute_dtype="float32", master_dtype="bfloat16")
    with pytest.raises(TypeError):
        PrecisionConfig(gradient_dtype="float32")
    with pytest.raises(TypeError):
        PrecisionConfig(optimizer_state_dtype="float32")

    policy = PrecisionConfig(
        compute_dtype="bfloat16",
        master_dtype="bfloat16",
        export_dtype="float16",
    )
    config = TrainConfig(
        strategy="sft",
        model=ComponentSpec(
            type="torch.nn:Linear", params={"in_features": 1, "out_features": 1}
        ),
        dataset=ComponentSpec(type="packed"),
        optimizer=ComponentSpec(type="sgd", params={"lr": 0.01}),
        scheduler=ComponentSpec(type="constant"),
        precision=asdict(policy),
    )
    payload = json.loads(json.dumps(config.to_dict()))
    assert payload["precision"] == asdict(policy)
    assert "model_dtype" not in payload
    assert TrainConfig(**payload).precision == policy


def test_dp_cpu_offload_requires_ddp_or_fsdp():
    cfg = TrainConfig(
        strategy="sft",
        model=ComponentSpec(
            type="torch.nn:Linear", params={"in_features": 1, "out_features": 1}
        ),
        dataset=ComponentSpec(type="packed"),
        optimizer=ComponentSpec(type="sgd", params={"lr": 0.01}),
        scheduler=ComponentSpec(type="constant"),
        parallel=ParallelConfig(dp=DPConfig(mode="none", size=1, cpu_offload=True)),
    )
    with pytest.raises(ValueError, match="dp.cpu_offload requires"):
        validate_parallel_plan(cfg)


@pytest.mark.parametrize("name", ["mano_adamw", "nora_nadamw", "muon_adamw"])
def test_precision_optimizer_supports_composite_optimizers(name):
    model = nn.Sequential(Linear(16, 16), Linear(16, 8)).bfloat16()
    base = OptimizerFactory.create(name, model, lr=1e-3)
    opt = PrecisionOptimizer(base)
    loss = model(torch.randn(2, 16, dtype=torch.bfloat16)).float().square().mean()
    loss.backward()
    opt.step()
    tensor_states = [
        value
        for child in base.sub_optimizers
        for state in child.state.values()
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
        and value.is_floating_point()
        and key != "step"
    ]
    assert tensor_states
    assert all(tensor.dtype == torch.float32 for tensor in tensor_states)
