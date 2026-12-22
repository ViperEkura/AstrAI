"""Update precision and restart continuity for BF16 compute parameters."""

import copy
import io
import json
from dataclasses import asdict

import pytest
import torch
from torch import nn

from astrai.config import ComponentSpec, PrecisionConfig, TrainConfig
from astrai.optimization.optimizer import MuonAdamW
from astrai.optimization.optimizer.offload import partition_group_buckets
from astrai.optimization.optimizer.precision import PrecisionOptimizer
from astrai.trainer.components import (
    build_optimizer_component,
    load_optimizer_state_dict,
)
from tests.support.capabilities import skip_no_cuda
from tests.support.precision import (
    check_precision_storage,
    make_precision_optimizer,
)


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
    "device,cpu_offload",
    [
        ("cpu", False),
        pytest.param(
            "cuda",
            True,
            marks=[pytest.mark.cuda, skip_no_cuda],
        ),
    ],
)
def test_muon_and_adam_keep_fp32_state_and_resume(reuse_buffers, device, cpu_offload):
    torch.manual_seed(9)
    model = PrecisionModel(torch.bfloat16).to(device)
    model.norm = nn.Parameter(model.norm.float())
    reference = copy.deepcopy(model).float()
    kwargs = dict(lr=2e-5, weight_decay=0.1, reuse_ns_buffers=reuse_buffers)
    optimizer = PrecisionOptimizer(MuonAdamW(model, **kwargs), cpu_offload=cpu_offload)
    expected = MuonAdamW(reference, **kwargs)
    update_devices = set()

    def observe_update(optimizer, args, kwargs):
        update_devices.update(
            p.device.type
            for group in optimizer.param_groups
            for p in group["params"]
            if p.grad is not None
        )

    for child in optimizer._optimizers:
        child.register_step_pre_hook(observe_update)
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
                MuonAdamW(model, **kwargs), cpu_offload=cpu_offload
            )
            optimizer.load_state_dict(saved)
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, q.to(p.dtype), atol=0, rtol=0)
    assert torch.all(model.norm < 1)
    assert update_devices == {device}
    for master in optimizer.state_dict()["master_params"]:
        assert master.dtype == torch.float32
        if cpu_offload:
            assert master.device.type == "cpu"
    for child in (optimizer.optimizer.muon, optimizer.optimizer.adamw):
        for state in child.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    assert value.dtype == torch.float32
                    if cpu_offload:
                        assert value.device.type == "cpu"
    actual = optimizer.optimizer.state_dict()
    wanted = expected.state_dict()
    for child in ("muon", "adamw"):
        for key, state in actual[child]["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(
                    value.cpu(), wanted[child]["state"][key][name].cpu(), atol=0, rtol=0
                )


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_factory_closure_missing_gradient_and_scheduler_options(cpu_offload):
    model = nn.Linear(2, 1, bias=False).bfloat16()
    optimizer = build_optimizer_component(
        ComponentSpec(
            type="torch.optim:SGD", params={"lr": 1e-5, "cpu_offload": cpu_offload}
        ),
        model,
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


def test_unversioned_or_mismatched_master_state_is_rejected():
    model = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    base = torch.optim.AdamW([model])
    legacy = base.state_dict()
    optimizer = PrecisionOptimizer(base)
    with pytest.raises(ValueError, match="no master"):
        optimizer.load_state_dict(legacy)
    unversioned = optimizer.state_dict()
    unversioned.pop("precision")
    with pytest.raises(ValueError, match="explicit optimizer precision"):
        optimizer.load_state_dict(unversioned)
    saved = optimizer.state_dict()
    saved["master_params"] = [model.detach()]
    with pytest.raises(ValueError, match="do not match"):
        optimizer.load_state_dict(saved)


@pytest.mark.parametrize(
    "device,offload",
    [
        pytest.param("cpu", False, id="resident-cpu"),
        pytest.param(
            "cuda", True, marks=[pytest.mark.cuda, skip_no_cuda], id="offload-cuda"
        ),
    ],
)
@pytest.mark.parametrize("kind", ["sgd", "adamw", "muon_adamw"])
@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("master_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_storage_precision_and_restart(
    device, offload, kind, compute_dtype, master_dtype, state_dtype
):
    check_precision_storage(
        kind, compute_dtype, master_dtype, state_dtype, device, offload
    )


@skip_no_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["adamw", "sgd", "muon_adamw"])
def test_pipelined_offload_state_is_complete_on_return_and_restores(kind):
    torch.manual_seed(42)
    model = PrecisionModel(torch.bfloat16).to("cuda")
    reference = copy.deepcopy(model).float()
    reference_by_name = dict(reference.named_parameters())
    optimizer = PrecisionOptimizer(
        make_precision_optimizer(model, kind, lr=2e-5), cpu_offload=True
    )
    expected = make_precision_optimizer(reference, kind, lr=2e-5)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for step in range(16):
        with torch.cuda.stream(stream):
            for (name, p), q in zip(model.named_parameters(), reference.parameters()):
                if step % 7 == 0 and name == "norm":
                    p.main_grad = None
                    p.grad = None
                    q.grad = None
                else:
                    gradient = torch.rand_like(p, dtype=torch.float32) * 0.25
                    if step % 2:
                        p.main_grad = None
                        p.grad = gradient.bfloat16()
                        q.grad = p.grad.float()
                    else:
                        p.main_grad = gradient
                        q.grad = gradient
            optimizer.step()
        # No external synchronize: the CPU snapshot must already be readable.
        payload = io.BytesIO()
        torch.save(optimizer.state_dict(), payload)
        payload.seek(0)
        saved = torch.load(payload, weights_only=True)
        expected.step()
        for p, q in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(p, q.bfloat16(), atol=0, rtol=0)
        names = {p: name for name, p in model.named_parameters()}
        for value, master, compute in zip(
            saved["master_params"], optimizer._master_params, optimizer._model_params
        ):
            assert master.device.type == "cpu" and master.is_pinned()
            torch.testing.assert_close(value, master, atol=0, rtol=0)
            torch.testing.assert_close(
                value, reference_by_name[names[compute]].detach().cpu(), atol=0, rtol=0
            )
        optimizer.zero_grad()
        expected.zero_grad()
        if step == 7:
            model = PrecisionModel(torch.bfloat16).to("cuda")
            optimizer = PrecisionOptimizer(
                make_precision_optimizer(model, kind, lr=2e-5), cpu_offload=True
            )
            optimizer.load_state_dict(saved)
        for child in optimizer._optimizers:
            for state in child.state.values():
                for value in state.values():
                    if isinstance(value, torch.Tensor):
                        assert value.device.type == "cpu" and value.is_pinned()


def test_master_state_dict_preserves_aliases_and_filters_unmanaged_parameters():
    model = nn.Linear(2, 2, bias=False).bfloat16()
    model.register_parameter("tied", model.weight)
    # Same storage is insufficient: this distinct Parameter is not managed.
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


def test_native_fp32_factory_returns_unwrapped_optimizer():
    model = nn.Linear(2, 1)
    reference = copy.deepcopy(model)
    actual = build_optimizer_component(
        ComponentSpec(type="torch.optim:SGD", params={"lr": 0.1, "momentum": 0.9}),
        model,
    )
    expected = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.9)
    assert isinstance(actual, torch.optim.SGD) and not isinstance(
        actual, PrecisionOptimizer
    )
    for _ in range(3):
        model(torch.ones(2)).sum().backward()
        reference(torch.ones(2)).sum().backward()
        actual.step()
        expected.step()
        actual.zero_grad()
        expected.zero_grad()
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)


def test_precision_roundtrip():
    policy = PrecisionConfig(
        compute_dtype="bfloat16",
        gradient_dtype="bfloat16",
        master_dtype="bfloat16",
        optimizer_state_dtype="float32",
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


def test_deterministic_bucket_partitioning_and_multi_bucket_mano():
    from astrai.optimization.optimizer import Mano

    torch.manual_seed(13)
    params_ref = [
        nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16)) for _ in range(4)
    ]
    params_bkt = [nn.Parameter(p.detach().clone()) for p in params_ref]

    opt_ref = PrecisionOptimizer(
        Mano(params_ref, lr=1e-3),
        master_dtype=torch.float32,
        state_dtype=torch.bfloat16,
        bucket_cap_mb=64.0,
    )
    opt_bkt = PrecisionOptimizer(
        Mano(params_bkt, lr=1e-3),
        master_dtype=torch.float32,
        state_dtype=torch.bfloat16,
        bucket_cap_mb=1e-6,
    )
    buckets = partition_group_buckets(
        opt_bkt.optimizer,
        opt_bkt.param_groups[0],
        opt_bkt.param_groups[0]["params"],
        bucket_cap_bytes=1,
    )
    assert [len(b) for b in buckets] == [1, 1, 1, 1]

    for step in range(4):
        for p_ref, p_bkt in zip(params_ref, params_bkt):
            g = (torch.randn(16, 16) * 0.1).bfloat16()
            p_ref.grad = g.clone()
            p_bkt.grad = g.clone()
        opt_ref.step()
        opt_bkt.step()
        assert opt_bkt.param_groups[0]["steps"] == step + 1
        for p_ref, p_bkt in zip(params_ref, params_bkt):
            torch.testing.assert_close(p_bkt, p_ref, atol=0, rtol=0)
        opt_ref.zero_grad()
        opt_bkt.zero_grad()


@pytest.mark.parametrize("name", ["mano_adamw", "nora_nadamw"])
def test_precision_optimizer_unpacks_composite_optimizers(name):
    from astrai.model.components.linear import Linear
    from astrai.optimization.optimizer import OptimizerFactory

    model = nn.Sequential(Linear(16, 16), Linear(16, 8))
    base = OptimizerFactory.create(name, model, lr=1e-3)
    opt = PrecisionOptimizer(base, state_dtype=torch.bfloat16)
    assert opt._optimizers == base.sub_optimizers
    loss = model(torch.randn(2, 16)).square().mean()
    loss.backward()
    opt.step()
    tensor_states = [
        value
        for child in opt._optimizers
        for state in child.state.values()
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
        and value.is_floating_point()
        and key != "step"
    ]
    assert tensor_states
    assert all(tensor.dtype == torch.bfloat16 for tensor in tensor_states)
