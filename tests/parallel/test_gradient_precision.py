"""Single-device main gradients and unified FSDP2 DDP/FSDP precision & CPU offload tests."""

import copy
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from astrai.config import ComponentSpec, DPConfig, ParallelConfig, PrecisionConfig
from astrai.optimization.optimizer.precision import PrecisionOptimizer
from astrai.parallel import (
    DDPExecutor,
    FSDPExecutor,
    NoneExecutor,
    ParallelTopology,
    setup_parallel,
)
from astrai.parallel.comm import find_free_port
from astrai.parallel.runtime.dp import build_fsdp_mp_policy
from astrai.parallel.runtime.gradients import parameter_gradient
from astrai.parallel.tensor_ops import (
    full_tensor,
    local_view,
    slice_into_local,
    slice_optimizer_state_dict,
)
from astrai.trainer.callbacks import GradientClippingCallback, MetricCallback
from astrai.trainer.callbacks.metric_util import GradSNRTracker, grad_norm
from astrai.trainer.components import build_optimizer_component
from astrai.trainer.context import TrainContext
from astrai.trainer.trainer import Trainer
from tests.support.capabilities import requires_nccl, run_distributed
from tests.support.rollout import RandomTokenDataset
from tests.support.trainer import create_train_config


def test_fp32_accumulation_preserves_cancellation_and_drives_update():
    executor = NoneExecutor(grad_accum_steps=3)
    model, optimizer, _ = executor.prepare(
        lambda: nn.Linear(1, 1, bias=False).bfloat16(),
        lambda model: PrecisionOptimizer(torch.optim.SGD(model.parameters(), lr=0.1)),
    )
    before = optimizer.state_dict()["master_params"][0].clone()
    for index, value in enumerate((1.0, 0.00390625, -1.0)):
        with executor.accumulate_explicit(model, sync=index == 2):
            executor.backward(
                model(torch.tensor([[value]], dtype=torch.bfloat16)).float().sum()
            )
    gradient = parameter_gradient(model.weight)
    assert gradient.dtype == torch.float32
    assert gradient.item() == 0.00390625
    assert model.weight.grad is None
    executor.scale_gradients(model, 2.0)
    norm = executor.clip_grad_norm(model, 0.001)
    assert norm == 0.0078125
    assert abs(grad_norm(model) - 0.001) < 2e-7
    tracker = GradSNRTracker()
    tracker.update(model)
    assert tracker._first.dtype == torch.float32
    wanted = before - gradient * 0.1
    optimizer.step()
    torch.testing.assert_close(
        optimizer.state_dict()["master_params"][0], wanted, atol=0, rtol=0
    )
    optimizer.zero_grad()
    assert parameter_gradient(model.weight) is None


def test_unused_parameters_and_new_windows_do_not_reuse_stale_gradients():
    executor = NoneExecutor()
    model, optimizer, _ = executor.prepare(
        lambda: nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1)).bfloat16(),
        lambda model: PrecisionOptimizer(
            torch.optim.AdamW(model.parameters(), lr=1e-3)
        ),
    )
    executor.backward(model[0](torch.ones(1, 1).bfloat16()).float().sum())
    assert parameter_gradient(model[1].weight) is None
    optimizer.step()
    optimizer.zero_grad()
    executor.backward(model[1](torch.ones(1, 1).bfloat16()).float().sum())
    assert parameter_gradient(model[0].weight) is None
    assert parameter_gradient(model[1].weight) is not None


def test_model_precision_opt_out_and_fp32_model_remain_native():
    for dtype, policy in ((torch.bfloat16, "model"), (torch.float32, "float32")):
        executor = NoneExecutor(grad_accum_dtype=policy)
        model, _, _ = executor.prepare(lambda: nn.Linear(1, 1).to(dtype))
        executor.backward(model(torch.ones(1, 1, dtype=dtype)).float().sum())
        assert model.weight.grad is not None
        assert not hasattr(model.weight, "main_grad")


def test_unaware_optimizer_is_rejected_without_leaving_stale_hooks():
    model = nn.Linear(1, 1).bfloat16()
    executor = NoneExecutor()
    with pytest.raises(TypeError, match="supporting main_grad"):
        executor.prepare(
            lambda: model, lambda model: torch.optim.SGD(model.parameters(), lr=0.1)
        )
    assert not hasattr(model.weight, "main_grad")
    model(torch.ones(1, 1).bfloat16()).float().sum().backward()
    assert model.weight.grad is not None


def test_checkpoint_continuity_includes_accumulated_fp32_updates():
    executor = NoneExecutor()

    def build():
        return executor.prepare(
            lambda: nn.Linear(1, 1, bias=False).bfloat16(),
            lambda model: PrecisionOptimizer(
                torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)
            ),
        )[:2]

    model, optimizer = build()
    resumed = None
    for step in range(6):
        runs = [(model, optimizer)]
        if resumed is not None:
            runs.append(resumed)
        for current, current_optimizer in runs:
            for micro, value in enumerate((1.0, 0.00390625, -1.0)):
                with executor.accumulate_explicit(current, sync=micro == 2):
                    executor.backward(
                        current(torch.tensor([[value]]).bfloat16()).float().sum()
                    )
            executor.scale_gradients(current, 1 / 3)
            current_optimizer.step()
            current_optimizer.zero_grad()
        if resumed is not None:
            torch.testing.assert_close(
                resumed[1].state_dict()["master_params"][0],
                optimizer.state_dict()["master_params"][0],
                atol=0,
                rtol=0,
            )
        if step == 2:
            saved = copy.deepcopy(optimizer.state_dict())
            resumed = build()
            resumed[1].load_state_dict(saved)


def test_fsdp_mp_policy_and_unwrapped_optimizer_paths():
    mp_mixed = build_fsdp_mp_policy("bfloat16", "float32")
    assert mp_mixed is not None
    assert mp_mixed.param_dtype == torch.bfloat16
    assert mp_mixed.reduce_dtype == torch.float32
    assert mp_mixed.cast_forward_inputs is False

    assert build_fsdp_mp_policy("bfloat16", "bfloat16") is None
    assert build_fsdp_mp_policy("float32", "float32") is None
    assert build_fsdp_mp_policy(None, "float32") is None

    for dtype, policy in (
        (
            torch.float32,
            PrecisionConfig(compute_dtype="bfloat16", master_dtype="float32"),
        ),
        (
            torch.bfloat16,
            PrecisionConfig(compute_dtype="bfloat16", master_dtype="bfloat16"),
        ),
    ):
        model = nn.Linear(4, 4, bias=False).to(dtype)
        opt = build_optimizer_component(
            ComponentSpec(type="torch.optim:AdamW", params={"lr": 1e-3}),
            model,
            policy,
        )
        assert isinstance(opt, torch.optim.AdamW) and not isinstance(
            opt, PrecisionOptimizer
        )


def _fsdp2_precision_offload_check(rank, directory, backend, dp_mode, cpu_offload):
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    exec_cls = FSDPExecutor if dp_mode == "fsdp" else DDPExecutor
    combos = [
        ("bfloat16", "float32"),
        ("bfloat16", "bfloat16"),
        ("float32", "float32"),
    ]
    for case_idx, (compute_str, master_str) in enumerate(combos):
        compute_dtype = getattr(torch, compute_str)
        master_dtype = getattr(torch, master_str)
        mp_policy = build_fsdp_mp_policy(compute_str, master_str)

        torch.manual_seed(42 + case_idx)
        base_state = {
            k: v.clone()
            for k, v in nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
            .state_dict()
            .items()
        }

        def make_dist_pair():
            executor = exec_cls(
                grad_accum_steps=2,
                mp_policy=mp_policy,
                cpu_offload=cpu_offload,
            )

            def build_model():
                m = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
                m.load_state_dict(base_state)
                return m.to(device=device, dtype=master_dtype)

            model, opt, _ = executor.prepare(
                build_model,
                lambda m: torch.optim.AdamW(
                    m.parameters(), lr=1e-3, fused=(backend == "nccl")
                ),
            )
            return executor, model, opt

        executor, model, opt = make_dist_pair()
        assert not isinstance(opt, PrecisionOptimizer)
        # Verify PrecisionOptimizer rejects distributed DTensor parameters.
        if case_idx == 0:
            with pytest.raises(ValueError, match="single-device only"):
                PrecisionOptimizer(torch.optim.SGD(model.parameters(), lr=1e-3))

        ref_model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
        ref_model.load_state_dict(base_state)
        ref_model = ref_model.to(device=device, dtype=master_dtype)
        ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-3)

        if cpu_offload:
            assert all(
                local_view(p).device.type == "cpu" and local_view(p).is_pinned()
                for p in model.parameters()
            )
            assert not executor.rollout_capabilities().supports_in_process

        for step in range(4):
            for micro in range(2):
                torch.manual_seed(100 + case_idx * 10 + step * 4 + micro)
                x0 = torch.randn(2, 16, device=device, dtype=compute_dtype)
                x1 = torch.randn(2, 16, device=device, dtype=compute_dtype)
                x_local = x0 if rank == 0 else x1

                with executor.accumulate_explicit(model, sync=micro == 1):
                    executor.backward(model(x_local).float().sum())

                # Reference computes exact mean across rank 0 and rank 1 inputs.
                for x_peer in (x0, x1):
                    if compute_dtype != master_dtype:
                        with torch.amp.autocast(
                            device_type=device.type, dtype=compute_dtype
                        ):
                            (ref_model(x_peer).float().sum() * 0.5).backward()
                    else:
                        (ref_model(x_peer).float().sum() * 0.5).backward()

            norm = executor.clip_grad_norm(model, 1.0)
            ref_norm = float(
                torch.nn.utils.clip_grad_norm_(ref_model.parameters(), 1.0).item()
            )
            assert norm == pytest.approx(ref_norm, rel=2e-2, abs=2e-2)

            opt.step()
            ref_opt.step()
            opt.zero_grad()
            ref_opt.zero_grad()

            if cpu_offload:
                for state in opt.state.values():
                    for key, value in state.items():
                        if isinstance(value, torch.Tensor) and key != "step":
                            assert local_view(value).device.type == "cpu"

            for p, q in zip(model.parameters(), ref_model.parameters()):
                torch.testing.assert_close(
                    full_tensor(p, device="cpu"),
                    q.detach().cpu(),
                    rtol=3e-2 if master_dtype == torch.bfloat16 else 2e-3,
                    atol=3e-2 if master_dtype == torch.bfloat16 else 2e-3,
                )

            if step == 1:
                ckpt_path = Path(directory) / f"{dp_mode}-{cpu_offload}-{case_idx}.pt"
                with executor.checkpoint_context(
                    model, optimizer=opt, export_dtype="bfloat16"
                ) as (exported, extras):
                    if rank == 0:
                        assert set(exported) == set(base_state)
                        assert all(v.dtype == torch.bfloat16 for v in exported.values())
                        assert "training_model" in extras
                        assert "optimizer" in extras
                        torch.save(
                            {
                                "training_model": extras["training_model"],
                                "optimizer": extras["optimizer"],
                            },
                            ckpt_path,
                        )
                    else:
                        assert exported is None and extras == {}
                dist.barrier()
                saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                executor, model, opt = make_dist_pair()
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        local = local_view(param)
                        local.copy_(
                            slice_into_local(
                                saved["training_model"][name],
                                param,
                                device=local.device,
                                dtype=local.dtype,
                            )
                        )
                opt.load_state_dict(slice_optimizer_state_dict(opt, saved["optimizer"]))


@pytest.mark.distributed
@pytest.mark.parametrize(
    "backend,dp_mode,cpu_offload",
    [
        ("gloo", "ddp", False),
        ("gloo", "fsdp", False),
        pytest.param("nccl", "ddp", False, marks=[pytest.mark.cuda, requires_nccl(2)]),
        pytest.param("nccl", "ddp", True, marks=[pytest.mark.cuda, requires_nccl(2)]),
        pytest.param("nccl", "fsdp", False, marks=[pytest.mark.cuda, requires_nccl(2)]),
        pytest.param("nccl", "fsdp", True, marks=[pytest.mark.cuda, requires_nccl(2)]),
    ],
)
def test_fsdp2_and_ddp_precision_offload_and_resume(
    tmp_path, backend, dp_mode, cpu_offload
):
    run_distributed(
        _fsdp2_precision_offload_check,
        tmp_path,
        nprocs=2,
        backend=backend,
        name=f"{dp_mode}_{cpu_offload}",
        args=(str(tmp_path), backend, dp_mode, cpu_offload),
        timeout=timedelta(seconds=90),
        single_thread=True,
    )


def _weighted_diagnostic_check(
    rank, world_size, rendezvous, backend, output, compute_str
):
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    with setup_parallel(
        rank,
        world_size,
        rank,
        backend=backend,
        device_type=device.type,
        master_port=rendezvous,
    ):
        baseline = None
        mp_policy = build_fsdp_mp_policy(compute_str, "float32")
        input_dtype = getattr(torch, compute_str)
        for enabled in (False, True):
            config = create_train_config(
                RandomTokenDataset(),
                output,
                device.type,
                parallel=ParallelConfig(dp=DPConfig(mode="ddp", size=world_size)),
                metrics=["grad_norm", "grad_snr"] if enabled else ["grad_norm"],
            )
            executor = DDPExecutor(mp_policy=mp_policy)
            model, optimizer, _ = executor.prepare(
                lambda: nn.Linear(2, 1, bias=False, device=device, dtype=torch.float32),
                lambda module: torch.optim.SGD(module.parameters(), lr=0.1),
            )
            with torch.no_grad():
                local_view(model.weight).zero_()

            def loss_outputs(batch):
                yield {
                    "loss": model(batch).float().mean(),
                    "metrics": {},
                    "normalizer": len(batch),
                }

            context = TrainContext(
                model=model,
                optimizer=optimizer,
                executor=executor,
                config=config,
                topology=ParallelTopology(world_size, device_type=device.type),
                rank=rank,
                world_size=world_size,
                strategy=SimpleNamespace(
                    loss_outputs=loss_outputs, after_update=lambda: None
                ),
                grad_snr_tracker=GradSNRTracker(beta=0.5) if enabled else None,
            )
            trainer = Trainer(config)
            trainer.callbacks = [
                callback
                for callback in trainer.callbacks
                if isinstance(callback, (MetricCallback, GradientClippingCallback))
            ]
            trainer._call_callbacks("on_train_begin", context)
            expected = torch.zeros(1, 2, device=device)
            mean = None
            power = None
            for step in range(1, 5):
                count = 1 if rank == 0 else 3
                inputs = (
                    torch.arange(count * 2, device=device).reshape(count, 2)
                    + rank * 4
                    + step
                ).to(input_dtype)
                all_inputs = torch.cat(
                    [
                        torch.arange(rows * 2, device=device).reshape(rows, 2)
                        + owner * 4
                        + step
                        for owner, rows in enumerate((1, 3))
                    ]
                ).float()
                gradient = all_inputs.mean(dim=0, keepdim=True)
                norm = gradient.norm()
                clipped = gradient * (1 / (norm + 1e-6)).clamp(max=1)
                trainer._run_global_update(
                    context, [(inputs, count)], 4, step * 4, True
                )
                expected.add_(clipped, alpha=-0.1)
                weight = full_tensor(model.weight, device=device)
                torch.testing.assert_close(weight, expected, rtol=0, atol=2e-7)
                assert context.grad_norm == pytest.approx(norm.item(), abs=1e-6)
                if enabled:
                    mean = clipped if mean is None else 0.5 * mean + 0.5 * clipped
                    square = clipped.double().square().sum()
                    power = square if power is None else 0.5 * power + 0.5 * square
                    if step > 1:
                        signal = mean.double().square().sum()
                        expected_snr = (
                            10 * torch.log10(signal / (power - signal)).item()
                        )
                        assert context.grad_snr_tracker.snr == pytest.approx(
                            expected_snr, abs=1e-4
                        )
                if enabled and step == 2:
                    restored = GradSNRTracker(beta=0.5)
                    restored.load_state_dict(context.grad_snr_tracker.state_dict())
                    context.grad_snr_tracker = restored
                    trainer._call_callbacks("on_train_begin", context)
            if enabled:
                torch.testing.assert_close(weight, baseline, rtol=0, atol=0)
                assert context.grad_snr_tracker.last_step == 4
                assert context.grad_snr_tracker.observations == 4
                if rank == 0:
                    records = [
                        json.loads(record)
                        for record in context.metric_history.snapshot().records
                    ]
                    assert records[-1]["grad_snr"] == pytest.approx(
                        context.grad_snr_tracker.snr, abs=2e-6
                    )
                    assert "grad_snr" not in records[0]
            else:
                baseline = weight.detach().clone()


@pytest.mark.distributed
@pytest.mark.parametrize(
    "backend",
    ["gloo", pytest.param("nccl", marks=[pytest.mark.cuda, requires_nccl(2)])],
)
@pytest.mark.parametrize(
    "compute_str", ["float32", "bfloat16"], ids=["native-fp32", "bf16-fp32-mp"]
)
def test_weighted_gradient_diagnostics_preserve_ddp_updates(
    tmp_path, backend, compute_str
):
    mp.spawn(
        _weighted_diagnostic_check,
        args=(2, find_free_port(), backend, str(tmp_path), compute_str),
        nprocs=2,
        join=True,
    )
