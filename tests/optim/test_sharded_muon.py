"""Logical-matrix, 2D FSDP2xTP, CPU offload, and checkpoint oracles on CUDA/NCCL."""

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from astrai.model.components.linear import Linear
from astrai.optimization.optimizer import OptimizerFactory
from astrai.optimization.optimizer import muon as module
from astrai.optimization.optimizer.muon import Muon
from astrai.parallel.runtime.tp import apply_tensor_parallel
from astrai.parallel.sharding import (
    full_tensor,
    gather_optimizer_state_dict,
    local_view,
    slice_optimizer_state_dict,
)
from tests.support.capabilities import requires_nccl, run_distributed
from tests.support.precision import reference_muon_step


class _TwoLayerMLP(nn.Module):
    """Minimal MLP with internal Linear + norm for 2D FSDP2 x TP matrix optimizer tests."""

    def __init__(self, hidden: int = 8, inter: int = 12):
        super().__init__()
        self.norm = nn.RMSNorm(hidden)
        self.fc1 = Linear(hidden, inter, bias=False)
        self.fc2 = Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(self.norm(x))))


def _worker(rank, world, output, batched=False):
    device = torch.device("cuda", rank)
    mesh = init_device_mesh("cuda", (world,))
    original = module.newton_schulz
    calls = []

    def observed(matrix, *args, **kwargs):
        calls.append((tuple(matrix.shape), kwargs["backend"]))
        return original(matrix, *args, **kwargs)

    module.newton_schulz = observed
    shapes = [(3, 7), (9, 4), (4, 9)]
    if batched:
        # Exercise a full chunk and a partial chunk of the same shape.
        shapes += [(3, 7), (3, 7)]
    batching = {"batch_ns_updates": True, "ns_batch_size": 2} if batched else {}
    for dtype in (torch.float32, torch.bfloat16):
        for nesterov in (True, False):
            for mode in ("standard", "buffers", "auto"):
                for placement in (Shard(0), Shard(1), Replicate()):
                    torch.manual_seed(3407)
                    expected = [
                        nn.Parameter(torch.randn(shape, dtype=dtype, device=device))
                        for shape in shapes
                    ]
                    actual = [
                        nn.Parameter(
                            distribute_tensor(param.detach().clone(), mesh, [placement])
                        )
                        for param in expected
                    ]
                    options = dict(
                        lr=0.001,
                        weight_decay=0.1,
                        momentum=0.95,
                        nesterov=nesterov,
                        ns_steps=5,
                        adjust_lr_fn="match_rms_adamw",
                    )
                    use_torch_oracle = dtype != torch.bfloat16 or nesterov
                    wanted = (
                        torch.optim.Muon(expected, **options)
                        if use_torch_oracle
                        else None
                    )
                    ref_state = {}
                    got = Muon(
                        actual,
                        reuse_ns_buffers=mode == "buffers",
                        use_ns_kernels=mode == "auto",
                        **batching,
                        **options,
                    )
                    calls.clear()
                    for step, scale in enumerate((0.0, 1e-9, 1.0, 0.0, 0.2)):
                        generator = torch.Generator(device=device).manual_seed(
                            70 + step
                        )
                        for full, shard in zip(expected, actual):
                            gradient = (
                                torch.randn(
                                    full.shape, generator=generator, device=device
                                )
                                * scale
                            ).to(dtype)
                            full.grad = gradient.clone()
                            shard.grad = distribute_tensor(
                                gradient.clone(), mesh, [placement]
                            )
                        if wanted is not None:
                            wanted.step()
                            expected_state = wanted.state
                        else:
                            reference_muon_step(expected, ref_state, **options)
                            expected_state = ref_state
                        got.step()
                        for full, shard in zip(expected, actual):
                            torch.testing.assert_close(
                                shard.full_tensor(),
                                full,
                                rtol=2e-3,
                                atol=0.002 if dtype == torch.bfloat16 else 3e-5,
                            )
                            torch.testing.assert_close(
                                got.state[shard]["momentum_buffer"].full_tensor(),
                                expected_state[full]["momentum_buffer"],
                                rtol=0,
                                atol=0,
                            )
                        if step == 2:
                            path = output + f"/state-rank-{rank}.pt"
                            torch.save(got.state_dict(), path)
                            resumed = Muon(
                                actual,
                                reuse_ns_buffers=mode == "buffers",
                                use_ns_kernels=mode == "auto",
                                **batching,
                                **options,
                            )
                            resumed.load_state_dict(
                                torch.load(path, weights_only=False)
                            )
                            got = resumed
                        if wanted is not None:
                            wanted.zero_grad()
                        else:
                            for full in expected:
                                full.grad = None
                        got.zero_grad()
                    allowed_shapes = set(shapes)
                    if batched:
                        allowed_shapes.add((2, 3, 7))
                    assert all(shape in allowed_shapes for shape, _ in calls)
                    if mode == "standard":
                        assert not calls
                    else:
                        assert len(calls) == (20 if batched else 15)
                        if batched:
                            assert sum(shape == (2, 3, 7) for shape, _ in calls) == 5
                        assert {backend for _, backend in calls} == {
                            "auto" if mode == "auto" else "torch"
                        }
    # Unsupported logical rank must fail before momentum/parameter mutation.
    param = nn.Parameter(
        distribute_tensor(torch.ones(2, 3, 4, device=device), mesh, [Shard(0)])
    )
    param.grad = distribute_tensor(torch.ones(2, 3, 4, device=device), mesh, [Shard(0)])
    before = param.full_tensor().clone()
    with pytest.raises(ValueError, match="2D"):
        Muon([param])
    torch.testing.assert_close(param.full_tensor(), before, rtol=0, atol=0)


def _make_2d_model(base: _TwoLayerMLP, mesh, *, offload: bool = False) -> _TwoLayerMLP:
    model = copy.deepcopy(base)
    apply_tensor_parallel(model, mesh["tp"], plan={"fc1": "colwise", "fc2": "rowwise"})
    kwargs = {"mesh": mesh["dp"]}
    if offload:
        kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=True)
    fully_shard(model, **kwargs)
    return model


def _worker_2d_fsdp_tp(rank, device_type="cuda"):
    device = (
        torch.device("cuda", rank) if device_type == "cuda" else torch.device("cpu")
    )
    mesh = init_device_mesh(device_type, (2, 2), mesh_dim_names=("dp", "tp"))

    # inter=12 (divisible by dp*tp=4) and inter=10 (tp=2 -> 5 rows -> uneven dp=2)
    for inter in (12, 10):
        for preset in ("muon_adamw", "mano_adamw", "nora_nadamw"):
            for dtype in (torch.float32, torch.bfloat16):
                torch.manual_seed(1234)
                base = _TwoLayerMLP(hidden=8, inter=inter).to(
                    device=device, dtype=dtype
                )
                ref = copy.deepcopy(base)
                sharded = _make_2d_model(base, mesh)

                # Confirm colwise TP + fully_shard genuinely yields _StridedShard.
                fc1_w = sharded.fc1.weight
                assert isinstance(fc1_w, DTensor)
                assert any(
                    type(pl).__name__ == "_StridedShard" for pl in fc1_w.placements
                ), f"Expected _StridedShard on fc1, got {fc1_w.placements}"

                opt_kwargs = (
                    {"lr": 1e-3, "ns_backend": "torch"}
                    if preset == "muon_adamw"
                    else {"lr": 1e-3}
                )
                ref_opt = OptimizerFactory.create(preset, ref, **opt_kwargs)
                opt = OptimizerFactory.create(preset, sharded, **opt_kwargs)

                for step in range(4):
                    gen = torch.Generator(device=device).manual_seed(500 + step)
                    x = torch.randn(4, 8, generator=gen, device=device, dtype=dtype)
                    # Split batch across dp ranks so averaged grads match full batch.
                    dp_rank = mesh["dp"].get_local_rank()
                    x_local = x[dp_rank * 2 : (dp_rank + 1) * 2]

                    ref_opt.zero_grad(set_to_none=True)
                    ref(x).float().square().mean().backward()
                    ref_opt.step()

                    opt.zero_grad(set_to_none=True)
                    sharded(x_local).float().square().mean().backward()
                    opt.step()

                    atol = 5e-3 if dtype == torch.bfloat16 else 1e-4
                    rtol = 5e-3 if dtype == torch.bfloat16 else 1e-4
                    for (_, rp), (_, sp) in zip(
                        ref.named_parameters(), sharded.named_parameters()
                    ):
                        torch.testing.assert_close(
                            full_tensor(sp).float(),
                            rp.detach().float(),
                            rtol=rtol,
                            atol=atol,
                        )

                    if step == 1:
                        # Checkpoint gather -> rank-0 broadcast -> slice -> resume
                        gathered_opt = gather_optimizer_state_dict(opt)
                        gathered_model = {
                            k: full_tensor(v, device="cpu", copy=True)
                            for k, v in sharded.state_dict().items()
                        }
                        box = [(gathered_model, gathered_opt) if rank == 0 else None]
                        dist.broadcast_object_list(box, src=0)
                        saved_model, saved_opt = box[0]

                        fresh_base = _TwoLayerMLP(hidden=8, inter=inter).to(
                            device=device, dtype=dtype
                        )
                        fresh_base.load_state_dict(
                            {k: v.to(device) for k, v in saved_model.items()}
                        )
                        sharded = _make_2d_model(fresh_base, mesh)
                        opt = OptimizerFactory.create(preset, sharded, **opt_kwargs)
                        opt.load_state_dict(slice_optimizer_state_dict(opt, saved_opt))


def _worker_fsdp_cpu_offload(rank):
    device = torch.device("cuda", rank)
    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("dp",))

    for preset in ("muon_adamw", "mano_adamw", "nora_nadamw"):
        torch.manual_seed(2026)
        base = _TwoLayerMLP(hidden=8, inter=10).to(device=device, dtype=torch.float32)
        ref = copy.deepcopy(base)
        sharded = copy.deepcopy(base)
        fully_shard(
            sharded,
            mesh=mesh,
            offload_policy=CPUOffloadPolicy(pin_memory=True),
        )

        opt_kwargs = (
            {"lr": 1e-3, "ns_backend": "torch"}
            if preset == "muon_adamw"
            else {"lr": 1e-3}
        )
        ref_opt = OptimizerFactory.create(preset, ref, **opt_kwargs)
        opt = OptimizerFactory.create(preset, sharded, **opt_kwargs)

        for step in range(4):
            gen = torch.Generator(device=device).manual_seed(900 + step)
            x = torch.randn(4, 8, generator=gen, device=device, dtype=torch.float32)
            x_local = x[rank * 2 : (rank + 1) * 2]

            ref_opt.zero_grad(set_to_none=True)
            ref(x).square().mean().backward()
            ref_opt.step()

            opt.zero_grad(set_to_none=True)
            sharded(x_local).square().mean().backward()
            opt.step()

            # Parameters and optimizer states must remain resident on CPU.
            for param in sharded.parameters():
                assert local_view(param).device.type == "cpu"
            for child in opt.sub_optimizers:
                for state in child.state.values():
                    for val in state.values():
                        if isinstance(val, torch.Tensor) and val.ndim > 0:
                            assert local_view(val).device.type == "cpu"

            for (_, rp), (_, sp) in zip(
                ref.named_parameters(), sharded.named_parameters()
            ):
                torch.testing.assert_close(
                    full_tensor(sp, device="cpu"),
                    rp.detach().cpu(),
                    rtol=1e-4,
                    atol=1e-4,
                )

            if step == 1:
                gathered_opt = gather_optimizer_state_dict(opt)
                gathered_model = {
                    k: full_tensor(v, device="cpu", copy=True)
                    for k, v in sharded.state_dict().items()
                }
                box = [(gathered_model, gathered_opt) if rank == 0 else None]
                dist.broadcast_object_list(box, src=0)
                saved_model, saved_opt = box[0]

                fresh_base = _TwoLayerMLP(hidden=8, inter=10).to(
                    device=device, dtype=torch.float32
                )
                fresh_base.load_state_dict(
                    {k: v.to(device) for k, v in saved_model.items()}
                )
                sharded = fresh_base
                fully_shard(
                    sharded,
                    mesh=mesh,
                    offload_policy=CPUOffloadPolicy(pin_memory=True),
                )
                opt = OptimizerFactory.create(preset, sharded, **opt_kwargs)
                opt.load_state_dict(slice_optimizer_state_dict(opt, saved_opt))


@pytest.mark.distributed
@pytest.mark.cuda
@pytest.mark.parametrize(
    "world", [pytest.param(n, marks=requires_nccl(n)) for n in (2, 4, 8)]
)
def test_sharded_muon_parameters_momentum_dispatch_and_resume(tmp_path, world):
    run_distributed(
        _worker,
        tmp_path,
        nprocs=world,
        backend="nccl",
        name="rendezvous",
        args=(world, str(tmp_path)),
        timeout=timedelta(seconds=180),
        single_thread=True,
    )


@pytest.mark.distributed
@pytest.mark.cuda
@requires_nccl(2)
def test_batched_sharded_muon_preserves_momentum_and_resume(tmp_path):
    run_distributed(
        _worker,
        tmp_path,
        nprocs=2,
        backend="nccl",
        name="rendezvous",
        args=(2, str(tmp_path), True),
        timeout=timedelta(seconds=180),
        single_thread=True,
    )


@pytest.mark.distributed
def test_matrix_optimizers_2d_fsdp_tp_parity_and_resume_cpu(tmp_path):
    run_distributed(
        _worker_2d_fsdp_tp,
        tmp_path,
        nprocs=4,
        backend="gloo",
        name="rdzv_2d_opt_cpu",
        args=("cpu",),
        timeout=timedelta(seconds=180),
        single_thread=True,
    )


@pytest.mark.distributed
@pytest.mark.cuda
@requires_nccl(4)
def test_matrix_optimizers_2d_fsdp_tp_parity_and_resume(tmp_path):
    run_distributed(
        _worker_2d_fsdp_tp,
        tmp_path,
        nprocs=4,
        backend="nccl",
        name="rdzv_2d_opt",
        args=("cuda",),
        timeout=timedelta(seconds=180),
        single_thread=True,
    )


@pytest.mark.distributed
@pytest.mark.cuda
@requires_nccl(2)
def test_matrix_optimizers_fsdp_cpu_offload_parity_and_resume(tmp_path):
    run_distributed(
        _worker_fsdp_cpu_offload,
        tmp_path,
        nprocs=2,
        backend="nccl",
        name="rdzv_offload_opt",
        timeout=timedelta(seconds=180),
        single_thread=True,
    )
