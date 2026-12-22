"""Logical-matrix and multi-step DTensor optimizer state oracles on CUDA/NCCL."""

from datetime import timedelta

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from astrai.optimization.optimizer.muon import sharded_update as module
from astrai.optimization.optimizer.muon.sharded_update import ShardedMuon
from tests.support.capabilities import requires_nccl, run_distributed
from tests.support.precision import reference_muon_step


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
                    got = ShardedMuon(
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
                            resumed = ShardedMuon(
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
                        local_count = torch.tensor(
                            [len(calls)], dtype=torch.int64, device=device
                        )
                        torch.distributed.all_reduce(local_count)
                        expected_total = 20 if batched else 15
                        assert int(local_count.item()) == expected_total
                        if world > 1:
                            assert len(calls) < expected_total
                        if batched:
                            batched_local = torch.tensor(
                                [sum(shape == (2, 3, 7) for shape, _ in calls)],
                                dtype=torch.int64,
                                device=device,
                            )
                            torch.distributed.all_reduce(batched_local)
                            assert int(batched_local.item()) == 5
                        if calls:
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
        ShardedMuon([param])
    torch.testing.assert_close(param.full_tensor(), before, rtol=0, atol=0)


def _worker_2d_mesh(rank, _world):
    device = torch.device("cuda", rank)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp", "tp"))
    torch.manual_seed(77)
    for placements in (
        [Shard(0), Shard(0)],
        [Shard(0), Shard(1)],
        [Replicate(), Shard(1)],
    ):
        expected = [nn.Parameter(torch.randn(8, 12, device=device))]
        actual = [
            nn.Parameter(
                distribute_tensor(expected[0].detach().clone(), mesh, placements)
            )
        ]
        ref_opt = torch.optim.Muon(expected, lr=1e-3, momentum=0.95, nesterov=True)
        got_opt = ShardedMuon(actual, lr=1e-3, momentum=0.95, nesterov=True)
        for step in range(3):
            g = torch.randn(8, 12, device=device) * (0.2 * (step + 1))
            expected[0].grad = g.clone()
            actual[0].grad = distribute_tensor(g.clone(), mesh, placements)
            ref_opt.step()
            got_opt.step()
            torch.testing.assert_close(
                actual[0].full_tensor(), expected[0], rtol=2e-3, atol=3e-5
            )
            ref_opt.zero_grad()
            got_opt.zero_grad()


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
@pytest.mark.cuda
@requires_nccl(4)
def test_sharded_muon_2d_dp_tp_mesh_matches_single_device(tmp_path):
    run_distributed(
        _worker_2d_mesh,
        tmp_path,
        nprocs=4,
        backend="nccl",
        name="muon_2d",
        args=(4,),
        timeout=timedelta(seconds=120),
        single_thread=True,
    )
