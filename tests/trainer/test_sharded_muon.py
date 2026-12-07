"""Logical-matrix and multi-step DTensor optimizer state oracles on CUDA/NCCL."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

from astrai.optimization.optimizer.muon import sharded_update as module
from astrai.optimization.optimizer.muon.sharded_update import ShardedMuon
from tests.support.capabilities import requires_nccl


def _reference_muon_step(params, state, **options):
    """Exact Muon step without PyTorch 2.13's BF16 non-Nesterov momentum alias."""
    lr = options["lr"]
    weight_decay = options["weight_decay"]
    momentum = options["momentum"]
    nesterov = options["nesterov"]
    ns_coefficients = (3.4445, -4.775, 2.0315)
    ns_steps = options["ns_steps"]
    eps = 1e-7
    adjust_lr_fn = options["adjust_lr_fn"]
    with torch.no_grad():
        for param in params:
            grad = param.grad
            buf = state.setdefault(param, {}).setdefault(
                "momentum_buffer", torch.zeros_like(grad)
            )
            buf.lerp_(grad, 1 - momentum)
            update = grad.lerp(buf, momentum) if nesterov else buf.clone()
            ortho = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)
            adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)
            param.mul_(1 - lr * weight_decay)
            param.add_(ortho, alpha=-adjusted_lr)


def _worker(rank, world, rendezvous, output, batched=False):
    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=180),
    )
    try:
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
                                distribute_tensor(
                                    param.detach().clone(), mesh, [placement]
                                )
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
                                _reference_muon_step(expected, ref_state, **options)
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
                            assert len(calls) == (20 if batched else 15)
                            if batched:
                                assert (
                                    sum(shape == (2, 3, 7) for shape, _ in calls) == 5
                                )
                            assert {backend for _, backend in calls} == {
                                "auto" if mode == "auto" else "torch"
                            }
        # Unsupported logical rank must fail before momentum/parameter mutation.
        param = nn.Parameter(
            distribute_tensor(torch.ones(2, 3, 4, device=device), mesh, [Shard(0)])
        )
        param.grad = distribute_tensor(
            torch.ones(2, 3, 4, device=device), mesh, [Shard(0)]
        )
        before = param.full_tensor().clone()
        with pytest.raises(ValueError, match="2D"):
            ShardedMuon([param])
        torch.testing.assert_close(param.full_tensor(), before, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed
@pytest.mark.cuda
@pytest.mark.parametrize(
    "world", [pytest.param(n, marks=requires_nccl(n)) for n in (2, 4, 8)]
)
def test_sharded_muon_parameters_momentum_dispatch_and_resume(tmp_path, world):
    mp.spawn(
        _worker,
        args=(world, "file://" + str(tmp_path / "rendezvous"), str(tmp_path)),
        nprocs=world,
        join=True,
    )


@pytest.mark.distributed
@pytest.mark.cuda
@requires_nccl(2)
def test_batched_sharded_muon_preserves_momentum_and_resume(tmp_path):
    mp.spawn(
        _worker,
        args=(2, "file://" + str(tmp_path / "rendezvous"), str(tmp_path), True),
        nprocs=2,
        join=True,
    )
