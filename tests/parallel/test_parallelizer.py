"""Tests for the unified Parallelizer pipeline and PP + FSDP2 composition."""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointWrapper,
)
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from astrai.config import (
    ActivationCheckpointingConfig,
    DPConfig,
    LauncherConfig,
    ParallelConfig,
    PPConfig,
)
from astrai.parallel.executor.fsdp import FSDPExecutor
from astrai.parallel.parallelizer import (
    apply_activation_checkpointing,
    parallelize_model,
)
from astrai.parallel.schedule import Pipeline1F1BSchedule
from astrai.parallel.setup import spawn_parallel_fn
from astrai.parallel.topology import ParallelTopology
from astrai.trainer.strategy.supervised import SEQStrategy
from tests.support.capabilities import requires_nccl
from tests.support.models import make_seeded_gqa_model
from tests.support.trainer import create_train_config


def test_ac_rejects_short_class_name():
    with pytest.raises(ValueError, match="module:QualName"):
        ActivationCheckpointingConfig(mode="selective", targets=["MLP"])


def test_ac_selective_uses_checkpoint_wrapper_and_isinstance():
    model = make_seeded_gqa_model(torch.device("cpu"))
    cfg = ActivationCheckpointingConfig(
        mode="selective", targets=["astrai.model.components.mlp:MLP"]
    )
    apply_activation_checkpointing(model, cfg)
    wrapped = [m for m in model.modules() if isinstance(m, CheckpointWrapper)]
    assert len(wrapped) == len(model.model.layers)


def _pp2_fsdp2_worker():
    device = torch.device("cuda", torch.cuda.current_device())
    topology = ParallelTopology(
        world_size=dist.get_world_size(), pp_size=2, device_type="cuda"
    )
    assert topology.dp_size == 2 and topology.pp_size == 2

    ref = make_seeded_gqa_model(device)
    ref_cfg = ref.config

    torch.manual_seed(123)
    tokens = torch.randint(0, ref_cfg.backbone.vocab_size, (4, 17), device=device)
    inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

    ref_loss = F.cross_entropy(ref(inputs)["logits"].flatten(0, 1), labels.flatten())
    ref_loss.backward()

    train_cfg = create_train_config(
        dataset=type("_D", (), {"__len__": lambda self: 4, "length": 4})(),
        test_dir="unused",
        device="cuda",
        launcher=LauncherConfig(device_type="cuda"),
        parallel=ParallelConfig(dp=DPConfig(mode="fsdp", size=2), pp=PPConfig(size=2)),
        activation_checkpointing=ActivationCheckpointingConfig(mode="full"),
        grad_accum_steps=2,
    )
    executor = FSDPExecutor(
        grad_accum_steps=2, mesh=topology.mesh["dp"], reshard_after_forward=True
    )
    stage_model, boundaries = parallelize_model(
        lambda: make_seeded_gqa_model(device),
        train_cfg,
        topology,
        executor,
        device,
    )
    assert boundaries == [0, 1, 2]
    assert isinstance(stage_model, FSDPModule)
    assert any(isinstance(m, CheckpointWrapper) for m in stage_model.modules())

    strategy = SEQStrategy(stage_model, str(device), loss_backend="torch")
    schedule = Pipeline1F1BSchedule(
        executor, topology, batch_per_device=1, grad_accum_steps=2
    )
    dp_slice = slice(2 * topology.dp_rank, 2 * topology.dp_rank + 2)
    chunks = [
        ({"input_ids": inputs[i : i + 1], "target_ids": labels[i : i + 1]}, 1)
        for i in range(dp_slice.start, dp_slice.stop)
    ]
    measured_loss, _ = schedule.step(stage_model, strategy, chunks)
    torch.testing.assert_close(
        torch.tensor(measured_loss, device=device),
        ref_loss.detach(),
        rtol=1e-4,
        atol=1e-4,
    )

    ref_params = dict(ref.named_parameters())
    for name, param in stage_model.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        clean_name = name.replace("._checkpoint_wrapped_module", "")
        if clean_name == "lm_head.weight" and "lm_head.weight" not in ref_params:
            continue
        actual_grad = (
            param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
        )
        torch.testing.assert_close(
            actual_grad.float(),
            ref_params[clean_name].grad.float(),
            rtol=1e-3,
            atol=1e-4,
        )


@pytest.mark.distributed
@pytest.mark.cuda
@requires_nccl(4)
def test_pp2_fsdp2_matches_single_device():
    spawn_parallel_fn(_pp2_fsdp2_worker, world_size=4)
