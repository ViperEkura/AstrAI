"""Tensor-parallel training-path equivalence tests.

Spawns two ranks (nccl, one GPU each) and checks that the production TP
path — TPState.shard chunking the plan-matched Linear weights and patching
their forward with a rowwise all-reduce — reproduces the single-device
forward and backward of the same tiny GQA model.

Each rank evaluates the full loss on its own shard of the weights, so a
rank's gradient is already the exact single-device gradient of its chunk:
comparisons are local, no cross-rank reduction is needed.
"""

import pytest
import torch
import torch.distributed as dist

from astrai.config import TPConfig
from astrai.parallel import ParallelTopology, spawn_parallel_fn
from astrai.parallel.runtime.tp import apply_tensor_parallel
from astrai.parallel.sharding import full_tensor, local_view
from tests.support.capabilities import skip_no_multi_device
from tests.support.models import make_seeded_gqa_model

SEQ_LEN = 64

BATCH = 2

_SHARD_DIMS = {
    "q_proj": 0,
    "k_proj": 0,
    "v_proj": 0,
    "o_proj": 1,
    "up": 0,
    "gate": 0,
    "down": 1,
}


def _reference(model, input_ids, target_ids):
    logits = model(input_ids=input_ids)["logits"]
    loss = (
        torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_ids.flatten(), reduction="sum"
        )
        / target_ids.numel()
    )
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    model.zero_grad(set_to_none=True)
    return logits.detach().clone(), loss.detach(), grads


def _tp_equivalence_worker(*, sequence_parallel: bool = False):
    device = torch.device("cuda", torch.cuda.current_device())
    topology = ParallelTopology(
        world_size=dist.get_world_size(), tp_size=2, device_type="cuda"
    )
    model = make_seeded_gqa_model(device, max_position_embeddings=SEQ_LEN)

    torch.manual_seed(11)
    input_ids = torch.randint(
        0, model.config.backbone.vocab_size, (BATCH, SEQ_LEN), device=device
    )
    target_ids = torch.randint(
        0, model.config.backbone.vocab_size, (BATCH, SEQ_LEN), device=device
    )

    # Both ranks hold identical weights, so each verifies the single-device
    # reference locally before the same model object is sharded in place.
    ref_logits, ref_loss, ref_grads = _reference(model, input_ids, target_ids)

    apply_tensor_parallel(
        model,
        topology.tp_mesh,
        TPConfig(size=2, sequence_parallel=sequence_parallel),
    )
    logits = model(input_ids=input_ids)["logits"]
    torch.testing.assert_close(logits, ref_logits, rtol=1e-5, atol=1e-5)
    loss = (
        torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_ids.flatten(), reduction="sum"
        )
        / target_ids.numel()
    )
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"no grad for {name}"
        ref_grad = ref_grads[name]
        param_base = name.rsplit(".", 1)[0]
        shard_key = next((k for k in _SHARD_DIMS if param_base.endswith(k)), None)
        if shard_key is None:
            actual = full_tensor(param.grad)
            torch.testing.assert_close(actual, ref_grad, rtol=1e-4, atol=1e-5)
        else:
            local = local_view(param.grad)
            expected = ref_grad.chunk(2, dim=_SHARD_DIMS[shard_key])[topology.tp_rank]
            torch.testing.assert_close(local, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.cuda
@skip_no_multi_device
def test_tp2_matches_single_device():
    spawn_parallel_fn(_tp_equivalence_worker, world_size=2, sequence_parallel=False)


@pytest.mark.cuda
@skip_no_multi_device
def test_tp2_sequence_parallel_matches_single_device():
    spawn_parallel_fn(_tp_equivalence_worker, world_size=2, sequence_parallel=True)
