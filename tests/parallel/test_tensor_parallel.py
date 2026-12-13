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

from astrai.parallel.setup import spawn_parallel_fn
from astrai.parallel.topology import ParallelTopology
from astrai.parallel.tp import TPState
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
            logits.flatten(0, 1),
            target_ids.flatten(),
            reduction="sum",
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


def _tp_equivalence_worker():
    device = torch.device("cuda", torch.cuda.current_device())
    topology = ParallelTopology(
        world_size=dist.get_world_size(), tp_size=2, device_type="cuda"
    )
    model = make_seeded_gqa_model(device, max_position_embeddings=SEQ_LEN)

    torch.manual_seed(11)
    input_ids = torch.randint(
        0, model.config.vocab_size, (BATCH, SEQ_LEN), device=device
    )
    target_ids = torch.randint(
        0, model.config.vocab_size, (BATCH, SEQ_LEN), device=device
    )

    # Both ranks hold identical weights, so each verifies the single-device
    # reference locally before the same model object is sharded in place.
    ref_logits, ref_loss, ref_grads = _reference(model, input_ids, target_ids)

    tp = TPState(topology)
    with tp.shard(model):
        logits = model(input_ids=input_ids)["logits"]
        # Output precision: the tp forward reproduces the single-device
        # logits elementwise (only gemm-split accumulation-order noise;
        # fp32 tiny model keeps it at float-eps level).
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
                # replicated parameter (embed/lm_head/norms): exact grad
                torch.testing.assert_close(param.grad, ref_grad, rtol=1e-5, atol=1e-6)
            else:
                local = param.grad
                expected = ref_grad.chunk(2, dim=_SHARD_DIMS[shard_key])[
                    topology.tp_rank
                ]
                torch.testing.assert_close(local, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.cuda
@skip_no_multi_device
def test_tp2_matches_single_device():
    spawn_parallel_fn(_tp_equivalence_worker, world_size=2)


def _ddp_compile_unwrap_worker():
    from astrai.parallel.executor import DDPExecutor

    class _CompiledWrapper(torch.nn.Module):
        """Mimics torch.compile OptimizedModule's _orig_mod wrapping."""

        def __init__(self, mod):
            super().__init__()
            self._orig_mod = mod

        def forward(self, *args, **kwargs):
            return self._orig_mod(*args, **kwargs)

    torch.manual_seed(5)
    base = torch.nn.Linear(4, 4)
    executor = DDPExecutor(grad_accum_dtype="model")
    ddp_model = executor._prepare_model(base)
    compiled = _CompiledWrapper(ddp_model)

    # model_for_inference unwraps _orig_mod + DDP back to the raw module.
    assert executor.model_for_inference(compiled) is base

    # model_state_dict strips both _orig_mod. and module. prefixes.
    sd = executor.model_state_dict(compiled)
    assert set(sd) == {"weight", "bias"}

    # _no_sync engages DDP.no_sync() even when wrapped in _orig_mod.
    assert ddp_model.require_backward_grad_sync is True
    with executor.accumulate_explicit(compiled, sync=False):
        assert ddp_model.require_backward_grad_sync is False
    assert ddp_model.require_backward_grad_sync is True


@pytest.mark.distributed
def test_ddp_executor_unwraps_torch_compile_orig_mod():
    spawn_parallel_fn(
        _ddp_compile_unwrap_worker,
        world_size=2,
        backend="gloo",
        device_type="cpu",
        process_group_timeout=30.0,
    )


def _tp2_clip_and_checkpoint_worker(ckpt_dir: str):
    import copy
    from pathlib import Path

    from astrai.model.autoregressive_lm import AutoRegressiveLM
    from astrai.model.components.linear import Linear
    from astrai.parallel.executor import DDPExecutor, FSDPExecutor
    from astrai.serialization import Checkpoint

    device = torch.device("cpu")
    topology = ParallelTopology(
        world_size=dist.get_world_size(), tp_size=2, device_type="cpu"
    )

    # --- Part 1: Full tiny GQA model under TP=2 + DDPExecutor ---
    model = make_seeded_gqa_model(device, max_position_embeddings=32)
    ref_model = copy.deepcopy(model)
    torch.manual_seed(23)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 16), device=device)
    target_ids = torch.randint(0, model.config.vocab_size, (2, 16), device=device)

    ref_logits = ref_model(input_ids=input_ids)["logits"]
    ref_loss = torch.nn.functional.cross_entropy(
        ref_logits.flatten(0, 1), target_ids.flatten()
    )
    ref_loss.backward()
    ref_norm = float(torch.nn.utils.clip_grad_norm_(ref_model.parameters(), 0.25))
    ref_clipped_grads = {
        name: p.grad.detach().clone() for name, p in ref_model.named_parameters()
    }
    ref_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    with TPState(topology).shard(model):
        executor = DDPExecutor(
            process_group=topology.dp_group, grad_accum_dtype="model"
        )
        wrapped = executor._prepare_model(model)
        optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.01)

        logits = wrapped(input_ids=input_ids)["logits"]
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_ids.flatten()
        )
        loss.backward()

        tp_norm = executor.clip_grad_norm(wrapped, 0.25)
        assert tp_norm == pytest.approx(ref_norm, rel=1e-4, abs=1e-5)

        for name, param in model.named_parameters():
            param_base = name.rsplit(".", 1)[0]
            shard_key = next((k for k in _SHARD_DIMS if param_base.endswith(k)), None)
            if shard_key is None:
                torch.testing.assert_close(
                    param.grad, ref_clipped_grads[name], rtol=1e-4, atol=1e-5
                )
            else:
                expected = ref_clipped_grads[name].chunk(2, dim=_SHARD_DIMS[shard_key])[
                    topology.tp_rank
                ]
                torch.testing.assert_close(param.grad, expected, rtol=1e-4, atol=1e-5)

        # Checkpoint context: only rank 0 gets unsharded state_dict; rank 1 gets None.
        save_path = Path(ckpt_dir) / "tp2_ckpt"
        with executor.checkpoint_context(
            wrapped, optimizer=optimizer, export_dtype=None
        ) as (state_dict, _):
            if topology.tp_rank == 0:
                assert state_dict is not None
                assert set(state_dict) == set(ref_sd)
                for key, expected in ref_sd.items():
                    torch.testing.assert_close(
                        state_dict[key], expected, rtol=1e-5, atol=1e-6
                    )
                ckpt = Checkpoint(
                    state_dict=state_dict,
                    epoch=0,
                    consumed_samples=2,
                    config=model.config.to_dict(),
                )
                ckpt.save(str(save_path))
            else:
                assert state_dict is None

        # Every rank sees the published checkpoint and can load it into an unsharded model.
        reloaded_ckpt = Checkpoint.load(str(save_path))
        restored = AutoRegressiveLM(model.config)
        restored.load_state_dict(reloaded_ckpt.state_dict, strict=True)
        for key, expected in ref_sd.items():
            torch.testing.assert_close(
                restored.state_dict()[key], expected, rtol=1e-5, atol=1e-6
            )

    # --- Part 2: Rowwise bias counting in clip_grad_norm & rescaling on gather ---
    class _BiasMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = Linear(8, 8, bias=True)
            self.down = Linear(8, 8, bias=True)

        def forward(self, x):
            return self.down(torch.relu(self.up(x)))

    torch.manual_seed(31)
    bias_model = _BiasMLP()
    bias_ref = copy.deepcopy(bias_model)
    x = torch.randn(3, 8)
    bias_ref(x).square().mean().backward()
    bias_ref_norm = float(torch.nn.utils.clip_grad_norm_(bias_ref.parameters(), 0.1))

    with TPState(topology).shard(bias_model, plan={"up": "colwise", "down": "rowwise"}):
        bias_exec = DDPExecutor(
            process_group=topology.dp_group, grad_accum_dtype="model"
        )
        bias_wrapped = bias_exec._prepare_model(bias_model)
        bias_wrapped(x).square().mean().backward()
        bias_tp_norm = bias_exec.clip_grad_norm(bias_wrapped, 0.1)
        assert bias_tp_norm == pytest.approx(bias_ref_norm, rel=1e-4, abs=1e-5)
        gathered_sd = bias_exec.model_state_dict(bias_wrapped)
        for key, expected in bias_ref.state_dict().items():
            torch.testing.assert_close(gathered_sd[key], expected, rtol=1e-5, atol=1e-6)

    # --- Part 3: FSDPExecutor + TP=2 clip_grad_norm & model_state_dict ---
    fsdp_model = make_seeded_gqa_model(device, max_position_embeddings=32)
    with TPState(topology).shard(fsdp_model):
        fsdp_exec = FSDPExecutor(mesh=topology.mesh["dp"])
        fsdp_wrapped = fsdp_exec._prepare_model(fsdp_model)
        fsdp_logits = fsdp_wrapped(input_ids=input_ids)["logits"]
        fsdp_loss = torch.nn.functional.cross_entropy(
            fsdp_logits.flatten(0, 1), target_ids.flatten()
        )
        fsdp_loss.backward()
        fsdp_norm = fsdp_exec.clip_grad_norm(fsdp_wrapped, 0.25)
        assert fsdp_norm == pytest.approx(ref_norm, rel=1e-4, abs=1e-5)

        fsdp_sd = fsdp_exec.model_state_dict(fsdp_wrapped)
        if topology.tp_rank == 0:
            assert fsdp_sd is not None
            assert set(fsdp_sd) == set(ref_sd)
            for key, expected in ref_sd.items():
                torch.testing.assert_close(fsdp_sd[key], expected, rtol=1e-5, atol=1e-6)
        else:
            assert fsdp_sd is None


@pytest.mark.distributed
def test_tp2_clip_grad_norm_and_checkpoint_gather_gloo(tmp_path):
    spawn_parallel_fn(
        _tp2_clip_and_checkpoint_worker,
        world_size=2,
        backend="gloo",
        device_type="cpu",
        process_group_timeout=30.0,
        ckpt_dir=str(tmp_path),
    )
