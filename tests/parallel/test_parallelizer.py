"""Tests for 4D parallelization, PipelineUpdate+CP, and meta-device sharded init."""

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
    CPConfig,
    DPConfig,
    LauncherConfig,
    ParallelConfig,
    PPConfig,
    TPConfig,
)
from astrai.extension import op_backend
from astrai.parallel import (
    CPState,
    DDPExecutor,
    FSDPExecutor,
    ParallelTopology,
    parallelize_model,
    spawn_parallel_fn,
    validate_parallel_plan,
)
from astrai.parallel.runtime.dp import build_fsdp_mp_policy
from astrai.parallel.runtime.engine import (
    GradAccumSchedule,
    Pipeline1F1BSchedule,
    build_step_schedule,
)
from astrai.parallel.runtime.parallelizer import (
    apply_activation_checkpointing,
    init_sharded_weights,
    load_sharded_state_dict,
)
from astrai.parallel.sharding import full_tensor, local_view
from astrai.trainer.strategy.supervised import SEQStrategy
from tests.support.capabilities import requires_nccl
from tests.support.models import make_seeded_gqa_model
from tests.support.trainer import create_train_config


def _dummy_dataset(n: int = 8):
    return type("_D", (), {"__len__": lambda self: n, "length": n})()


def _make_stage_loader(full_state_dict):
    def _load(model):
        stage_keys = set(model.state_dict().keys())
        local_sd = {k: v for k, v in full_state_dict.items() if k in stage_keys}
        if (
            getattr(model, "tie_word_embeddings", False)
            and getattr(model, "is_last", False)
            and "lm_head.weight" in stage_keys
            and "lm_head.weight" not in local_sd
            and "model.embed_tokens.weight" in full_state_dict
        ):
            local_sd["lm_head.weight"] = full_state_dict["model.embed_tokens.weight"]
        load_sharded_state_dict(model, local_sd, strict=True)

    return _load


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


def test_validate_parallel_plan_4d_combinations():
    base_kwargs = dict(
        dataset=_dummy_dataset(), test_dir="unused", device="cpu", strategy="seq"
    )

    # Allowed 4D combinations.
    for parallel in (
        ParallelConfig(
            dp=DPConfig(mode="fsdp", size=1),
            cp=CPConfig(size=2),
            tp=TPConfig(size=2, sequence_parallel=False),
        ),
        ParallelConfig(
            dp=DPConfig(mode="fsdp", size=1),
            pp=PPConfig(size=2),
            cp=CPConfig(size=2),
        ),
        ParallelConfig(
            dp=DPConfig(mode="fsdp", size=1),
            pp=PPConfig(size=2),
            tp=TPConfig(size=2),
        ),
        ParallelConfig(
            dp=DPConfig(mode="fsdp", size=2),
            pp=PPConfig(size=2),
            cp=CPConfig(size=2),
            tp=TPConfig(size=2, sequence_parallel=False),
        ),
    ):
        cfg = create_train_config(**base_kwargs, parallel=parallel)
        validate_parallel_plan(cfg)

    # CP + SP is explicitly rejected.
    cp_sp_cfg = create_train_config(
        **base_kwargs,
        parallel=ParallelConfig(
            dp=DPConfig(mode="fsdp", size=1),
            cp=CPConfig(size=2),
            tp=TPConfig(size=2, sequence_parallel=True),
        ),
    )
    with pytest.raises(NotImplementedError, match="sequence_parallel"):
        validate_parallel_plan(cp_sp_cfg)

    # PP + tied embeddings + loss_parallel is rejected, untied is allowed.
    pp_lp_cfg = create_train_config(
        **base_kwargs,
        parallel=ParallelConfig(
            dp=DPConfig(mode="fsdp", size=1),
            pp=PPConfig(size=2),
            tp=TPConfig(size=2, loss_parallel=True),
        ),
    )
    with pytest.raises(NotImplementedError, match="loss_parallel"):
        validate_parallel_plan(pp_lp_cfg, {"lm": {"tie_word_embeddings": True}})
    validate_parallel_plan(pp_lp_cfg, {"lm": {"tie_word_embeddings": False}})


def _meta_fsdp2_gloo_worker():
    device = torch.device("cpu")
    topology = ParallelTopology(world_size=dist.get_world_size(), device_type="cpu")
    ref = make_seeded_gqa_model(device)
    ref_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    ref_freqs = ref.model.rotary_embeddings["gqa"].freqs_cis.detach().clone()

    torch.manual_seed(99)
    tokens = torch.randint(0, ref.config.backbone.vocab_size, (2, 17))
    inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    ref_loss = F.cross_entropy(ref(inputs)["logits"].flatten(0, 1), labels.flatten())
    ref_loss.backward()

    train_cfg = create_train_config(
        dataset=_dummy_dataset(2),
        test_dir="unused",
        device="cpu",
        launcher=LauncherConfig(backend="gloo", device_type="cpu"),
        parallel=ParallelConfig(dp=DPConfig(mode="fsdp", size=2)),
    )
    executor = FSDPExecutor(grad_accum_steps=1, mesh=topology.dp_cp_mesh)
    sharded, _ = parallelize_model(
        lambda: make_seeded_gqa_model(torch.device("meta")),
        train_cfg,
        topology,
        executor,
        device,
        use_meta=True,
        load_state_fn=lambda m: load_sharded_state_dict(m, ref_sd, strict=True),
    )

    # Non-persistent RoPE buffer must be rebuilt cleanly from meta.
    actual_freqs = sharded.model.rotary_embeddings["gqa"].freqs_cis
    assert torch.isfinite(actual_freqs).all()
    torch.testing.assert_close(actual_freqs, ref_freqs)

    local_idx = topology.dp_rank
    out = sharded(inputs[local_idx : local_idx + 1])["logits"]
    loss = F.cross_entropy(
        out.flatten(0, 1), labels[local_idx : local_idx + 1].flatten()
    )
    loss.backward()

    ref_params = dict(ref.named_parameters())
    for name, param in sharded.named_parameters():
        assert param.grad is not None
        actual_grad = full_tensor(param.grad)
        torch.testing.assert_close(
            actual_grad.float(), ref_params[name].grad.float(), rtol=1e-4, atol=1e-4
        )


@pytest.mark.distributed
def test_meta_init_fsdp2_gloo_matches_materialized():
    spawn_parallel_fn(
        _meta_fsdp2_gloo_worker, world_size=2, backend="gloo", device_type="cpu"
    )


def _meta_2d_fsdp_tp_gloo_worker():
    device = torch.device("cpu")
    topology = ParallelTopology(
        world_size=dist.get_world_size(), tp_size=2, device_type="cpu"
    )
    ref = make_seeded_gqa_model(device)
    ref_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    torch.manual_seed(101)
    tokens = torch.randint(0, ref.config.backbone.vocab_size, (2, 17))
    inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    ref_loss = F.cross_entropy(ref(inputs)["logits"].flatten(0, 1), labels.flatten())
    ref_loss.backward()

    train_cfg = create_train_config(
        dataset=_dummy_dataset(2),
        test_dir="unused",
        device="cpu",
        launcher=LauncherConfig(backend="gloo", device_type="cpu"),
        parallel=ParallelConfig(dp=DPConfig(mode="fsdp", size=2), tp=TPConfig(size=2)),
    )
    executor = FSDPExecutor(grad_accum_steps=1, mesh=topology.dp_cp_mesh)
    sharded, _ = parallelize_model(
        lambda: make_seeded_gqa_model(torch.device("meta")),
        train_cfg,
        topology,
        executor,
        device,
        use_meta=True,
        load_state_fn=lambda m: load_sharded_state_dict(m, ref_sd, strict=True),
    )

    local_idx = topology.dp_rank
    out = sharded(inputs[local_idx : local_idx + 1])["logits"]
    loss = F.cross_entropy(
        out.flatten(0, 1), labels[local_idx : local_idx + 1].flatten()
    )
    loss.backward()

    ref_params = dict(ref.named_parameters())
    for name, param in sharded.named_parameters():
        assert param.grad is not None
        actual_grad = full_tensor(param.grad)
        torch.testing.assert_close(
            actual_grad.float(), ref_params[name].grad.float(), rtol=1e-4, atol=1e-4
        )

    # Also verify from-scratch init_sharded_weights resets RMSNorm to 1.0 and syncs replicas.
    fresh, _ = parallelize_model(
        lambda: make_seeded_gqa_model(torch.device("meta")),
        train_cfg,
        topology,
        FSDPExecutor(grad_accum_steps=1, mesh=topology.dp_cp_mesh),
        device,
        use_meta=True,
        load_state_fn=lambda m: init_sharded_weights(
            m, topology, compute_device=device
        ),
    )
    norm_w = full_tensor(fresh.model.norm.weight)
    torch.testing.assert_close(norm_w, torch.ones_like(norm_w))


@pytest.mark.distributed
def test_meta_init_2d_fsdp_tp_gloo_matches_materialized():
    spawn_parallel_fn(
        _meta_2d_fsdp_tp_gloo_worker, world_size=4, backend="gloo", device_type="cpu"
    )


def _pp2_tp2_gloo_worker():
    device = torch.device("cpu")
    topology = ParallelTopology(
        world_size=dist.get_world_size(), pp_size=2, tp_size=2, device_type="cpu"
    )
    assert topology.pp_size == 2 and topology.tp_size == 2

    ref = make_seeded_gqa_model(device)
    ref_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    torch.manual_seed(202)
    tokens = torch.randint(0, ref.config.backbone.vocab_size, (2, 17))
    inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    ref_loss = F.cross_entropy(ref(inputs)["logits"].flatten(0, 1), labels.flatten())
    ref_loss.backward()
    ref_norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), max_norm=0.5)

    train_cfg = create_train_config(
        dataset=_dummy_dataset(2),
        test_dir="unused",
        device="cpu",
        launcher=LauncherConfig(backend="gloo", device_type="cpu"),
        parallel=ParallelConfig(
            dp=DPConfig(mode="ddp", size=1),
            pp=PPConfig(size=2),
            tp=TPConfig(size=2),
        ),
        grad_accum_steps=2,
    )
    executor = DDPExecutor(grad_accum_steps=2, mesh=topology.dp_cp_mesh)
    stage_model, boundaries = parallelize_model(
        lambda: make_seeded_gqa_model(torch.device("meta")),
        train_cfg,
        topology,
        executor,
        device,
        use_meta=True,
        load_state_fn=_make_stage_loader(ref_sd),
    )
    assert boundaries == [0, 1, 2]

    strategy = SEQStrategy(stage_model, "cpu", loss_backend="torch")
    schedule = build_step_schedule(
        executor, topology, batch_per_device=1, grad_accum_steps=2
    )
    chunks = [
        ({"input_ids": inputs[i : i + 1], "target_ids": labels[i : i + 1]}, 1)
        for i in range(2)
    ]
    measured_loss, _ = schedule.step(stage_model, strategy, chunks)
    torch.testing.assert_close(
        torch.tensor(measured_loss), ref_loss.detach(), rtol=1e-4, atol=1e-4
    )

    measured_norm = schedule.clip_grad_norm(stage_model, max_norm=0.5)
    torch.testing.assert_close(
        torch.tensor(measured_norm), ref_norm.detach().float(), rtol=1e-3, atol=1e-4
    )

    ref_params = dict(ref.named_parameters())
    for name, param in stage_model.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        if name == "lm_head.weight" and "lm_head.weight" not in ref_params:
            continue
        actual_grad = full_tensor(param.grad)
        torch.testing.assert_close(
            actual_grad.float(), ref_params[name].grad.float(), rtol=1e-3, atol=1e-4
        )


@pytest.mark.distributed
def test_pp2_tp2_gloo_matches_single_device():
    spawn_parallel_fn(
        _pp2_tp2_gloo_worker, world_size=4, backend="gloo", device_type="cpu"
    )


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
        dataset=_dummy_dataset(4),
        test_dir="unused",
        device="cuda",
        launcher=LauncherConfig(device_type="cuda"),
        parallel=ParallelConfig(dp=DPConfig(mode="fsdp", size=2), pp=PPConfig(size=2)),
        activation_checkpointing=ActivationCheckpointingConfig(mode="full"),
        grad_accum_steps=2,
    )
    executor = FSDPExecutor(
        grad_accum_steps=2, mesh=topology.dp_cp_mesh, reshard_after_forward=True
    )
    stage_model, boundaries = parallelize_model(
        lambda: make_seeded_gqa_model(device), train_cfg, topology, executor, device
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


def _meta_fsdp2_cpu_offload_cuda_worker():
    device = torch.device("cuda", torch.cuda.current_device())
    topology = ParallelTopology(world_size=dist.get_world_size(), device_type="cuda")
    ref = make_seeded_gqa_model(device)
    ref_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}

    torch.manual_seed(303)
    tokens = torch.randint(0, ref.config.backbone.vocab_size, (2, 17), device=device)
    inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    ref_loss = F.cross_entropy(ref(inputs)["logits"].flatten(0, 1), labels.flatten())
    ref_loss.backward()

    train_cfg = create_train_config(
        dataset=_dummy_dataset(2),
        test_dir="unused",
        device="cuda",
        launcher=LauncherConfig(device_type="cuda"),
        parallel=ParallelConfig(dp=DPConfig(mode="fsdp", size=2, cpu_offload=True)),
    )
    executor = FSDPExecutor(
        grad_accum_steps=1, mesh=topology.dp_cp_mesh, cpu_offload=True
    )
    sharded, _ = parallelize_model(
        lambda: make_seeded_gqa_model(torch.device("meta")),
        train_cfg,
        topology,
        executor,
        device,
        use_meta=True,
        load_state_fn=lambda m: load_sharded_state_dict(m, ref_sd, strict=True),
    )

    for p in sharded.parameters():
        local = local_view(p)
        assert local.device.type == "cpu"
        if local.numel() > 0:
            assert local.is_pinned()
    assert sharded.model.rotary_embeddings["gqa"].freqs_cis.device == device

    idx = topology.dp_rank
    out = sharded(inputs[idx : idx + 1])["logits"]
    loss = F.cross_entropy(out.flatten(0, 1), labels[idx : idx + 1].flatten())
    loss.backward()

    ref_params = dict(ref.named_parameters())
    for name, param in sharded.named_parameters():
        assert param.grad is not None
        actual_grad = full_tensor(param.grad).to(device)
        torch.testing.assert_close(
            actual_grad.float(), ref_params[name].grad.float(), rtol=1e-3, atol=1e-4
        )


@pytest.mark.distributed
@pytest.mark.cuda
@requires_nccl(2)
def test_meta_init_fsdp2_cpu_offload_cuda():
    spawn_parallel_fn(_meta_fsdp2_cpu_offload_cuda_worker, world_size=2)


def _cp2_tp2_cuda_worker():
    device = torch.device("cuda", torch.cuda.current_device())
    topology = ParallelTopology(
        world_size=dist.get_world_size(), cp_size=2, tp_size=2, device_type="cuda"
    )
    assert topology.cp_size == 2 and topology.tp_size == 2

    with op_backend(attention="torch"):
        ref = make_seeded_gqa_model(device, dtype=torch.bfloat16)
        ref_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}

        torch.manual_seed(404)
        tokens = torch.randint(
            0, ref.config.backbone.vocab_size, (2, 33), device=device
        )
        inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
        ref_loss = F.cross_entropy(
            ref(inputs)["logits"].flatten(0, 1).float(), labels.flatten()
        )
        ref_loss.backward()

        train_cfg = create_train_config(
            dataset=_dummy_dataset(2),
            test_dir="unused",
            device="cuda",
            launcher=LauncherConfig(device_type="cuda"),
            parallel=ParallelConfig(
                dp=DPConfig(mode="fsdp", size=1),
                cp=CPConfig(size=2),
                tp=TPConfig(size=2, sequence_parallel=False),
            ),
        )
        mp_policy = build_fsdp_mp_policy("bfloat16", "bfloat16")
        executor = FSDPExecutor(
            grad_accum_steps=1, mesh=topology.dp_cp_mesh, mp_policy=mp_policy
        )
        model, _ = parallelize_model(
            lambda: make_seeded_gqa_model(torch.device("meta"), dtype=torch.bfloat16),
            train_cfg,
            topology,
            executor,
            device,
            use_meta=True,
            load_state_fn=lambda m: load_sharded_state_dict(m, ref_sd, strict=True),
        )
        cp = CPState(topology)
        strategy = SEQStrategy(model, str(device), loss_backend="torch")
        schedule = GradAccumSchedule(executor, topology=topology, cp=cp)
        measured_loss, _ = schedule.step(
            model, strategy, [({"input_ids": inputs, "target_ids": labels}, 2)]
        )
        torch.testing.assert_close(
            torch.tensor(measured_loss, device=device),
            ref_loss.detach(),
            rtol=2e-2,
            atol=2e-2,
        )

        ref_params = dict(ref.named_parameters())
        for name, param in model.named_parameters():
            assert param.grad is not None, f"missing grad for {name}"
            actual_grad = full_tensor(param.grad)
            torch.testing.assert_close(
                actual_grad.float(),
                ref_params[name].grad.float(),
                rtol=5e-2,
                atol=2e-2,
            )


@pytest.mark.distributed
@pytest.mark.cuda
@requires_nccl(4)
def test_cp2_tp2_cuda_matches_single_device():
    spawn_parallel_fn(_cp2_tp2_cuda_worker, world_size=4)


def _pp2_cp2_cuda_worker():
    device = torch.device("cuda", torch.cuda.current_device())
    topology = ParallelTopology(
        world_size=dist.get_world_size(), pp_size=2, cp_size=2, device_type="cuda"
    )
    assert topology.pp_size == 2 and topology.cp_size == 2

    with op_backend(attention="torch"):
        ref = make_seeded_gqa_model(device, dtype=torch.bfloat16)
        ref_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}

        torch.manual_seed(505)
        tokens = torch.randint(
            0, ref.config.backbone.vocab_size, (2, 33), device=device
        )
        inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
        ref_loss = F.cross_entropy(
            ref(inputs)["logits"].flatten(0, 1).float(), labels.flatten()
        )
        ref_loss.backward()

        train_cfg = create_train_config(
            dataset=_dummy_dataset(2),
            test_dir="unused",
            device="cuda",
            launcher=LauncherConfig(device_type="cuda"),
            parallel=ParallelConfig(
                dp=DPConfig(mode="fsdp", size=1),
                pp=PPConfig(size=2),
                cp=CPConfig(size=2),
            ),
            grad_accum_steps=2,
        )
        mp_policy = build_fsdp_mp_policy("bfloat16", "bfloat16")
        executor = FSDPExecutor(
            grad_accum_steps=2, mesh=topology.dp_cp_mesh, mp_policy=mp_policy
        )
        stage_model, boundaries = parallelize_model(
            lambda: make_seeded_gqa_model(torch.device("meta"), dtype=torch.bfloat16),
            train_cfg,
            topology,
            executor,
            device,
            use_meta=True,
            load_state_fn=_make_stage_loader(ref_sd),
        )
        assert boundaries == [0, 1, 2]
        cp = CPState(topology)
        strategy = SEQStrategy(stage_model, str(device), loss_backend="torch")
        schedule = build_step_schedule(
            executor, topology, batch_per_device=1, grad_accum_steps=2, cp=cp
        )
        chunks = [
            ({"input_ids": inputs[i : i + 1], "target_ids": labels[i : i + 1]}, 1)
            for i in range(2)
        ]
        measured_loss, _ = schedule.step(stage_model, strategy, chunks)
        torch.testing.assert_close(
            torch.tensor(measured_loss, device=device),
            ref_loss.detach(),
            rtol=2e-2,
            atol=2e-2,
        )

        ref_params = dict(ref.named_parameters())
        for name, param in stage_model.named_parameters():
            assert param.grad is not None, f"missing grad for {name}"
            if name == "lm_head.weight" and "lm_head.weight" not in ref_params:
                continue
            actual_grad = full_tensor(param.grad)
            torch.testing.assert_close(
                actual_grad.float(),
                ref_params[name].grad.float(),
                rtol=5e-2,
                atol=2e-2,
            )

        with torch.no_grad():
            eval_loss = schedule.eval_step(
                stage_model, strategy, {"input_ids": inputs, "target_ids": labels}
            )
        torch.testing.assert_close(
            eval_loss.float(), ref_loss.detach().float(), rtol=2e-2, atol=2e-2
        )


@pytest.mark.distributed
@pytest.mark.cuda
@requires_nccl(4)
def test_pp2_cp2_cuda_matches_single_device():
    spawn_parallel_fn(_pp2_cp2_cuda_worker, world_size=4)
