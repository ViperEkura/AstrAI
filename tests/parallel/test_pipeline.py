"""Tests for pipeline parallelism, 1F1B scheduling, checkpoint gathering, and decoupled execution."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from astrai.config import ComponentSpec, ModelConfig
from astrai.model.architectures.autoregressive_lm import AutoRegressiveLM
from astrai.parallel import NoneExecutor, build_topology
from astrai.parallel.comm import find_free_port
from astrai.parallel.runtime.engine import Pipeline1F1BSchedule
from astrai.parallel.runtime.pipe import (
    DecoderStage,
    OpKind,
    PipelineUpdate,
    build_1f1b_schedule,
    gather_pp_checkpoint,
)
from astrai.trainer.components import build_optimizer_component
from astrai.trainer.strategy import SFTStrategy
from astrai.trainer.strategy.supervised import SEQStrategy
from tests.support.capabilities import requires_nccl, run_distributed
from tests.support.models import make_tiny_config


def _compare(rank, device_type):
    device = (
        torch.device(device_type, rank)
        if device_type == "cuda"
        else torch.device("cpu")
    )
    mesh = init_device_mesh(device_type, (2, 2), mesh_dim_names=("dp", "pp"))
    torch.manual_seed(82)
    cfg = ModelConfig.from_dict(
        dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            max_position_embeddings=32,
            rms_norm_eps=1e-5,
            tie_word_embeddings=False,
            attention=dict(default_type="gqa", num_heads=2, num_kv_heads=1),
        )
    )
    reference = AutoRegressiveLM(cfg).to(device)
    spec = ComponentSpec(type="muon_adamw", params={"lr": 2e-4})
    ref_opt = build_optimizer_component(spec, reference)
    stage = DecoderStage(deepcopy(reference), [0, 2, 3], rank % 2, checkpoint_layers=1)
    update = PipelineUpdate(stage, mesh, 1, 8, 2)
    sharded = ComponentSpec(type="muon_adamw", params={"lr": 2e-4, "shard_state": True})
    opt = build_optimizer_component(
        sharded, stage, process_group=mesh["dp"].get_group()
    )
    stage_strategy = SEQStrategy(stage, str(device))
    schedule = Pipeline1F1BSchedule(
        NoneExecutor(grad_accum_steps=2),
        SimpleNamespace(
            dp_rank=rank // 2,
            pp_rank=rank % 2,
            cp_rank=0,
            tp_rank=0,
            pp_group=mesh["pp"].get_group(),
            mesh=mesh,
        ),
        grad_accum_steps=2,
    )
    for _ in range(2):
        tokens = torch.randint(64, (4, 9), device=device)
        inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
        ref_opt.zero_grad()
        loss = F.cross_entropy(
            reference(inputs)["logits"].flatten(0, 1), labels.flatten()
        )
        with torch.no_grad():
            measured_val = schedule.eval_step(
                stage, stage_strategy, {"input_ids": inputs, "target_ids": labels}
            )
        torch.testing.assert_close(measured_val, loss)
        loss.backward()
        opt.zero_grad()
        part = slice(2 * (rank // 2), 2 * (rank // 2) + 2)
        measured = update.backward(inputs[part], labels[part], strategy=stage_strategy)
        torch.testing.assert_close(measured, loss)
        full = dict(reference.named_parameters())
        for name, param in stage.named_parameters():
            torch.testing.assert_close(
                param.main_grad,
                full[name.replace("._checkpoint_wrapped_module", "")].grad,
                atol=2e-6,
                rtol=1e-4,
            )
        norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.3)
        torch.testing.assert_close(update.clip_grad_norm(0.3), norm)
        opt.step()
        ref_opt.step()
        for name, param in stage.named_parameters():
            torch.testing.assert_close(
                param, full[name.replace("._checkpoint_wrapped_module", "")]
            )


@pytest.mark.parametrize(
    "device_type",
    ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_nccl(4)])],
)
def test_pipeline_matches_full_model(tmp_path, device_type):
    backend = "nccl" if device_type == "cuda" else "gloo"
    run_distributed(
        _compare,
        tmp_path,
        nprocs=4,
        backend=backend,
        args=(device_type,),
        single_thread=True,
    )


@pytest.mark.parametrize(
    "device_type",
    ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_nccl(4)])],
)
def test_train_cli_resumes_pipeline_window(tmp_path, device_type):
    import json
    import subprocess
    import sys

    import numpy as np
    import yaml
    from safetensors.torch import load_file
    from torch.utils._pytree import tree_flatten

    cfg = ModelConfig.from_dict(
        dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            max_position_embeddings=16,
            rms_norm_eps=1e-5,
            tie_word_embeddings=False,
            attention=dict(default_type="gqa", num_heads=2, num_kv_heads=1),
        )
    )
    initial, data = tmp_path / "initial", tmp_path / "data"
    AutoRegressiveLM(cfg).save_pretrained(initial)
    data.mkdir()
    seq = np.arange(41, dtype=np.int32)
    seq.tofile(data / "sequence.bin")
    (data / "meta.json").write_text(
        json.dumps({"sequence": {"shape": [41], "dtype": "int32"}})
    )
    config = {
        "data": {
            "train_type": "seq",
            "data_root_path": str(data),
            "window_size": 8,
            "num_workers": 0,
        },
        "model": {"param_path": str(initial)},
        "launcher": {
            "backend": "nccl" if device_type == "cuda" else "gloo",
            "device_type": device_type,
        },
        "parallel": {
            "pp": {"size": 2},
            "dp": {
                "size": 2 if device_type == "cuda" else 1,
                "mode": "ddp" if device_type == "cuda" else "none",
            },
        },
        "activation_checkpointing": {"mode": "full", "per_stage_layers": [1, 0]},
        "training": {
            "grad_accum_steps": 2 if device_type == "cuda" else 4,
            "batch_per_device": 1,
            "n_epoch": 1,
            "epoch_tail_policy": "flush",
        },
        "precision": {
            "compute_dtype": "bfloat16" if device_type == "cuda" else "float32"
        },
        "ckpt": {"ckpt_interval": 1, "ckpt_dir": str(tmp_path / "first")},
    }

    def run(*args):
        config["launcher"]["master_port"] = find_free_port()
        path = tmp_path / "train.yaml"
        path.write_text(yaml.safe_dump(config))
        subprocess.run(
            [sys.executable, "-m", "scripts.tools.train", "--config", str(path), *args],
            check=True,
            timeout=120,
            capture_output=True,
            text=True,
        )

    run()
    config["model"]["param_path"] = str(tmp_path / "first" / "epoch_0_step_1")
    config["ckpt"]["ckpt_dir"] = str(tmp_path / "resume")
    run("--resume")
    paths = [tmp_path / p / "epoch_0_step_2" for p in ("first", "resume")]
    for path in paths:
        assert json.loads((path / "meta.json").read_text())["consumed_samples"] == 5
    a, b = [load_file(path / "model.safetensors") for path in paths]
    assert a.keys() == b.keys()
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)

    for filename in ("optimizer.pt", "scheduler.pt"):
        saved = [
            torch.load(path / filename, map_location="cpu", weights_only=True)
            for path in paths
        ]
        (left, left_spec), (right, right_spec) = [
            tree_flatten(state) for state in saved
        ]
        assert left_spec == right_spec
        for before, after in zip(left, right):
            if isinstance(before, torch.Tensor):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
            else:
                assert before == after


@pytest.mark.parametrize("num_stages", [2, 3, 4])
@pytest.mark.parametrize("num_microbatches", [1, 2, 3, 4, 6])
def test_1f1b_schedule_send_recv_pairing(num_stages, num_microbatches):
    """Every stage executes all microbatches and every P2P send matches a neighbor recv."""
    schedules = [
        build_1f1b_schedule(num_microbatches, s, num_stages) for s in range(num_stages)
    ]
    for ops in schedules:
        fwds = [op.mb for op in ops if op.kind is OpKind.FORWARD]
        bwds = [op.mb for op in ops if op.kind is OpKind.BACKWARD]
        assert fwds == list(range(num_microbatches))
        assert bwds == list(range(num_microbatches))

    for s in range(num_stages - 1):
        fwd_sent, bwd_recv = [], []
        for op in schedules[s]:
            if op.kind is OpKind.SEND_ACT:
                fwd_sent.append(op.mb)
            elif op.kind is OpKind.SEND_FWD_RECV_BWD:
                fwd_sent.append(op.mb)
                bwd_recv.append(op.recv_mb)
            elif op.kind is OpKind.RECV_GRAD:
                bwd_recv.append(op.mb)

        fwd_recv, bwd_sent = [], []
        for op in schedules[s + 1]:
            if op.kind is OpKind.RECV_ACT:
                fwd_recv.append(op.mb)
            elif op.kind is OpKind.SEND_BWD_RECV_FWD:
                bwd_sent.append(op.mb)
                fwd_recv.append(op.recv_mb)
            elif op.kind is OpKind.SEND_GRAD:
                bwd_sent.append(op.mb)

        assert fwd_sent == fwd_recv == list(range(num_microbatches))
        assert bwd_sent == bwd_recv == list(range(num_microbatches))


def _make_model_config(*, tie_word_embeddings=False, moe=False):
    extra = (
        dict(
            ffn_type="moe",
            n_routed_experts=4,
            n_shared_experts=1,
            n_activated_experts=2,
        )
        if moe
        else {}
    )
    return make_tiny_config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        max_position_embeddings=32,
        tie_word_embeddings=tie_word_embeddings,
        **extra,
    )


def _worker_dynamic_and_sft(rank):
    mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("dp", "pp"))
    torch.manual_seed(17)
    reference = AutoRegressiveLM(_make_model_config())
    stage = DecoderStage(deepcopy(reference), [0, 2, 3], rank)

    executor = NoneExecutor(grad_accum_steps=2)
    schedule = Pipeline1F1BSchedule(
        executor,
        SimpleNamespace(
            dp_rank=0,
            dp_size=1,
            dp_group=mesh["dp"].get_group(),
            pp_rank=rank,
            cp_rank=0,
            tp_rank=0,
            pp_group=mesh["pp"].get_group(),
            mesh=mesh,
        ),
        batch_per_device=1,
        grad_accum_steps=2,
    )
    # Attach MainGradientAccumulator via PipelineUpdate
    sft_strategy = SFTStrategy(stage, "cpu", loss_backend="torch")
    ref_strategy = SFTStrategy(reference, "cpu", loss_backend="torch")

    # Two microbatches with DIFFERENT native sequence lengths (5 and 11) — zero padding!
    mb0 = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
        "target_ids": torch.tensor([[2, 3, 4, 5, -100]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1]]),
        "loss_mask": torch.tensor([[False, True, True, False, False]]),
    }
    mb1 = {
        "input_ids": torch.tensor([[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]),
        "target_ids": torch.tensor([[7, 8, 9, 10, 11, 12, 13, 14, 15, 16, -100]]),
        "position_ids": torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5]]),
        "loss_mask": torch.tensor(
            [[False, False, True, True, True, False, True, True, True, False, False]]
        ),
    }

    # Reference un-pipelined SFT loss and gradients across both variable-length chunks
    total_tokens = 0.0
    ref_loss_sum = 0.0
    reference.zero_grad()
    for mb in (mb0, mb1):
        out = ref_strategy.compute_loss_output(mb)
        n = out["normalizer"]
        (out["loss"] * n).backward()
        total_tokens += n
        ref_loss_sum += float(out["loss"].item()) * n
    for p in reference.parameters():
        if p.grad is not None:
            p.grad.div_(total_tokens)
    ref_loss = ref_loss_sum / total_tokens

    # PipelineExecutor runs dynamic lengths without padding, delegating loss to SFTStrategy
    pp_loss, _ = schedule.step(stage, sft_strategy, [(mb0, 1), (mb1, 1)])
    assert pp_loss == pytest.approx(ref_loss, rel=1e-5, abs=1e-5)

    full = dict(reference.named_parameters())
    for name, param in stage.named_parameters():
        torch.testing.assert_close(param.grad, full[name].grad, atol=1e-5, rtol=1e-4)

    # Validation with SFTStrategy delegation also matches
    with torch.no_grad():
        val_pp = schedule.eval_step(stage, sft_strategy, mb1)
        val_ref = ref_strategy.compute_loss_output(mb1)["loss"]
    torch.testing.assert_close(val_pp, val_ref, atol=1e-5, rtol=1e-4)


def test_pipeline_dynamic_seq_len_and_sft_strategy(tmp_path):
    run_distributed(
        _worker_dynamic_and_sft, tmp_path, nprocs=2, name="rdzv_sft", single_thread=True
    )


def _worker_tied_and_moe(rank, tie_word_embeddings, moe):
    mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("dp", "pp"))
    torch.manual_seed(42)
    cfg = _make_model_config(tie_word_embeddings=tie_word_embeddings, moe=moe)
    reference = AutoRegressiveLM(cfg)
    stage = DecoderStage(deepcopy(reference), [0, 2, 3], rank)

    if tie_word_embeddings and rank == 1:
        assert "lm_head.weight" not in stage.state_dict()

    aux_coef = 0.05
    update = PipelineUpdate(
        stage, mesh, batch_size=1, seq_len=8, microbatches=2, moe_aux_loss_coef=aux_coef
    )

    tokens = torch.randint(64, (2, 9))
    inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

    reference.zero_grad()
    ref_total_val = torch.zeros(())
    for mb_in, mb_lbl in zip(inputs.chunk(2, dim=0), labels.chunk(2, dim=0)):
        ref_out = reference(mb_in)
        mb_task = (
            F.cross_entropy(
                ref_out["logits"].flatten(0, 1), mb_lbl.flatten(), reduction="sum"
            )
            / labels.numel()
        )
        mb_loss = (
            mb_task + 0.5 * aux_coef * ref_out["aux_loss"]
            if "aux_loss" in ref_out
            else mb_task
        )
        mb_loss.backward()
        ref_total_val = ref_total_val + mb_loss.detach()
    ref_total = ref_total_val

    measured = update.backward(
        inputs,
        labels,
        strategy=SEQStrategy(
            stage, "cpu", loss_backend="torch", moe_aux_loss_coef=aux_coef
        ),
    )
    torch.testing.assert_close(measured, ref_total, atol=1e-5, rtol=1e-4)

    full = dict(reference.named_parameters())
    for name, param in stage.named_parameters():
        ref_name = (
            "model.embed_tokens.weight"
            if tie_word_embeddings and name == "lm_head.weight"
            else name
        )
        torch.testing.assert_close(
            param.main_grad, full[ref_name].grad, atol=2e-5, rtol=1e-4
        )

    ref_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.25)
    pp_norm = update.clip_grad_norm(0.25)
    torch.testing.assert_close(pp_norm, ref_norm, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    ("tie_word_embeddings", "moe"),
    [(True, False), (False, True), (True, True)],
    ids=["tied", "moe", "tied-moe"],
)
def test_pipeline_tied_embeddings_and_moe(tmp_path, tie_word_embeddings, moe):
    run_distributed(
        _worker_tied_and_moe,
        tmp_path,
        nprocs=2,
        name=f"rdzv_{tie_word_embeddings}_{moe}",
        args=(tie_word_embeddings, moe),
        single_thread=True,
    )


def _worker_gather_pp_checkpoint(rank: int, backend: str) -> None:
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    device_type = "cuda" if backend == "nccl" else "cpu"
    topology = build_topology(pp_size=2, device_type=device_type)
    orig_new_group = dist.new_group

    def _forbid_new_group(*args, **kwargs):
        raise AssertionError("gather_pp_checkpoint must reuse topology.pp_group")

    dist.new_group = _forbid_new_group
    try:
        weights = {
            f"layer.{rank}.weight": torch.full(
                (2, 2), float(rank + 1), dtype=torch.bfloat16, device=device
            )
        }
        optimizer = SimpleNamespace(
            state_dict=lambda: {
                "state": {
                    0: {
                        "step": torch.tensor(3.0, dtype=torch.float32),
                        "exp_avg": torch.full(
                            (2, 2), float(rank + 10), dtype=torch.float32, device=device
                        ),
                    }
                }
            }
        )
        merged, payload = gather_pp_checkpoint(
            topology, weights, {}, optimizer=optimizer, pp_boundaries=[0, 1, 2]
        )
    finally:
        dist.new_group = orig_new_group

    if rank == 0:
        assert merged is not None
        assert set(merged.keys()) == {"layer.0.weight", "layer.1.weight"}
        for idx in (0, 1):
            t = merged[f"layer.{idx}.weight"]
            assert t.device.type == "cpu"
            assert torch.equal(
                t, torch.full((2, 2), float(idx + 1), dtype=torch.bfloat16)
            )
        stages = payload["optimizer"]["pipeline_stages"]
        assert len(stages) == 2
        assert payload["optimizer"]["boundaries"] == [0, 1, 2]
        for idx in (0, 1):
            assert stages[idx]["state"][0]["step"].device.type == "cpu"
            assert stages[idx]["state"][0]["step"].item() == 3.0
            avg = stages[idx]["state"][0]["exp_avg"]
            assert avg.device.type == "cpu"
            assert torch.equal(
                avg, torch.full((2, 2), float(idx + 10), dtype=torch.float32)
            )
    else:
        assert merged is None


@pytest.mark.parametrize(
    "backend",
    [
        "gloo",
        pytest.param(
            "nccl", marks=[pytest.mark.distributed, pytest.mark.cuda, requires_nccl(2)]
        ),
    ],
)
def test_gather_pp_checkpoint_reuses_pp_group(tmp_path, backend):
    run_distributed(
        _worker_gather_pp_checkpoint,
        tmp_path,
        nprocs=2,
        backend=backend,
        name=f"rdzv_ckpt_{backend}",
        args=(backend,),
    )
