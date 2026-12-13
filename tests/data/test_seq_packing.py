"""CPU regressions for pretraining SEQ doc_reset, BFD packing, and PP isolation."""

import json
import logging
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader

from astrai.config import ModelConfig
from astrai.config.preprocess_config import PipelineConfig
from astrai.data import DatasetFactory, seq_collate_fn
from astrai.data.preprocess.core import prepare_sequences
from astrai.data.preprocess.pipeline import Pipeline
from astrai.model import AutoRegressiveLM
from astrai.parallel.pipeline import DecoderStage, PipelineExecutor
from astrai.parallel.setup import find_free_port
from astrai.serialization import save_bin
from astrai.trainer.strategy import SEQStrategy, make_cu_seqlens, make_doc_boundary_mask
from tests.support.models import make_tiny_config


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("packing", ["bfd", "none"])
def test_pipeline_seq_records_without_loss_mask(
    tmp_path, tokenizer_dir, overflow, packing
):
    config = PipelineConfig.from_dict(
        {
            "input": {
                "sections": [
                    {"field": "text", "action": "train", "add_special_tokens": False}
                ]
            },
            "preprocessing": {
                "max_seq_len": 8,
                "max_packed_len": 8,
                "min_chars": 0,
                "overflow": overflow,
                "packing": packing,
            },
            "output": {"record_keys": ["sequence", "seq_lengths"]},
        }
    )
    source = tmp_path / "input.jsonl"
    record = {"text": "hello world " * 20}
    source.write_text(json.dumps(record) + "\n")
    pipeline = Pipeline(config, [str(source)], str(tmp_path / "out"), tokenizer_dir)
    full = pipeline.transform(record)["sequence"]
    assert len(full) > 8
    pipeline.run()
    dataset = DatasetFactory.load("seq", str(tmp_path / "out"), window_size=8)
    expected = len(full) if overflow == "split" else 8
    assert dataset.token_count == expected
    assert sum(dataset[i]["input_ids"].numel() for i in range(len(dataset))) == expected
    assert len(dataset) == ((len(full) + 7) // 8 if overflow == "split" else 1)
    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=seq_collate_fn)))
    assert set(batch) == {"input_ids", "target_ids", "position_ids"}
    assert batch["input_ids"].size(1) <= 8


def write_seq_packs(path):
    group = {
        "sequence": [torch.tensor([1, 2, 3, 11, 12]), torch.tensor([21, 22])],
        "seq_lengths": [torch.tensor([3, 2]), torch.tensor([2])],
    }
    save_bin(str(path), group, record_keys=list(group))
    return DatasetFactory.load("seq", str(path), window_size=5)


def test_seq_record_padding_labels_and_boundary_mask(tmp_path):
    dataset = write_seq_packs(tmp_path)
    assert len(dataset) == 2
    assert dataset.token_count == 7
    batch = seq_collate_fn([dataset[0], dataset[1]])
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1], [0, 1, 0, 1, 2]]
    assert batch["target_ids"].tolist() == [
        [2, 3, -100, 12, -100],
        [22, -100, -100, -100, -100],
    ]
    assert make_cu_seqlens(batch["position_ids"]).tolist() == [0, 3, 5, 7, 10]
    attention = make_doc_boundary_mask(batch["position_ids"])
    assert not attention[0, 0, 3:, :3].any()
    assert not attention[1, 0, 2:, :2].any()
    assert not attention[0, 0].triu(1).any()
    assert attention[0, 0, 4, 3]
    assert attention.diagonal(dim1=-2, dim2=-1).all()


def test_seq_legacy_flat_window_backward_compat(tmp_path):
    legacy_dir = tmp_path / "legacy"
    save_bin(
        str(legacy_dir),
        {"sequence": [torch.tensor([10, 11, 12, 20, 30, 31, 32], dtype=torch.int32)]},
    )
    legacy_ds = DatasetFactory.load("seq", str(legacy_dir), window_size=6, stride=6)
    assert not legacy_ds.record_mode
    legacy_sample = legacy_ds[0]
    assert set(legacy_sample) == {"input_ids", "target_ids"}
    assert legacy_sample["target_ids"].tolist() == [11, 12, 20, 30, 31, 32]
    legacy_batch = seq_collate_fn([legacy_sample])
    assert set(legacy_batch) == {"input_ids", "target_ids"}


def test_seq_packed_loss_and_grads_match_independent_segments(tmp_path):
    dataset = write_seq_packs(tmp_path)
    torch.manual_seed(7)
    packed_model = AutoRegressiveLM(make_tiny_config(vocab_size=64))
    separate_model = deepcopy(packed_model)

    packed_batch = seq_collate_fn([dataset[0], dataset[1]])
    independent = [
        {"input_ids": torch.tensor(ids), "seq_lengths": torch.tensor([len(ids)])}
        for ids in ([1, 2, 3], [11, 12], [21, 22])
    ]
    separate_batch = seq_collate_fn(independent)

    packed_loss = SEQStrategy(packed_model, "cpu")(packed_batch)["loss"]
    separate_loss = SEQStrategy(separate_model, "cpu")(separate_batch)["loss"]
    torch.testing.assert_close(packed_loss, separate_loss, rtol=1e-5, atol=1e-6)

    packed_loss.backward()
    separate_loss.backward()
    for (name, p_packed), (_, p_sep) in zip(
        packed_model.named_parameters(), separate_model.named_parameters()
    ):
        assert p_packed.grad is not None and p_sep.grad is not None, name
        torch.testing.assert_close(p_packed.grad, p_sep.grad, rtol=1e-5, atol=1e-5)


def test_seq_strategy_rejects_packed_cp_sharding():
    model = AutoRegressiveLM(make_tiny_config(vocab_size=64))
    strategy = SEQStrategy(model, "cpu")
    packed = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "target_ids": torch.tensor([[2, -100, 4, -100]]),
        "position_ids": torch.tensor([[0, 1, 0, 1]]),
    }
    with pytest.raises(NotImplementedError, match="packed multi-document SEQ"):
        strategy.shard_spec(packed)

    unpacked = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "target_ids": torch.tensor([[2, 3, 4, 5]]),
        "position_ids": torch.tensor([[0, 1, 2, 3]]),
    }
    buffers, dims = strategy.shard_spec(unpacked)
    assert len(buffers) == 3 and dims == [1, 1, 1]


@pytest.mark.parametrize("lengths", [[0, 5], [3, 3], []])
def test_seq_reject_invalid_segment_metadata(tmp_path, lengths):
    group = {
        "sequence": [torch.arange(5)],
        "seq_lengths": [torch.tensor(lengths if lengths else [0], dtype=torch.int32)],
    }
    save_bin(str(tmp_path), group, record_keys=list(group))
    dataset = DatasetFactory.load("seq", str(tmp_path), window_size=5)
    with pytest.raises(ValueError, match="segment lengths"):
        dataset[0]


def test_seq_reject_pack_larger_than_training_context(tmp_path):
    write_seq_packs(tmp_path)
    dataset = DatasetFactory.load("seq", str(tmp_path), window_size=4)
    with pytest.raises(ValueError, match="exceeds training window"):
        dataset[0]


def _pipeline_packed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "pp"))
        torch.manual_seed(42)
        cfg = ModelConfig.from_dict(
            {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "max_position_embeddings": 32,
                "rms_norm_eps": 1e-5,
                "tie_word_embeddings": False,
                "attention": {"default_type": "gqa", "num_heads": 2, "num_kv_heads": 1},
            }
        )
        reference = AutoRegressiveLM(cfg)
        dp_rank, pp_rank = rank // 2, rank % 2
        stage = DecoderStage(
            deepcopy(reference), [0, 2, 3], pp_rank, checkpoint_layers=1
        )
        executor = PipelineExecutor(
            SimpleNamespace(
                batch_per_device=1,
                grad_accum_steps=2,
                data=SimpleNamespace(window_size=8),
                precision=SimpleNamespace(gradient_dtype="float32"),
                parallel=SimpleNamespace(pp_size=2),
                strategy_kwargs={"loss_backend": "torch"},
            ),
            SimpleNamespace(
                dp_rank=dp_rank,
                pp_rank=pp_rank,
                dp_size=2,
                dp_group=mesh["dp"].get_group(),
                mesh=mesh,
            ),
        )
        # Prepare 4 packed samples (2 per DP rank), with varying packed lengths.
        samples = [
            {
                "input_ids": torch.tensor([1, 2, 3, 4, 11, 12, 13, 14]),
                "seq_lengths": torch.tensor([4, 4]),
            },
            {
                "input_ids": torch.tensor([5, 6, 7, 21, 22]),
                "seq_lengths": torch.tensor([3, 2]),
            },
            {
                "input_ids": torch.tensor([8, 9, 10, 15, 16, 17]),
                "seq_lengths": torch.tensor([3, 3]),
            },
            {
                "input_ids": torch.tensor([23, 24, 25, 26, 27, 28, 29]),
                "seq_lengths": torch.tensor([2, 2, 3]),
            },
        ]
        full_batch = seq_collate_fn(samples)
        ref_strategy = SEQStrategy(reference, "cpu")
        with torch.no_grad():
            ref_val = ref_strategy(full_batch)["loss"]
            pipe_val = executor.validation_loss(stage, full_batch)
            torch.testing.assert_close(pipe_val, ref_val, rtol=1e-5, atol=1e-5)

        ref_loss = ref_strategy(full_batch)["loss"]
        ref_loss.backward()

        # Feed per-DP-rank chunks (microbatch_size=1, grad_accum_steps=2) to PipelineExecutor.
        local_samples = samples[dp_rank * 2 : dp_rank * 2 + 2]
        chunks = [(seq_collate_fn([s]), 1) for s in local_samples]
        pipe_loss = executor.backward_window(stage, chunks, window_samples=4)
        torch.testing.assert_close(
            torch.tensor(pipe_loss), ref_loss.detach(), rtol=1e-5, atol=1e-5
        )

        ref_grads = dict(reference.named_parameters())
        for name, param in stage.named_parameters():
            clean_name = name.replace("._checkpoint_wrapped_module", "")
            assert param.main_grad is not None, name
            torch.testing.assert_close(
                param.main_grad, ref_grads[clean_name].grad, rtol=1e-4, atol=1e-4
            )
    finally:
        dist.destroy_process_group()


def test_pipeline_packed_seq_matches_reference():
    port = find_free_port()
    mp.spawn(
        _pipeline_packed_worker,
        args=(f"tcp://127.0.0.1:{port}",),
        nprocs=4,
        join=True,
    )


def test_seq_rejects_stream_position_ids_without_seq_lengths(tmp_path):
    stream_dir = tmp_path / "stream_pos"
    save_bin(
        str(stream_dir),
        {
            "sequence": [torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)],
            "position_ids": [torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)],
        },
    )
    with pytest.raises(ValueError, match="stream position_ids"):
        DatasetFactory.load("seq", str(stream_dir), window_size=4, stride=4)


def test_prepare_sequences_warns_on_stream_doc_reset_pretrain(caplog):
    stream_cfg = PipelineConfig.from_dict(
        {
            "input": {"sections": [{"field": "text", "action": "train"}]},
            "preprocessing": {"max_seq_len": 8, "max_packed_len": 8},
            "output": {"position_ids_mode": "doc_reset", "record_keys": []},
        }
    )
    with caplog.at_level(logging.WARNING, logger="astrai.data.preprocess.core"):
        out = prepare_sequences({"sequence": [[1, 2, 3], [4, 5]]}, stream_cfg)
    assert "position_ids" in out
    assert any("stream position_ids" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="astrai.data.preprocess.core"):
        prepare_sequences(
            {"sequence": [[1, 2, 3]], "loss_mask": [[0, 1, 1]]}, stream_cfg
        )
    assert not caplog.records

    record_cfg = PipelineConfig.from_dict(
        {
            "input": {"sections": [{"field": "text", "action": "train"}]},
            "preprocessing": {"max_seq_len": 8, "max_packed_len": 8},
            "output": {
                "position_ids_mode": "doc_reset",
                "record_keys": ["sequence", "seq_lengths"],
            },
        }
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="astrai.data.preprocess.core"):
        prepare_sequences({"sequence": [[1, 2, 3], [4, 5]]}, record_cfg)
    assert not caplog.records


def test_pipeline_prepare_window_pads_position_ids_as_single_segment():
    """Padding short packs or dummy PP rows must not shatter into length-1 segments."""
    cfg = SimpleNamespace(
        batch_per_device=1,
        grad_accum_steps=3,
        data=SimpleNamespace(window_size=64),
    )
    executor = object.__new__(PipelineExecutor)
    executor.cfg = cfg
    executor.pipeline = None

    short_chunk = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7]]),
        "target_ids": torch.tensor([[2, 3, -100, 5, 6, 7, -100]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1, 2, 3]]),
    }
    full_chunk = {
        "input_ids": torch.arange(1, 65).unsqueeze(0),
        "target_ids": torch.arange(2, 66).unsqueeze(0),
        "position_ids": torch.arange(64).unsqueeze(0),
    }
    model = torch.nn.Linear(2, 2)
    inputs, targets, position_ids = executor._prepare_window(
        model, [(short_chunk, 1), (full_chunk, 1)]
    )
    assert inputs.shape == (3, 64)
    assert targets.shape == (3, 64)
    assert position_ids.shape == (3, 64)

    # Row 0: 2 real docs (3 + 4) + 1 padding tail segment (57) -> 3 segments total
    assert make_cu_seqlens(position_ids[0:1]).tolist() == [0, 3, 7, 64]
    # Row 1: 1 full doc -> 1 segment
    assert make_cu_seqlens(position_ids[1:2]).tolist() == [0, 64]
    # Row 2: 1 dummy row for missing microbatch -> 1 segment (not 64)
    assert make_cu_seqlens(position_ids[2:3]).tolist() == [0, 64]
    assert (targets[2] == -100).all()
