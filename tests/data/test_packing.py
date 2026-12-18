"""Tests for sequence and SFT packing, overflow handling, and attention isolation."""

import json
import logging
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader

from astrai.config import ModelConfig
from astrai.config.preprocess_config import PipelineConfig
from astrai.data import DatasetFactory, seq_collate_fn, sft_collate_fn
from astrai.data.preprocess.core import (
    accumulate_record,
    prepare_sequences,
    to_per_record_tensors,
)
from astrai.data.preprocess.packing import pack_sequences, plan_bfd
from astrai.data.preprocess.pipeline import Pipeline
from astrai.model import AutoRegressiveLM
from astrai.model.masking import make_cu_seqlens, make_doc_boundary_mask
from astrai.parallel import NoneExecutor
from astrai.parallel.runtime.engine import Pipeline1F1BSchedule
from astrai.parallel.runtime.pipe import DecoderStage, PipelineUpdate
from astrai.serialization import save_bin
from astrai.trainer.strategy import SEQStrategy, SFTStrategy
from tests.support.capabilities import run_distributed
from tests.support.data import make_text_packed_config
from tests.support.models import make_tiny_config


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("packing", ["bfd", "none"])
def test_pipeline_seq_records_without_loss_mask(
    tmp_path, tokenizer_dir, overflow, packing
):
    config = make_text_packed_config(
        max_seq_len=8,
        overflow=overflow,
        packing=packing,
        record_keys=("sequence", "seq_lengths"),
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


def _pipeline_packed_worker(rank):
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
    stage = DecoderStage(deepcopy(reference), [0, 2, 3], pp_rank, checkpoint_layers=1)
    schedule = Pipeline1F1BSchedule(
        NoneExecutor(grad_accum_steps=2),
        SimpleNamespace(
            dp_rank=dp_rank,
            pp_rank=pp_rank,
            cp_rank=0,
            tp_rank=0,
            dp_size=2,
            dp_group=mesh["dp"].get_group(),
            pp_group=mesh["pp"].get_group(),
            mesh=mesh,
        ),
        batch_per_device=1,
        grad_accum_steps=2,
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
        stage_strategy = SEQStrategy(stage, "cpu", loss_backend="torch")
        pipe_val = schedule.eval_step(stage, stage_strategy, full_batch)
        torch.testing.assert_close(pipe_val, ref_val, rtol=1e-5, atol=1e-5)

    ref_loss = ref_strategy(full_batch)["loss"]
    ref_loss.backward()

    # Feed per-DP-rank chunks (microbatch_size=1, grad_accum_steps=2) to PipelineExecutor.
    local_samples = samples[dp_rank * 2 : dp_rank * 2 + 2]
    chunks = [(seq_collate_fn([s]), 1) for s in local_samples]
    pipe_loss, _ = schedule.step(stage, stage_strategy, chunks)
    torch.testing.assert_close(
        torch.tensor(pipe_loss), ref_loss.detach(), rtol=1e-5, atol=1e-5
    )

    ref_grads = dict(reference.named_parameters())
    for name, param in stage.named_parameters():
        clean_name = name.replace("._checkpoint_wrapped_module", "")
        assert param.grad is not None, name
        torch.testing.assert_close(
            param.grad, ref_grads[clean_name].grad, rtol=1e-4, atol=1e-4
        )


def test_pipeline_packed_seq_matches_reference(tmp_path):
    run_distributed(
        _pipeline_packed_worker,
        tmp_path,
        nprocs=4,
        name="rdzv_packed",
        single_thread=True,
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


def test_pipeline_prepare_chunks_preserves_native_lengths():
    """PipelineUpdate preserves native pack lengths without padding short packs."""
    updater = object.__new__(PipelineUpdate)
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
    mbs = updater._prepare_chunks([(short_chunk, 1), (full_chunk, 1), (full_chunk, 0)])
    assert len(mbs) == 2
    assert mbs[0][0]["input_ids"].shape == (1, 7) and mbs[0][1] == 1
    assert mbs[1][0]["input_ids"].shape == (1, 64) and mbs[1][1] == 1
    assert make_cu_seqlens(mbs[0][0]["position_ids"]).tolist() == [0, 3, 7]
    assert make_cu_seqlens(mbs[1][0]["position_ids"]).tolist() == [0, 64]

    # Zero-sample flush tail reuses chunk schema with count=0 (zero dummy hardcoding)
    empty_mbs = updater._prepare_chunks([(short_chunk, 0)])
    assert len(empty_mbs) == 1
    assert empty_mbs[0][1] == 0
    assert empty_mbs[0][0]["input_ids"].shape == (1, 7)


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("packing", ["bfd", "none"])
def test_overflow_and_packing_are_independent(overflow, packing):
    keys = {
        "sequence": [list(range(13)), [20, 21]],
        "loss_mask": [[0] * 3 + [1] * 10, [0, 1]],
    }
    out = pack_sequences(keys, 8, 8, overflow=overflow, packing=packing)
    assert sum(map(len, out["sequence"])) == (15 if overflow == "split" else 10)
    assert len(out["sequence"]) == (
        3 if overflow == "split" and packing == "none" else 2
    )
    for tokens, mask, lengths in zip(
        out["sequence"], out["loss_mask"], out["seq_lengths"]
    ):
        assert len(tokens) == len(mask) == sum(lengths) <= 8
        assert mask == [int(t >= 3 and t != 20) for t in tokens]
        if packing == "none":
            assert len(lengths) == 1


def test_keep_end_and_bfd_planner_contract():
    result = pack_sequences(
        {"sequence": [list(range(11))]}, 4, 8, truncation_mode="keep_end"
    )
    assert result["sequence"] == [[7, 8, 9, 10]]
    assert plan_bfd([6, 4, 3, 2, 1], 8) == [[0, 3], [1, 2, 4]]
    with pytest.raises(ValueError):
        plan_bfd([9], 8)
    with pytest.raises(ValueError, match="aligned"):
        pack_sequences({"sequence": [[1, 2]], "loss_mask": [[1]]}, 4, 4)


def test_missing_masks_backfill_both_directions():
    bucket = {}
    for result in [
        {"sequence": [1, 2]},
        {"sequence": [3, 4, 5], "loss_mask": [0, 1, 1]},
        {"sequence": [6, 7]},
    ]:
        accumulate_record(bucket, result, result["sequence"])
    assert bucket["loss_mask"] == [[1, 1], [0, 1, 1], [1, 1]]


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("packing", ["bfd", "none"])
def test_pipeline_keeps_full_render_until_overflow(
    tmp_path, tokenizer_dir, overflow, packing
):
    config = make_text_packed_config(max_seq_len=8, overflow=overflow, packing=packing)
    source = tmp_path / "input.jsonl"
    record = {"text": "hello world " * 20}
    source.write_text(json.dumps(record) + chr(10))
    pipeline = Pipeline(config, [str(source)], str(tmp_path / "out"), tokenizer_dir)
    full = pipeline.transform(record)["sequence"]
    assert len(full) > 8
    pipeline.run()
    dataset = DatasetFactory.load("sft", str(tmp_path / "out"), window_size=8)
    expected = len(full) if overflow == "split" else 8
    assert dataset.token_count == expected
    assert sum(dataset[i]["input_ids"].numel() for i in range(len(dataset))) == expected
    assert len(dataset) == ((len(full) + 7) // 8 if overflow == "split" else 1)
    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=sft_collate_fn)))
    assert batch["input_ids"].size(1) <= 8


def write_packs(path):
    # Second pack is short; the last full or partial record must never disappear.
    group = {
        "sequence": [torch.tensor([1, 2, 3, 11, 12]), torch.tensor([21, 22])],
        "loss_mask": [torch.ones(5, dtype=torch.bool), torch.ones(2, dtype=torch.bool)],
        "seq_lengths": [torch.tensor([3, 2]), torch.tensor([2])],
    }
    save_bin(str(path), group, record_keys=list(group))
    return DatasetFactory.load("sft", str(path), window_size=5)


def test_record_padding_labels_and_boundary_mask(tmp_path):
    dataset = write_packs(tmp_path)
    assert len(dataset) == 2
    assert dataset.token_count == 7
    batch = sft_collate_fn([dataset[0], dataset[1]])
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1], [0, 1, 0, 1, 2]]
    assert batch["target_ids"].tolist() == [
        [2, 3, -100, 12, -100],
        [22, -100, -100, -100, -100],
    ]
    assert make_cu_seqlens(batch["position_ids"]).tolist() == [0, 3, 5, 7, 10]
    assert batch["loss_mask"].sum().item() == 4
    attention = make_doc_boundary_mask(batch["position_ids"])
    assert not attention[1, 0, 2:, :2].any()
    assert not attention[0, 0, 3:, :3].any()
    assert not attention[0, 0].triu(1).any()
    assert attention[0, 0, 4, 3]
    # Padding queries retain a self edge, avoiding fully masked softmax rows.
    assert attention.diagonal(dim1=-2, dim2=-1).all()


@torch.no_grad()
def test_packed_loss_matches_independent_segments(tmp_path):
    dataset = write_packs(tmp_path)
    torch.manual_seed(1)
    model = AutoRegressiveLM(make_tiny_config(vocab_size=64)).eval()
    strategy = SFTStrategy(model, "cpu")
    packed = sft_collate_fn([dataset[0], dataset[1]])
    independent = [
        {
            "input_ids": torch.tensor(ids),
            "loss_mask": torch.ones(len(ids), dtype=torch.bool),
            "seq_lengths": torch.tensor([len(ids)]),
        }
        for ids in ([1, 2, 3], [11, 12], [21, 22])
    ]
    separate = sft_collate_fn(independent)
    torch.testing.assert_close(
        strategy(packed)["loss"], strategy(separate)["loss"], rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("lengths", [[0, 5], [3, 3], []])
def test_reject_invalid_segment_metadata(tmp_path, lengths):
    group = {
        "sequence": [torch.arange(5)],
        "loss_mask": [torch.ones(5)],
        "seq_lengths": [torch.tensor(lengths, dtype=torch.int32)],
    }
    # Empty mmap files cannot be loaded, so a zero-length segment tests the
    # empty/invalid metadata case without relying on storage IO errors.
    if not lengths:
        group["seq_lengths"] = [torch.tensor([0])]
    save_bin(str(tmp_path), group, record_keys=list(group))
    dataset = DatasetFactory.load("sft", str(tmp_path), window_size=5)
    with pytest.raises(ValueError, match="segment lengths"):
        dataset[0]


def test_reject_pack_larger_than_training_context(tmp_path):
    write_packs(tmp_path)
    dataset = DatasetFactory.load("sft", str(tmp_path), window_size=4)
    with pytest.raises(ValueError, match="exceeds training window"):
        dataset[0]


@pytest.mark.parametrize("packing", ["bfd", "none"])
def test_overflow_drop_skips_over_length_samples(packing, caplog):
    keys = {
        "sequence": [list(range(13)), [20, 21, 22], [30, 31]],
        "loss_mask": [[0] * 3 + [1] * 10, [0, 1, 1], [0, 1]],
    }
    with caplog.at_level(logging.INFO, logger="astrai.data.preprocess.packing"):
        out = pack_sequences(keys, 8, 8, overflow="drop", packing=packing)
    assert sum(map(len, out["sequence"])) == 5
    assert len(out["sequence"]) == (1 if packing == "bfd" else 2)
    assert any("skipped 1 over-length" in rec.message for rec in caplog.records)

    all_dropped = pack_sequences(
        {"sequence": [list(range(13))], "loss_mask": [[1] * 13]},
        8,
        8,
        overflow="drop",
        packing=packing,
    )
    assert all_dropped == {"sequence": [], "loss_mask": [], "seq_lengths": []}
    assert to_per_record_tensors(all_dropped) == {
        "sequence": [],
        "loss_mask": [],
        "seq_lengths": [],
    }


def test_overflow_drop_pipeline_skips_empty_shard_and_keeps_valid(
    tmp_path, tokenizer_dir, caplog
):
    config = make_text_packed_config(max_seq_len=8, overflow="drop", packing="bfd")

    empty_src = tmp_path / "all_long.jsonl"
    empty_src.write_text(json.dumps({"text": "hello world " * 20}) + "\n")
    empty_out = tmp_path / "out_empty"
    with caplog.at_level(logging.WARNING, logger="astrai.data.preprocess.pipeline"):
        Pipeline(config, [str(empty_src)], str(empty_out), tokenizer_dir).run()
    assert any("Skipping empty shard" in rec.message for rec in caplog.records)
    assert not list(empty_out.rglob("*.bin"))

    mixed_src = tmp_path / "mixed.jsonl"
    mixed_src.write_text(
        json.dumps({"text": "hello world " * 20})
        + "\n"
        + json.dumps({"text": "hi"})
        + "\n"
    )
    mixed_out = tmp_path / "out_mixed"
    pipe = Pipeline(config, [str(mixed_src)], str(mixed_out), tokenizer_dir)
    short_len = len(pipe.transform({"text": "hi"})["sequence"])
    assert 0 < short_len <= 8
    pipe.run()
    dataset = DatasetFactory.load("sft", str(mixed_out), window_size=8)
    assert len(dataset) == 1
    assert dataset.token_count == short_len


def test_overflow_truncate_warns_when_clipping_supervised_tokens(caplog):
    keys = {
        "sequence": [list(range(10))],
        "loss_mask": [[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]],
    }
    with caplog.at_level(logging.WARNING, logger="astrai.data.preprocess.packing"):
        pack_sequences(keys, 6, 6, overflow="truncate", truncation_mode="keep_start")
    assert any("clipped supervised tokens" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="astrai.data.preprocess.packing"):
        pack_sequences(keys, 4, 4, overflow="truncate", truncation_mode="keep_end")
    assert any("clipped supervised tokens" in rec.message for rec in caplog.records)

    caplog.clear()
    # keep_end keeps the last 6 tokens (all supervised), only clipping masked prompt tokens.
    with caplog.at_level(logging.WARNING, logger="astrai.data.preprocess.packing"):
        pack_sequences(keys, 6, 6, overflow="truncate", truncation_mode="keep_end")
    assert not caplog.records

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="astrai.data.preprocess.packing"):
        pack_sequences(keys, 10, 10, overflow="truncate", truncation_mode="keep_start")
    assert not caplog.records
