import json
import os
import tempfile

import pytest
import torch

from astrai.config.train_config import ComponentSpec
from astrai.data import (
    DatasetFactory,
    dpo_collate_fn,
    grpo_collate_fn,
    prompt_collate_fn,
    seq_collate_fn,
    sft_collate_fn,
)
from astrai.data.dataset.dataset import PromptDataset
from astrai.trainer.components import build_dataset_component, resolve_collate
from tests.support.data import make_grpo_config


def test_grpo_end_to_end_jsonl(tmp_path, tokenizer_dir):

    records = [
        {
            "prompt": "What is 2+2?",
            "responses": ["4", "four", "The answer is 4"],
            "rewards": [0.9, 0.1, 0.5],
        },
        {
            "prompt": "Write a haiku",
            "responses": ["Leaves fall", "Cherry blossoms bloom in spring"],
            "rewards": [0.3, 0.8],
        },
    ]

    data_dir = tmp_path / "grpo"
    data_dir.mkdir()
    config = make_grpo_config(template=False).to_dict()
    config["tokenizer_path"] = tokenizer_dir
    (data_dir / "dataset_config.json").write_text(json.dumps(config))
    (data_dir / "data.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )

    dataset = DatasetFactory.load("grpo", str(data_dir), window_size=0)
    assert len(dataset) == 2

    # Item 0: 3 responses
    item0 = dataset[0]
    assert item0["prompts"].dtype == torch.long
    assert all(response.dtype == torch.long for response in item0["responses"])
    assert all(mask.dtype == torch.bool for mask in item0["masks"])
    assert item0["rewards"].dtype == torch.float32
    assert item0["prompts"].ndim == 1
    assert len(item0["responses"]) == 3
    assert len(item0["masks"]) == 3
    assert item0["rewards"].shape == (3,)
    for r, m in zip(item0["responses"], item0["masks"]):
        assert r.shape == m.shape

    # Item 1: 2 responses (different group size)
    item1 = dataset[1]
    assert len(item1["responses"]) == 2
    assert item1["rewards"].shape == (2,)

    # Collate: batch records with same G (item0 has G=3)
    batch = grpo_collate_fn([item0, item0])
    assert batch["prompts"].shape[0] == 2
    assert batch["responses"].ndim == 3
    assert batch["responses"].shape[0] == 2
    assert batch["responses"].shape[1] == 3  # G=3
    assert batch["masks"].shape == batch["responses"].shape
    assert batch["rewards"].shape == (2, 3)


def test_dpo_jsonl_lazy_load(tmp_path, chat_tokenizer_dir):
    tokenizer_path = chat_tokenizer_dir

    records = [
        {"input": "Hello", "chosen": "world", "rejected": "earth"},
        {"input": "Foo", "chosen": "bar", "rejected": "baz"},
    ]
    path = tmp_path / "dpo.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))

    ds = DatasetFactory.load(
        train_type="dpo",
        load_path=str(path),
        window_size=0,
        tokenizer_path=tokenizer_path,
    )

    assert len(ds) == 2
    assert ds.store.num_records == 2
    assert ds.store._processor is not None

    item = ds[0]
    assert set(item.keys()) == {"chosen", "rejected", "chosen_mask", "rejected_mask"}
    assert item["chosen"].dtype == torch.long
    assert item["chosen_mask"].dtype == torch.bool
    assert item["chosen"].shape == item["chosen_mask"].shape
    assert item["rejected"].shape == item["rejected_mask"].shape


def test_dpo_jsonl_lazy_no_tokenizer():
    """DPODataset on jsonl without tokenizer_path falls back to eager
    (which requires dataset_config.json, so it should raise)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "dpo.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"input": "a", "chosen": "b", "rejected": "c"}) + "\n")

        with pytest.raises(FileNotFoundError, match="dataset_config.json"):
            DatasetFactory.load(
                train_type="dpo",
                load_path=str(path),
                window_size=0,
            )


@pytest.mark.parametrize("configuration", ["default", "explicit", "colocated"])
def test_sft_jsonl_config_priority_and_tokenizer_fallback(
    tmp_path, chat_tokenizer, chat_tokenizer_dir, configuration
):
    record = {
        "messages": [
            {"role": "user", "content": "Hello world."},
            {"role": "assistant", "content": "Hi there!"},
        ]
    }
    source = tmp_path / "data.jsonl"
    source.write_text(json.dumps(record) + "\n")
    tokenizer_path = chat_tokenizer_dir
    if configuration != "default":
        config = {
            "input": {
                "sections": [{"field": "messages", "action": "$role", "template": True}]
            },
            "mask_default": "train",
            "preprocessing": {"max_seq_len": 128, "min_chars": 0},
        }
        if configuration == "colocated":
            chat_tokenizer.save_pretrained(str(tmp_path))
            tokenizer_path = None
        else:
            config["tokenizer_path"] = tokenizer_path
            # The explicit dataset config must win over this unused argument.
            tokenizer_path = str(tmp_path / "unused-tokenizer")
        (tmp_path / "dataset_config.json").write_text(json.dumps(config))
    dataset = DatasetFactory.load(
        "sft", str(tmp_path), window_size=8, tokenizer_path=tokenizer_path
    )
    item = dataset[0]
    assert item["input_ids"].dtype == torch.long
    assert item["loss_mask"].dtype == torch.bool
    mask = dataset.store.fetch(0, dataset.token_count, "loss_mask")
    assert mask.any()
    assert not mask[0]  # BOS is never a supervised token.
    assert mask[1:].bool().all().item() == (configuration != "default")


def test_jsonl_store_lazy_getitem_returns_record(tmp_path):
    from astrai.data.dataset.storage import JsonlStore

    path = tmp_path / "data.jsonl"
    path.write_text('{"x": [1, 2, 3]}\n{"x": [4, 5]}\n', encoding="utf-8")
    store = JsonlStore()
    store.load(str(path), processor=lambda rec: {"x": torch.tensor(rec["x"])})
    assert len(store) == 2
    torch.testing.assert_close(store[0]["x"], torch.tensor([1, 2, 3]))
    torch.testing.assert_close(store[-1]["x"], torch.tensor([4, 5]))


def test_lazy_dpo_dataset_invokes_processor_once_per_item(tmp_path):
    """Regression: DPODataset.__getitem__ must batch keys instead of 4x tokenizing."""
    from astrai.data import JsonlStore

    data_file = tmp_path / "dpo.jsonl"
    data_file.write_text('{"prompt": "hi", "chosen": "ok", "rejected": "no"}\n')

    calls = 0

    def counting_processor(_record):
        nonlocal calls
        calls += 1
        return {
            "chosen": torch.tensor([1, 2], dtype=torch.int32),
            "rejected": torch.tensor([1, 3], dtype=torch.int32),
            "chosen_mask": torch.tensor([False, True], dtype=torch.bool),
            "rejected_mask": torch.tensor([False, True], dtype=torch.bool),
        }

    store = JsonlStore()
    store.load(str(data_file), processor=counting_processor)
    ds = DatasetFactory.load("dpo", store=store)
    calls = 0  # exclude initial key discovery in validate_keys

    item = ds[0]
    assert calls == 1, f"expected 1 processor call per __getitem__, got {calls}"
    assert set(item.keys()) == {"chosen", "rejected", "chosen_mask", "rejected_mask"}


def test_validate_keys_reports_actual_store_load_path(tmp_path):
    """Regression: missing-key KeyError must show the loaded path instead of '?'."""
    from astrai.data import JsonlStore

    data_file = tmp_path / "empty_schema.jsonl"
    data_file.write_text('{"x": 1}\n')
    store = JsonlStore()
    store.load(str(data_file), processor=lambda _r: {"only_a": torch.tensor([1])})

    with pytest.raises(KeyError, match="empty_schema.jsonl"):
        DatasetFactory.load("dpo", store=store)


def test_resolve_collate_uses_dataset_class_metadata():
    assert (
        resolve_collate(ComponentSpec(type="packed", params={"train_type": "sft"}))
        is sft_collate_fn
    )
    assert (
        resolve_collate(ComponentSpec(type="packed", params={"train_type": "dpo"}))
        is dpo_collate_fn
    )
    assert (
        resolve_collate(ComponentSpec(type="packed", params={"train_type": "grpo"}))
        is grpo_collate_fn
    )
    assert (
        resolve_collate(
            ComponentSpec(type="packed", params={"train_type": "online_grpo"})
        )
        is prompt_collate_fn
    )
    assert (
        resolve_collate(ComponentSpec(type="packed", params={"train_type": "seq"}))
        is seq_collate_fn
    )


def test_prompt_dataset_loads_jsonl_with_tools_and_thinking(tmp_path):
    train_file = tmp_path / "train.jsonl"
    val_file = tmp_path / "val.jsonl"
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
    rows = [
        {
            "messages": [{"role": "user", "content": "What is 3+4?"}],
            "enable_thinking": True,
            "ground_truth": "7",
            "extra_info": {"domain": "math"},
        },
        {
            "messages": [{"role": "user", "content": "Check weather"}],
            "tools": [tool],
            "enable_thinking": False,
            "ground_truth": [],
            "extra_info": {"domain": "tool"},
        },
    ]
    train_file.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    val_file.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

    for strategy in ("online_grpo", "online_ppo", "online_dpo"):
        assert DatasetFactory.is_registered(strategy)

    spec = ComponentSpec(
        type="packed",
        params={
            "path": str(train_file),
            "val_path": str(val_file),
            "train_type": "online_grpo",
        },
    )
    train_ds, val_ds = build_dataset_component(spec, None, seed=42)
    assert isinstance(train_ds, PromptDataset)
    assert isinstance(val_ds, PromptDataset)
    assert len(train_ds) == 2 and len(val_ds) == 1

    batch = prompt_collate_fn([train_ds[0], train_ds[1]])
    assert len(batch["messages"]) == 2
    assert batch["tools"] == [None, [tool]]
    assert batch["enable_thinking"] == [True, False]
    assert batch["ground_truth"] == ["7", []]
    assert [info["domain"] for info in batch["extra_info"]] == ["math", "tool"]


def test_rdsampler_handles_zero_samples_per_replica():
    from torch.utils.data import TensorDataset

    from astrai.data import RDSampler

    ds = TensorDataset(torch.arange(2))
    sampler = RDSampler(ds, drop_last=True, shuffle=False)
    sampler.num_replicas = 4
    sampler.num_samples_per_replica = 0
    sampler.total_size = 0
    sampler.iter = 0
    sampler._indices = None
    assert list(sampler) == []
    assert len(sampler) == 0
