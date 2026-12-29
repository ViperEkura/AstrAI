"""Dataset implementations binding a Store to each training objective's schema."""

from abc import ABC, abstractmethod
from functools import partial
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset

from astrai.data.dataset.collate import (
    dpo_collate_fn,
    grpo_collate_fn,
    prompt_collate_fn,
    seq_collate_fn,
    sft_collate_fn,
)
from astrai.data.dataset.storage import Store, StoreFactory
from astrai.data.io import detect_format
from astrai.data.transform import build_jsonl_transform, dpo_processor
from astrai.factory import BaseFactory
from astrai.tokenize import AutoTokenizer


def validate_keys(store: Store, required: Sequence[str]) -> None:
    """Raise ``KeyError`` if *store* is missing any *required* key."""
    if not required:
        return
    actual = set(store.keys)
    missing = [k for k in required if k not in actual]
    if missing:
        raise KeyError(
            f"Store at {getattr(store, '_load_path', None) or '?'} is missing required "
            f"keys {missing}; available keys are {sorted(actual)}."
        )


class BaseDataset(Dataset, ABC):
    """Thin wrapper binding a :class:`Store` to one training objective's key schema."""

    required_keys: Tuple[str, ...] = ()
    uses_window: ClassVar[bool] = False
    collate_fn: ClassVar[Optional[Callable]] = None

    def __init__(self, store: Store, *, required_keys: Optional[Sequence[str]] = None):
        super().__init__()
        self.store: Store = store
        validate_keys(
            store, self.required_keys if required_keys is None else required_keys
        )

    @classmethod
    def build_processor(
        cls, tokenizer_path: Optional[str], max_len: int
    ) -> Optional[Callable[[Dict], Dict[str, Tensor]]]:
        """Optional lazy JSONL processor factory overridden by record datasets."""
        return None

    def __len__(self) -> int:
        return len(self.store)

    @property
    def keys(self) -> List[str]:
        return self.store.keys

    @property
    def token_count(self) -> int:
        return self.store.token_count

    @abstractmethod
    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        raise NotImplementedError


class DatasetFactory(BaseFactory["BaseDataset"]):
    """Factory for creating dataset instances by train-type."""

    @classmethod
    def load(
        cls,
        train_type: str,
        load_path: Optional[str] = None,
        window_size: int = 0,
        stride: Optional[int] = None,
        storage_type: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        max_len: int = 2048,
        store: Optional[Store] = None,
        **kwargs,
    ) -> "BaseDataset":
        """Create and load a dataset in one step."""
        if store is not None:
            return cls.create(train_type, store=store)

        if load_path is None:
            raise ValueError("Either load_path or store must be provided")

        dataset_cls = cls.get_component_class(train_type)
        if storage_type is None:
            storage_type = detect_format(load_path)
        if stride is None:
            stride = window_size

        processor = (
            dataset_cls.build_processor(tokenizer_path, max_len)
            if storage_type == "jsonl"
            else None
        )
        store_window = window_size if dataset_cls.uses_window else 0
        store = StoreFactory.create(
            storage_type,
            window_size=store_window,
            stride=stride if stride else store_window,
        )
        if processor is not None:
            store.load(load_path, processor=processor, **kwargs)
        elif storage_type == "jsonl":
            transform = build_jsonl_transform(load_path, tokenizer_path)
            if transform is None:
                raise FileNotFoundError(
                    "JSONL dataset config not found. Expected "
                    "dataset_config.json alongside *.jsonl files, pass "
                    "tokenizer_path= for the built-in messages config, or "
                    "use processor= for lazy on-the-fly tokenisation."
                )
            store.load(load_path, transform=transform, **kwargs)
        else:
            store.load(load_path, **kwargs)

        return cls.create(train_type, store=store)


@DatasetFactory.register("seq")
class SEQDataset(BaseDataset):
    """Dataset for sequential next-token prediction training."""

    required_keys = ("sequence",)
    _RECORD_KEYS = ("sequence", "seq_lengths")
    uses_window = True
    collate_fn = staticmethod(seq_collate_fn)

    def __init__(self, store: Store):
        self.record_mode = "seq_lengths" in store.keys
        if not self.record_mode and "position_ids" in store.keys:
            raise ValueError(
                "SEQDataset does not support stream position_ids; "
                "pack with output.record_keys=['sequence', 'seq_lengths'] "
                "or set position_ids_mode='none' for flat streams"
            )
        super().__init__(
            store,
            required_keys=self._RECORD_KEYS if self.record_mode else self.required_keys,
        )
        if self.record_mode:
            store.validate_record_alignment(["sequence"])
            store.validate_record_alignment(["seq_lengths"])

    def __len__(self) -> int:
        return self.store.num_records if self.record_mode else super().__len__()

    def __getitem__(self, index: int):
        if self.record_mode:
            record = self.store.fetch_record(index, list(self._RECORD_KEYS))
            sequence = record["sequence"].long()
            lengths = record["seq_lengths"].long()
            if (
                lengths.numel() == 0
                or (lengths <= 0).any()
                or lengths.sum().item() != sequence.numel()
            ):
                raise ValueError("Invalid SEQ record segment lengths")
            if self.store.window_size and sequence.numel() > self.store.window_size:
                raise ValueError("SEQ pack exceeds training window; preprocess again")
            return {"input_ids": sequence, "seq_lengths": lengths}
        begin, end = self.store.sample_window(index)
        x = self.store.fetch(begin, end, "sequence")
        y = self.store.fetch(begin + 1, end + 1, "sequence")
        return {
            "input_ids": x.to(dtype=torch.long),
            "target_ids": y.to(dtype=torch.long),
        }


@DatasetFactory.register("sft")
@DatasetFactory.register("dft")
@DatasetFactory.register("asft")
class SFTDataset(BaseDataset):
    """Dataset for supervised fine-tuning with loss masking."""

    required_keys = ("sequence", "loss_mask", "position_ids")
    _RECORD_KEYS = ("sequence", "loss_mask", "seq_lengths")
    uses_window = True
    collate_fn = staticmethod(sft_collate_fn)

    def __init__(self, store: Store):
        self.record_mode = "seq_lengths" in store.keys
        super().__init__(
            store,
            required_keys=self._RECORD_KEYS if self.record_mode else self.required_keys,
        )
        if self.record_mode:
            store.validate_record_alignment(["sequence", "loss_mask"])
            store.validate_record_alignment(["seq_lengths"])

    def __len__(self) -> int:
        return self.store.num_records if self.record_mode else super().__len__()

    def __getitem__(self, index: int):
        if self.record_mode:
            record = self.store.fetch_record(index, list(self._RECORD_KEYS))
            sequence = record["sequence"].long()
            mask = record["loss_mask"].bool()
            lengths = record["seq_lengths"].long()
            if (
                lengths.numel() == 0
                or (lengths <= 0).any()
                or lengths.sum().item() != sequence.numel()
                or mask.numel() != sequence.numel()
            ):
                raise ValueError("Invalid SFT record segment lengths or loss mask")
            if self.store.window_size and sequence.numel() > self.store.window_size:
                raise ValueError("SFT pack exceeds training window; preprocess again")
            return {"input_ids": sequence, "loss_mask": mask, "seq_lengths": lengths}
        begin, end = self.store.sample_window(index)
        x = self.store.fetch(begin, end, "sequence")
        y = self.store.fetch(begin + 1, end + 1, "sequence")
        position_ids = self.store.fetch(begin, end, "position_ids")
        loss_mask = self.store.fetch(begin + 1, end + 1, "loss_mask")
        return {
            "input_ids": x.to(dtype=torch.long),
            "target_ids": y.to(dtype=torch.long),
            "position_ids": position_ids.to(dtype=torch.long),
            "loss_mask": loss_mask.to(dtype=torch.bool),
        }


@DatasetFactory.register("dpo")
class DPODataset(BaseDataset):
    """Record-structured dataset for Direct Preference Optimization."""

    required_keys = ("chosen", "rejected", "chosen_mask", "rejected_mask")
    collate_fn = staticmethod(dpo_collate_fn)

    @classmethod
    def build_processor(
        cls, tokenizer_path: Optional[str], max_len: int
    ) -> Optional[Callable[[Dict], Dict[str, Tensor]]]:
        if tokenizer_path is None:
            return None
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        return partial(dpo_processor, tokenizer=tokenizer, max_len=max_len)

    def __init__(self, store: Store):
        super().__init__(store)
        for name in ("chosen", "rejected"):
            store.validate_record_alignment([name, f"{name}_mask"])

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        record = self.store.fetch_record(index, list(self.required_keys))
        return {
            "chosen": record["chosen"].to(dtype=torch.long),
            "rejected": record["rejected"].to(dtype=torch.long),
            "chosen_mask": record["chosen_mask"].to(dtype=torch.bool),
            "rejected_mask": record["rejected_mask"].to(dtype=torch.bool),
        }


@DatasetFactory.register("grpo")
class GRPODataset(BaseDataset):
    """Dataset for offline Group Relative Policy Optimization."""

    required_keys = ("prompts", "responses", "masks", "rewards")
    collate_fn = staticmethod(grpo_collate_fn)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        record = self.store.fetch_record(index, list(self.required_keys))
        return {
            "prompts": record["prompts"].to(dtype=torch.long),
            "responses": [r.to(dtype=torch.long) for r in record["responses"]],
            "masks": [m.to(dtype=torch.bool) for m in record["masks"]],
            "rewards": record["rewards"].to(dtype=torch.float32),
        }


def _prompt_record_processor(record: Dict[str, Any]) -> Dict[str, Any]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Online RL prompt record requires a non-empty 'messages' list")
    return {
        "messages": messages,
        "tools": record.get("tools"),
        "enable_thinking": record.get("enable_thinking"),
        "ground_truth": record.get("ground_truth"),
        "extra_info": dict(record.get("extra_info") or {}),
    }


@DatasetFactory.register("online_grpo")
@DatasetFactory.register("online_ppo")
@DatasetFactory.register("online_dpo")
class PromptDataset(BaseDataset):
    """JSONL prompt dataset for online RL strategies."""

    required_keys = ("messages",)
    collate_fn = staticmethod(prompt_collate_fn)

    @classmethod
    def build_processor(
        cls, tokenizer_path: Optional[str], max_len: int
    ) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        del tokenizer_path, max_len
        return _prompt_record_processor

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.store[index]
