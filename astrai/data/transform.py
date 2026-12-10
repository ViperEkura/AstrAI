"""Tokenization transforms for JSONL datasets and DPO records."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import Tensor

from astrai.config.preprocess_config import PipelineConfig
from astrai.data.preprocess.builder import render_batch
from astrai.data.preprocess.core import (
    accumulate_record,
    prepare_sequences,
    primary_ids,
    to_per_record_tensors,
)
from astrai.tokenize import AutoTokenizer

_DEFAULT_MESSAGES_CONFIG = {
    "version": 1,
    "input": {"sections": [{"field": "messages", "action": "$role", "template": True}]},
    "mask": {"system": "mask", "user": "mask", "assistant": "train"},
    "mask_default": "mask",
    "output": {"position_ids_mode": "doc_reset"},
}


class TokenizeTransform:
    """Tokenize raw JSONL record dicts into per-key tensor lists."""

    def __init__(self, config: PipelineConfig, tokenizer_path: str):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    @classmethod
    def from_config_file(cls, config_path: str) -> "TokenizeTransform":
        """Build from a ``dataset_config.json`` file path."""
        root = Path(config_path).parent
        with open(config_path, "r", encoding="utf-8") as f:
            raw_config = json.load(f)
        tokenizer_path = raw_config.pop("tokenizer_path", None) or str(root)
        config = PipelineConfig.from_dict(raw_config)
        return cls(config, tokenizer_path)

    def apply(self, records: List[Dict]) -> Dict[str, List]:
        """Tokenize a list of raw record dicts into per-record tensor lists."""
        raw: Dict[str, List] = {}
        for result in render_batch(records, self.config, self.tokenizer):
            if result is None:
                continue
            result.pop("domain", None)
            ids = primary_ids(result)
            if not ids:
                continue
            if "sequence" in result:
                accumulate_record(raw, result, ids)
            else:
                for key, value in result.items():
                    raw.setdefault(key, []).append(value)
        return to_per_record_tensors(prepare_sequences(raw, self.config))


def build_jsonl_transform(
    path: str, tokenizer_path: Optional[str] = None
) -> Optional[TokenizeTransform]:
    """Auto-build a TokenizeTransform for JSONL eager loading."""
    root = Path(path)
    config_path = root / "dataset_config.json" if root.is_dir() else None
    if config_path is not None and config_path.exists():
        return TokenizeTransform.from_config_file(str(config_path))
    if tokenizer_path:
        config = PipelineConfig.from_dict(_DEFAULT_MESSAGES_CONFIG)
        return TokenizeTransform(config, tokenizer_path)
    return None


def _to_messages(value) -> List:
    """Accept str or conversation list; return message list."""
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if isinstance(value, list):
        return value
    return [{"role": "user", "content": str(value)}]


def _to_assistant_messages(value) -> Optional[List[Dict]]:
    """Accept str, message dict, or message list; preserve reasoning/tool fields."""
    if value is None:
        return None
    if isinstance(value, str):
        return [{"role": "assistant", "content": value}]
    if isinstance(value, dict):
        return [{"role": "assistant", **value}]
    if isinstance(value, list):
        msgs = [{"role": "assistant", **m} for m in value if isinstance(m, dict)]
        return msgs if msgs else None
    return None


def dpo_tokenize(
    record: Dict,
    tokenizer,
    max_len: int = 2048,
    *,
    enable_thinking: Optional[bool] = None,
    strip_history_thinking: bool = False,
) -> Optional[Dict]:
    """Tokenize one DPO record into chosen/rejected + masks using chat template."""
    prompt = record.get("prompt") or record.get("input")
    chosen = record.get("chosen")
    rejected = record.get("rejected")
    if prompt is None or chosen is None or rejected is None:
        return None

    prompt_messages = _to_messages(prompt)
    chosen_tail = _to_assistant_messages(chosen)
    rejected_tail = _to_assistant_messages(rejected)
    if chosen_tail is None or rejected_tail is None:
        return None
    chosen_messages = prompt_messages + chosen_tail
    rejected_messages = prompt_messages + rejected_tail

    effective_thinking = record.get("enable_thinking")
    if effective_thinking is None:
        effective_thinking = enable_thinking
    template_kwargs = {}
    if record.get("tools"):
        template_kwargs["tools"] = record["tools"]
    if effective_thinking is not None:
        template_kwargs["enable_thinking"] = effective_thinking
    if strip_history_thinking:
        template_kwargs["strip_history_thinking"] = True

    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages, tokenize=True, add_generation_prompt=True, **template_kwargs
    )
    ch_ids = tokenizer.apply_chat_template(
        chosen_messages, tokenize=True, add_generation_prompt=False, **template_kwargs
    )
    re_ids = tokenizer.apply_chat_template(
        rejected_messages, tokenize=True, add_generation_prompt=False, **template_kwargs
    )

    full_ch = ch_ids[:max_len]
    full_re = re_ids[:max_len]

    prompt_len = min(len(prompt_ids), max_len)
    ch_mask = ([0] * prompt_len + [1] * max(0, len(full_ch) - prompt_len))[:max_len]
    re_mask = ([0] * prompt_len + [1] * max(0, len(full_re) - prompt_len))[:max_len]

    return {
        "chosen": full_ch,
        "rejected": full_re,
        "chosen_mask": ch_mask,
        "rejected_mask": re_mask,
    }


def dpo_processor(
    record: Dict,
    tokenizer,
    max_len: int = 2048,
) -> Dict[str, Tensor]:
    """DPO processor: wraps :func:`dpo_tokenize` and returns tensors."""
    result = dpo_tokenize(record, tokenizer, max_len=max_len)
    if result is None:
        raise ValueError(f"Malformed DPO record: {list(record.keys())}")
    return {
        "chosen": torch.tensor(result["chosen"], dtype=torch.int32),
        "rejected": torch.tensor(result["rejected"], dtype=torch.int32),
        "chosen_mask": torch.tensor(result["chosen_mask"], dtype=torch.bool),
        "rejected_mask": torch.tensor(result["rejected_mask"], dtype=torch.bool),
    }


__all__ = [
    "TokenizeTransform",
    "build_jsonl_transform",
    "dpo_processor",
    "dpo_tokenize",
]
