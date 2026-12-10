"""Tokenization transform for JSONL record streams."""

import json
from pathlib import Path
from typing import Dict, List

from astrai.config.preprocess_config import PipelineConfig
from astrai.preprocessing.builder import render_batch
from astrai.preprocessing.core import (
    accumulate_record,
    prepare_sequences,
    primary_ids,
    to_per_record_tensors,
)
from astrai.tokenize import AutoTokenizer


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
