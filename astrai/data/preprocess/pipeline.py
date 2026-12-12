"""Config-driven JSONL preprocessing pipeline.

Composes :func:`render_batch` with
sharding and flush to ``.bin`` storage.  Packing, position-id
generation and storage writing are each delegated to pluggable strategies,
dispatched by configuration keys.

Record iteration, mask building, primary-id extraction and per-key
accumulation are shared with :class:`TokenizeTransform` via the
:mod:`astrai.data.preprocess.core` helpers.
"""

import logging
import os
from collections import defaultdict
from typing import Dict, List, Optional

import torch
import tqdm

from astrai.config.preprocess_config import PipelineConfig
from astrai.data.io import iter_json_records, save_shard
from astrai.data.preprocess.builder import render_batch, render_item
from astrai.data.preprocess.core import (
    accumulate_record,
    prepare_sequences,
    primary_ids,
    to_per_record_tensors,
)
from astrai.tokenize import AutoTokenizer

logger = logging.getLogger(__name__)


def filter_by_length(text: str, min_len: int = 50, max_len: int = 2_000_000) -> bool:
    return min_len <= len(text) <= max_len


class Pipeline:
    """Tokenization pipeline driven by a declarative :class:`PipelineConfig`.

    Usage::

        config = PipelineConfig.from_file("sft_pipeline.json")
        Pipeline(config, ["data.jsonl"], output_dir="out", tokenizer_path="params").run()
    """

    def __init__(
        self,
        config: PipelineConfig,
        input_paths: List[str],
        output_dir: str,
        tokenizer_path: str,
    ):
        if config.output.storage_format != "bin":
            raise ValueError("Pipeline output storage_format only supports 'bin'")
        os.makedirs(output_dir, exist_ok=True)
        self.config = config
        self.paths = input_paths
        self.output_dir = output_dir
        self.tokenizer_path = tokenizer_path

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    def transform(self, item: Dict) -> Optional[Dict]:
        return render_item(item, self.config, self.tokenizer)

    def transform_batch(self, items: List[Dict]) -> List[Optional[Dict]]:
        return render_batch(items, self.config, self.tokenizer)

    def run(self):
        domains: Dict = defaultdict(lambda: defaultdict(list))
        total_tokens = 0
        shard_idx: Dict[str, int] = defaultdict(int)
        count = 0

        pp = self.config.preprocessing

        progress = tqdm.tqdm(desc="Tokenizing", unit="docs", mininterval=0.5)
        stop = False
        for items in self._iter_batches(pp.batch_size):
            progress.update(len(items))
            try:
                results = self.transform_batch(items)
            except Exception:
                logger.warning(
                    "Failed to process batch, retrying records individually",
                    exc_info=True,
                )
                results = []
                for item in items:
                    try:
                        results.append(self.transform(item))
                    except Exception:
                        logger.warning(
                            "Failed to process item, skipping", exc_info=True
                        )
                        results.append(None)

            for result in results:
                if pp.max_items and count >= pp.max_items:
                    stop = True
                    break
                if result is None:
                    continue

                self._complete_record_masks(result)
                domain = result.pop("domain", "__default__")
                ids = primary_ids(result)
                if not ids:
                    continue

                bucket = domains[domain]
                accumulate_record(bucket, result, ids)

                count += 1
                total_tokens += len(ids)

                if total_tokens >= self.config.output.max_tokens_per_shard:
                    self._flush(domains, shard_idx)
                    domains.clear()
                    total_tokens = 0
            if stop:
                break

        progress.close()

        if total_tokens > 0:
            self._flush(domains, shard_idx)

    def _complete_record_masks(self, result: Dict) -> None:
        record_keys = set(self.config.output.record_keys)
        if not record_keys:
            return
        sources = self.config.input.sources or {}
        for name, spec in sources.items():
            mask_key = spec.get("mask_key", f"{name}_mask")
            if not {name, mask_key}.issubset(record_keys) or name not in result:
                continue
            if mask_key not in result:
                result[mask_key] = [1] * len(result[name])
            if len(result[name]) != len(result[mask_key]):
                raise ValueError(
                    f"Record mask '{mask_key}' must match '{name}' lengths"
                )
        if "sequence" in result and "loss_mask" in record_keys:
            result.setdefault("loss_mask", [1] * len(result["sequence"]))
        missing = record_keys.difference(result).difference({"seq_lengths"})
        if missing:
            raise ValueError(f"Record output is missing fields: {sorted(missing)}")

    def _validate_record_masks(self, tensors: Dict[str, List[torch.Tensor]]) -> None:
        record_keys = set(self.config.output.record_keys)
        for name, spec in (self.config.input.sources or {}).items():
            mask_key = spec.get("mask_key", f"{name}_mask")
            if not {name, mask_key}.issubset(record_keys):
                continue
            sequences, masks = tensors[name], tensors[mask_key]
            if len(sequences) != len(masks) or any(
                sequence.numel() != mask.numel()
                for sequence, mask in zip(sequences, masks)
            ):
                raise ValueError(
                    f"Record mask '{mask_key}' must match '{name}' lengths"
                )

    def _iter_items(self):
        for path in self.paths:
            yield from iter_json_records(path)

    def _iter_batches(self, batch_size: int):
        batch_size = max(1, batch_size)
        batch = []
        for item in self._iter_items():
            batch.append(item)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def _flush(self, domains, shard_idx):
        for domain, keys in domains.items():
            idx = shard_idx[domain]

            keys = prepare_sequences(dict(keys), self.config)
            if "sequence" in keys and not keys["sequence"]:
                logger.warning(
                    "Skipping empty shard %s/shard_%04d after overflow filtering",
                    domain,
                    idx,
                )
                continue
            tensors = self._to_tensors(keys)

            self._validate_record_masks(tensors)
            writer_kwargs = (
                {"record_keys": self.config.output.record_keys}
                if self.config.output.record_keys
                else {}
            )
            save_shard(self.output_dir, domain, idx, tensors, **writer_kwargs)
            shard_idx[domain] = idx + 1

            first_key = "sequence" if "sequence" in tensors else next(iter(tensors))
            tqdm.tqdm.write(
                f"  saved {domain}/shard_{idx:04d}  "
                f"({sum(t.numel() for t in tensors[first_key]):,} tokens)"
            )

    def _to_tensors(self, keys: Dict[str, List]) -> Dict[str, List[torch.Tensor]]:
        return to_per_record_tensors(
            keys, dtypes=self.config.output.dtype, flatten_nested=True
        )
