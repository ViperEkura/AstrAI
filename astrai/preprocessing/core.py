"""Shared preprocessing kernel used by :class:`Pipeline` and :class:`TokenizeTransform`."""

import logging
import os
import shutil
from itertools import chain
from typing import Dict, List, Optional

import torch

from astrai.config.preprocess_config import PipelineConfig
from astrai.preprocessing.packing import pack_sequences
from astrai.serialization import save_bin

logger = logging.getLogger(__name__)


def primary_ids(result: Dict) -> List[int]:
    """Return the first flat int-list value in *result*."""
    for val in result.values():
        if isinstance(val, list) and val and isinstance(val[0], int):
            return val
    return []


def infer_dtype(ids: List) -> torch.dtype:
    """Float values become float32, everything else int32."""
    if ids and isinstance(ids[0], float):
        return torch.float32
    return torch.int32


def to_per_record_tensors(
    raw: Dict[str, List],
) -> Dict[str, List[torch.Tensor]]:
    """Convert an accumulated ``{key: [per-record ids]}`` dict to tensors."""
    tensors: Dict[str, List[torch.Tensor]] = {}
    for key, ids_list in raw.items():
        if ids_list and isinstance(ids_list[0], list):
            tensors[key] = [
                [torch.tensor(sub, dtype=infer_dtype(sub)) for sub in ids]
                if ids and isinstance(ids[0], list)
                else torch.tensor(ids, dtype=infer_dtype(ids))
                for ids in ids_list
            ]
        else:
            tensors[key] = [
                torch.tensor(list(chain.from_iterable(ids_list)), dtype=torch.int32)
            ]
    return tensors


def _mask_source_key(key: str, container: Dict) -> Optional[str]:
    if key == "loss_mask" and "sequence" in container:
        return "sequence"
    if key.endswith("_mask"):
        base = key.removesuffix("_mask")
        if base in container:
            return base
    return "sequence" if "sequence" in container else None


def accumulate_record(bucket: Dict, result: Dict, ids: List[int]) -> None:
    """Append *result* to *bucket*, filling omitted all-ones masks per paired key."""
    for key in result.keys() - bucket.keys():
        fill = 1 if key == "loss_mask" or key.endswith("_mask") else 0
        source = _mask_source_key(key, bucket)
        seqs = bucket.get(source, []) if source is not None else []
        bucket[key] = [[fill] * len(seq) for seq in seqs]
    for key in bucket:
        if key in result:
            bucket[key].append(result[key])
            continue
        fill = 1 if key == "loss_mask" or key.endswith("_mask") else 0
        source = _mask_source_key(key, result)
        length = len(result[source]) if source is not None else len(ids)
        bucket[key].append([fill] * length)


def prepare_sequences(keys: Dict, config: PipelineConfig) -> Dict:
    """Shared single-output overflow, packing, and boundary representation."""
    if "sequence" not in keys:
        return keys
    pp = config.preprocessing
    record_mode = "seq_lengths" in config.output.record_keys
    if record_mode:
        required = {"sequence", "loss_mask", "seq_lengths"}
        if not required.issubset(config.output.record_keys):
            raise ValueError(
                "SFT records require sequence, loss_mask, seq_lengths offsets"
            )
        if config.output.position_ids_mode != "doc_reset":
            raise ValueError("SFT records require position_ids_mode=doc_reset")
        keys = dict(keys)
        keys.setdefault("loss_mask", [[1] * len(seq) for seq in keys["sequence"]])
    packed = pack_sequences(
        keys,
        pp.max_seq_len,
        pp.max_packed_len,
        overflow=pp.overflow,
        packing=pp.packing,
        truncation_mode=pp.truncation_mode,
    )
    if record_mode:
        return packed
    lengths = packed.pop("seq_lengths")
    mode = config.output.position_ids_mode
    if mode == "doc_reset":
        packed["position_ids"] = [
            [position for length in segments for position in range(length)]
            for segments in lengths
        ]
    elif mode == "continuous":
        start = 0
        packed["position_ids"] = []
        for segments in lengths:
            end = start + sum(segments)
            packed["position_ids"].append(list(range(start, end)))
            start = end
    return packed


def _resolve_record_keys(
    tensors: Dict[str, List[torch.Tensor]], record_keys: Optional[List[str]]
) -> List[str]:
    keys = list(record_keys or [])
    if not keys:
        return []
    missing = set(keys).difference(tensors)
    if missing:
        raise ValueError(f"Record output is missing fields: {sorted(missing)}")
    count = len(tensors[keys[0]])
    for key in keys:
        if not count or len(tensors[key]) != count:
            raise ValueError(f"Record field '{key}' has an inconsistent record count")
        if any(
            not isinstance(tensor, torch.Tensor) or tensor.ndim != 1
            for tensor in tensors[key]
        ):
            raise ValueError(
                f"Record field '{key}' must contain one-dimensional records"
            )
    return keys


def save_shard(
    output_dir: str,
    domain: str,
    shard_idx: int,
    tensors: Dict[str, List[torch.Tensor]],
    record_keys: Optional[List[str]] = None,
) -> None:
    """Validate record tensors and write one binary shard, cleaning up on failure."""
    shard_path = os.path.join(output_dir, domain, f"shard_{shard_idx:04d}")
    try:
        resolved = _resolve_record_keys(tensors, record_keys)
        save_bin(shard_path, tensors, record_keys=resolved)
    except Exception:
        if os.path.exists(shard_path):
            shutil.rmtree(shard_path, ignore_errors=True)
        logger.error(
            "Failed to write shard %s/shard_%04d, cleaned up partial output",
            domain,
            shard_idx,
            exc_info=True,
        )
        raise
