"""Shared preprocessing kernel used by :class:`Pipeline` and :class:`TokenizeTransform`."""

import logging
from itertools import chain
from typing import Dict, List, Optional

import torch

from astrai.config.preprocess_config import PipelineConfig
from astrai.data.io import save_shard
from astrai.data.preprocess.packing import pack_sequences

logger = logging.getLogger(__name__)

_STR_TO_DTYPE: Dict[str, torch.dtype] = {
    "bool": torch.bool,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
}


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
    *,
    dtypes: Optional[Dict[str, str]] = None,
    flatten_nested: bool = False,
) -> Dict[str, List[torch.Tensor]]:
    """Convert an accumulated ``{key: [per-record ids]}`` dict to tensors."""
    tensors: Dict[str, List[torch.Tensor]] = {}
    for key, ids_list in raw.items():
        if not ids_list:
            tensors[key] = []
            continue
        dt = (
            _STR_TO_DTYPE.get(dtypes.get(key, "int32"), torch.int32)
            if dtypes is not None
            else None
        )
        if ids_list and isinstance(ids_list[0], list):
            if flatten_nested:
                tensors[key] = [
                    torch.tensor(
                        list(chain.from_iterable(ids))
                        if ids and isinstance(ids[0], list)
                        else ids,
                        dtype=dt if dt is not None else infer_dtype(ids),
                    )
                    for ids in ids_list
                ]
            else:
                tensors[key] = [
                    [
                        torch.tensor(
                            sub, dtype=dt if dt is not None else infer_dtype(sub)
                        )
                        for sub in ids
                    ]
                    if ids and isinstance(ids[0], list)
                    else torch.tensor(
                        ids, dtype=dt if dt is not None else infer_dtype(ids)
                    )
                    for ids in ids_list
                ]
        else:
            tensors[key] = [
                torch.tensor(
                    list(chain.from_iterable(ids_list)),
                    dtype=dt if dt is not None else torch.int32,
                )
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
        required = {"sequence", "seq_lengths"}
        if not required.issubset(config.output.record_keys):
            raise ValueError(
                "Packed sequence records require sequence and seq_lengths offsets"
            )
        if config.output.position_ids_mode != "doc_reset":
            raise ValueError(
                "Packed sequence records require position_ids_mode=doc_reset"
            )
        if "loss_mask" in config.output.record_keys:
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
        if "loss_mask" not in keys:
            logger.warning(
                "Emitting stream position_ids without seq_lengths; SEQDataset "
                "requires output.record_keys=['sequence', 'seq_lengths'] for "
                "doc-reset BFD packing"
            )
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


__all__ = [
    "accumulate_record",
    "infer_dtype",
    "prepare_sequences",
    "primary_ids",
    "save_shard",
    "to_per_record_tensors",
]
