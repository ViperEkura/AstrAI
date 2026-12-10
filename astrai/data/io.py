"""Shared data I/O helpers: JSON/JSONL reading, format detection, and binary sharding."""

import glob
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

import torch

from astrai.serialization import save_bin

logger = logging.getLogger(__name__)


def detect_format(load_path: str) -> str:
    """Auto-detect storage format ("bin" or "jsonl") from a file or directory."""
    root = Path(load_path)
    if root.is_file():
        suffix = root.suffix.lower()
        if suffix == ".jsonl":
            return "jsonl"
        raise ValueError(f"Unsupported file format: {suffix}")

    bin_files = glob.glob(str(root / "**" / "*.bin"), recursive=True)
    if bin_files:
        has_meta = (root / "meta.json").exists() or bool(
            glob.glob(str(root / "**" / "meta.json"), recursive=True)
        )
        if has_meta:
            return "bin"
    if glob.glob(str(root / "**" / "*.jsonl"), recursive=True):
        return "jsonl"
    raise FileNotFoundError(f"No supported data files found at {load_path}")


def iter_json_records(
    path: Union[str, Path], *, skip_invalid: bool = False
) -> Iterator[Dict]:
    """Stream JSON or JSONL records from a single file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix.lower() == ".json":
            data = json.load(f)
            if isinstance(data, dict):
                yield data
            elif isinstance(data, list):
                yield from data
            return
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if not skip_invalid:
                    raise
                logger.warning("Failed to parse JSON line in %s, skipping", path)


def read_jsonl(root: Union[str, Path]) -> List[Dict]:
    """Read raw JSONL records in sorted file order, skipping malformed lines."""
    path = Path(root)
    paths = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    records: List[Dict] = []
    for file_path in paths:
        records.extend(iter_json_records(file_path, skip_invalid=True))
    return records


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


__all__ = ["detect_format", "iter_json_records", "read_jsonl", "save_shard"]
