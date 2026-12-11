"""Unified data package: shared I/O & transforms, dataset loading, and preprocessing."""

from astrai.data.dataset import (
    BaseDataset,
    DatasetFactory,
    GlobalBatchSampler,
    JsonlStore,
    MmapStore,
    RDSampler,
    Store,
    StoreFactory,
    dpo_collate_fn,
    grpo_collate_fn,
    load_bin,
    prompt_collate_fn,
    save_bin,
    sft_collate_fn,
)
from astrai.data.io import detect_format, iter_json_records, read_jsonl, save_shard
from astrai.data.preprocess import (
    Pipeline,
    filter_by_length,
    pack_sequences,
    plan_bfd,
    render_batch,
    render_item,
)
from astrai.data.transform import (
    TokenizeTransform,
    build_jsonl_transform,
    dpo_processor,
    dpo_tokenize,
)

__all__ = [
    "BaseDataset",
    "DatasetFactory",
    "GlobalBatchSampler",
    "JsonlStore",
    "MmapStore",
    "Pipeline",
    "RDSampler",
    "Store",
    "StoreFactory",
    "TokenizeTransform",
    "build_jsonl_transform",
    "detect_format",
    "dpo_collate_fn",
    "dpo_processor",
    "dpo_tokenize",
    "filter_by_length",
    "grpo_collate_fn",
    "iter_json_records",
    "load_bin",
    "pack_sequences",
    "plan_bfd",
    "prompt_collate_fn",
    "read_jsonl",
    "render_batch",
    "render_item",
    "save_bin",
    "save_shard",
    "sft_collate_fn",
]
