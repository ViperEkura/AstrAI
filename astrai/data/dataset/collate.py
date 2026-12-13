"""Batch collate functions for SEQ, SFT, DPO, GRPO, and online RL prompt datasets."""

from functools import partial
from typing import Any, Callable, Dict, List, Sequence

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence


def _pad_position_ids(sequences: Sequence[Tensor]) -> Tensor:
    """Right-pad 1-D position_ids with 0..pad_len-1 so padding forms one segment."""
    max_len = max(seq.size(0) for seq in sequences)
    out = torch.empty(
        (len(sequences), max_len),
        dtype=sequences[0].dtype,
        device=sequences[0].device,
    )
    for row_idx, seq in enumerate(sequences):
        length = seq.size(0)
        out[row_idx, :length] = seq
        pad_len = max_len - length
        if pad_len:
            out[row_idx, length:] = torch.arange(
                pad_len, dtype=seq.dtype, device=seq.device
            )
    return out


_FIELD_PADDERS: Dict[str, Callable[[List[Tensor]], Tensor]] = {
    "input_ids": partial(pad_sequence, batch_first=True, padding_value=0),
    "target_ids": partial(pad_sequence, batch_first=True, padding_value=-100),
    "position_ids": _pad_position_ids,
    "loss_mask": partial(pad_sequence, batch_first=True, padding_value=0),
}


def _collate_padded(
    rows: Sequence[Dict[str, Tensor]], keys: Sequence[str]
) -> Dict[str, Tensor]:
    return {key: _FIELD_PADDERS[key]([row[key] for row in rows]) for key in keys}


def seq_collate_fn(batch: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    """Collate flat SEQ windows or packed BFD SEQ records with boundary masking."""
    if "seq_lengths" not in batch[0]:
        return {
            key: torch.stack([sample[key] for sample in batch])
            for key in ("input_ids", "target_ids")
        }
    rows = []
    for sample in batch:
        tokens = sample["input_ids"]
        lengths = sample["seq_lengths"].tolist()
        targets = torch.full_like(tokens, -100)
        targets[:-1] = tokens[1:]
        ends = sample["seq_lengths"].cumsum(0) - 1
        targets[ends] = -100
        positions = torch.cat([torch.arange(length) for length in lengths])
        rows.append(
            {
                "input_ids": tokens,
                "target_ids": targets,
                "position_ids": positions,
            }
        )
    return _collate_padded(rows, ("input_ids", "target_ids", "position_ids"))


def sft_collate_fn(batch: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    """Pad packs at batch time; never predict across a segment or pack boundary."""
    rows = []
    for sample in batch:
        if "seq_lengths" not in sample:
            rows.append(sample)
            continue
        tokens = sample["input_ids"]
        lengths = sample["seq_lengths"].tolist()
        targets = torch.full_like(tokens, -100)
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        targets[:-1] = tokens[1:]
        mask[:-1] = sample["loss_mask"][1:]
        ends = sample["seq_lengths"].cumsum(0) - 1
        targets[ends] = -100
        mask[ends] = False
        positions = torch.cat([torch.arange(length) for length in lengths])
        rows.append(
            {
                "input_ids": tokens,
                "target_ids": targets,
                "loss_mask": mask,
                "position_ids": positions,
            }
        )
    return _collate_padded(
        rows, ("input_ids", "target_ids", "position_ids", "loss_mask")
    )


def dpo_collate_fn(batch: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    """Collate variable-length DPO samples into padded 2-D tensors."""
    B = len(batch)
    S_max = max(max(b["chosen"].size(0), b["rejected"].size(0)) for b in batch)

    chosen = torch.zeros(B, S_max, dtype=torch.long)
    rejected = torch.zeros(B, S_max, dtype=torch.long)
    chosen_mask = torch.zeros(B, S_max, dtype=torch.bool)
    rejected_mask = torch.zeros(B, S_max, dtype=torch.bool)

    for i, b in enumerate(batch):
        c_len = b["chosen"].size(0)
        r_len = b["rejected"].size(0)
        chosen[i, :c_len] = b["chosen"]
        rejected[i, :r_len] = b["rejected"]
        chosen_mask[i, :c_len] = b["chosen_mask"]
        rejected_mask[i, :r_len] = b["rejected_mask"]

    return {
        "chosen": chosen,
        "rejected": rejected,
        "chosen_mask": chosen_mask,
        "rejected_mask": rejected_mask,
    }


def grpo_collate_fn(batch: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    """Collate variable-length GRPO samples into padded 3-D tensors."""
    B = len(batch)
    G = len(batch[0]["responses"])
    P_max = max(b["prompts"].size(0) for b in batch)
    R_max = max(r.size(0) for b in batch for r in b["responses"])

    prompts = torch.zeros(B, P_max, dtype=torch.long)
    prompt_mask = torch.zeros(B, P_max, dtype=torch.bool)
    responses = torch.zeros(B, G, R_max, dtype=torch.long)
    masks = torch.zeros(B, G, R_max, dtype=torch.bool)
    rewards = torch.zeros(B, G, dtype=torch.float32)

    for i, b in enumerate(batch):
        p_len = b["prompts"].size(0)
        prompts[i, -p_len:] = b["prompts"]
        prompt_mask[i, -p_len:] = True
        rewards[i, : b["rewards"].size(0)] = b["rewards"]
        for g in range(min(G, len(b["responses"]))):
            r_len = b["responses"][g].size(0)
            responses[i, g, :r_len] = b["responses"][g]
            if g < len(b["masks"]):
                masks[i, g, :r_len] = b["masks"][g]

    return {
        "prompts": prompts,
        "prompt_mask": prompt_mask,
        "responses": responses,
        "masks": masks,
        "rewards": rewards,
    }


def prompt_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate online RL prompt records into aligned lists for rollout generation."""
    out: Dict[str, Any] = {
        "messages": [sample["messages"] for sample in batch],
        "ground_truth": [sample.get("ground_truth") for sample in batch],
        "extra_info": [dict(sample.get("extra_info") or {}) for sample in batch],
    }
    if any(sample.get("tools") is not None for sample in batch):
        out["tools"] = [sample.get("tools") for sample in batch]
    if any(sample.get("enable_thinking") is not None for sample in batch):
        out["enable_thinking"] = [sample.get("enable_thinking") for sample in batch]
    return out


__all__ = [
    "dpo_collate_fn",
    "grpo_collate_fn",
    "prompt_collate_fn",
    "seq_collate_fn",
    "sft_collate_fn",
]
