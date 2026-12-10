"""CPU batch slicing and rollout assembly shared by trainer and workers."""

from typing import Dict, List, Tuple, Union

import torch
from torch import Tensor

from astrai.trainer.rollout.types import (
    RawRollout,
    RolloutResult,
    RolloutVersionError,
)


def slice_batch(
    batch: Dict,
    indices: Union[List[int], slice],
    total: int,
    *,
    slice_sequences: bool = True,
) -> Dict:
    """Select prompt rows; continuous slices retain tensor views.

    Legacy strategy replay shares non-tensor metadata across updates, while
    worker/global-window batches also select aligned Python sequences.
    """
    result = {}
    for key, value in batch.items():
        if isinstance(value, Tensor) and value.ndim and value.shape[0] == total:
            result[key] = value[indices]
        elif (
            slice_sequences and isinstance(value, (list, tuple)) and len(value) == total
        ):
            result[key] = (
                value[indices]
                if isinstance(indices, slice)
                else [value[index] for index in indices]
            )
        else:
            result[key] = value
    return result


def merge_rollouts(parts: List[Tuple[List[int], RawRollout]], total: int) -> RawRollout:
    """Restore input order while retaining prompt-left and response-right pads."""
    first = parts[0][1]
    versions = {raw.policy_version for _, raw in parts}
    if versions != {first.policy_version}:
        raise RolloutVersionError(f"mixed rollout versions: {sorted(versions)}")
    group_size = first.responses.shape[1]
    prompt_len = max(raw.prompts.shape[1] for _, raw in parts)
    response_len = max(raw.responses.shape[2] for _, raw in parts)
    prompts = torch.zeros(total, prompt_len, dtype=torch.long)
    prompt_mask = torch.zeros(total, prompt_len, dtype=torch.bool)
    responses = torch.zeros(total, group_size, response_len, dtype=torch.long)
    response_mask = torch.zeros(total, group_size, response_len, dtype=torch.bool)
    logprobs_old = torch.zeros(total, group_size, response_len, dtype=torch.float)
    device = first.prompts.device
    prompts = prompts.to(device=device)
    prompt_mask = prompt_mask.to(device=device)
    responses = responses.to(device=device)
    response_mask = response_mask.to(device=device)
    logprobs_old = logprobs_old.to(device=device)
    prompt_texts = [""] * total
    response_texts = [[] for _ in range(total)]
    finish_reasons = [[] for _ in range(total)]
    has_messages = any(raw.messages for _, raw in parts)
    has_ground_truths = any(raw.ground_truths for _, raw in parts)
    has_extra_info = any(raw.extra_info for _, raw in parts)
    messages = [[] for _ in range(total)] if has_messages else []
    ground_truths = [None] * total if has_ground_truths else []
    extra_info = [{} for _ in range(total)] if has_extra_info else []
    for indices, raw in parts:
        local_prompt_len = raw.prompts.shape[1]
        local_response_len = raw.responses.shape[2]
        prompts[indices, -local_prompt_len:] = raw.prompts.to(device=device)
        prompt_mask[indices, -local_prompt_len:] = raw.prompt_mask.to(device=device)
        responses[indices, :, :local_response_len] = raw.responses.to(device=device)
        response_mask[indices, :, :local_response_len] = raw.response_mask.to(
            device=device
        )
        logprobs_old[indices, :, :local_response_len] = raw.logprobs_old.to(
            device=device
        )
        for local, global_index in enumerate(indices):
            prompt_texts[global_index] = raw.prompt_texts[local]
            response_texts[global_index] = raw.response_texts[local]
            finish_reasons[global_index] = raw.finish_reasons[local]
            if has_messages and local < len(raw.messages):
                messages[global_index] = raw.messages[local]
            if has_ground_truths and local < len(raw.ground_truths):
                ground_truths[global_index] = raw.ground_truths[local]
            if has_extra_info and local < len(raw.extra_info):
                extra_info[global_index] = raw.extra_info[local]
    return RawRollout(
        prompts=prompts,
        prompt_mask=prompt_mask,
        responses=responses,
        response_mask=response_mask,
        logprobs_old=logprobs_old,
        policy_version=first.policy_version,
        prompt_texts=prompt_texts,
        response_texts=response_texts,
        finish_reasons=finish_reasons,
        messages=messages,
        ground_truths=ground_truths,
        extra_info=extra_info,
    )


def merge_rollout_results(
    parts: List[Tuple[List[int], RolloutResult]], total: int
) -> RolloutResult:
    """Merge scored rollout subsets back into full prompt-batch order."""
    merged_raw = merge_rollouts(parts, total)
    first = parts[0][1]
    rewards = torch.zeros(
        total,
        first.rewards.shape[1],
        dtype=first.rewards.dtype,
        device=first.rewards.device,
    )
    for indices, result in parts:
        rewards[indices] = result.rewards.to(device=rewards.device, dtype=rewards.dtype)
    return RolloutResult.from_raw(merged_raw, rewards)
