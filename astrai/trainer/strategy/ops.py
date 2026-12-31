"""Training strategy implementations with factory pattern."""

from dataclasses import dataclass
from typing import (
    Dict,
    List,
    NotRequired,
    Optional,
    Tuple,
    TypedDict,
)

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from astrai.extension.attention.cuda import ROLLOUT_KV_SPLIT_SIZE
from astrai.extension.cross_entropy import is_available as ce_available
from astrai.extension.cross_entropy import linear_logprobs
from astrai.extension.runtime import snapshot_op_selection
from astrai.model.components.linear import LinearCrossEntropyHead, consistent_linear
from astrai.model.components.mlp import RouterStats


class LossOutput(TypedDict):
    loss: Tensor
    metrics: Dict[str, float]
    normalizer: NotRequired[float]


class LogprobsOutput(TypedDict):
    logprobs: Tensor
    aux_loss: Optional[Tensor]
    router_stats: Optional[List[RouterStats]]


@dataclass
class ForwardResult:
    """Model forward over the (possibly sequence-sharded) batch.

    ``logits`` keeps the model dtype. The training strategy's fused linear CE
    supplies ``loss_sum`` and leaves logits unset. MoE extras ride along so
    loss assembly can attach aux-loss and router diagnostics.
    """

    logits: Optional[Tensor]
    aux_loss: Optional[Tensor] = None
    router_stats: Optional[List[RouterStats]] = None
    loss_sum: Optional[Tensor] = None


def move_to_device(batch: Dict[str, Tensor], device: str) -> Dict[str, Tensor]:
    """Move batch tensors to specified device with non-blocking transfer.

    Non-tensor values (e.g. the rollout's per-response ``finish_reasons``)
    pass through untouched — only tensors can carry a device.
    """
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


#: Model-dtype byte budget for one row-chunk of the deferred lm_head matmul
#: in :func:`_chunked_token_logprobs`.  64 MB of bf16 logits per chunk keeps
#: the fp32 upcast + logsumexp workspace well under a quarter gigabyte while
#: amortizing the GEMM over hundreds of rows.
_CHUNK_LOGIT_BYTES = 64 * 1024 * 1024


def _policy_logits(logits: Tensor, temperature: float) -> Tensor:
    logits = logits.float()
    return logits if temperature == 1.0 else logits / temperature


def _can_use_cuda_linear_logprobs(hidden_states: Tensor, weight: Tensor) -> bool:
    if not (ce_available() and hidden_states.is_cuda and weight.is_cuda):
        return False
    if isinstance(weight, DTensor):
        return False
    if snapshot_op_selection().choice("attention")[0] == "cuda_consistent":
        return False
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda") in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        )
    return hidden_states.dtype == weight.dtype and hidden_states.dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    )


def _chunked_token_logprobs(
    hidden_states: Tensor, weight: Tensor, targets: Tensor, temperature: float = 1.0
):
    """Per-token log-probs without materializing the full ``[N, S, V]`` tensor.

    The model forward is taken with ``skip_lm_head=True`` so only the
    post-norm hidden states ``[N, S, H]`` exist; rows are then pushed
    through ``lm_head`` in chunks sized by :data:`_CHUNK_LOGIT_BYTES`.
    Each chunk computes the same expression as the full-tensor path —
    ``gather(log_softmax(logits.float()))[target] == logits[target].float()
    - logsumexp(logits.float())`` — so results agree up to bf16 GEMM
    tiling noise.  No-grad callers only (autograd would retain every
    chunk's logits, defeating the point).
    """
    n, s, hidden = hidden_states.shape
    flat_hidden = hidden_states.reshape(n * s, hidden)
    flat_targets = targets.reshape(n * s)
    vocab, dtype_bytes = weight.shape[0], weight.element_size()
    rows_per_chunk = max(1, _CHUNK_LOGIT_BYTES // (vocab * dtype_bytes))
    if _can_use_cuda_linear_logprobs(hidden_states, weight):
        return linear_logprobs(
            flat_hidden,
            weight,
            flat_targets,
            temperature=temperature,
            chunk_size=rows_per_chunk,
        ).view(n, s)
    out = torch.empty(n * s, dtype=torch.float32, device=hidden_states.device)
    for start in range(0, n * s, rows_per_chunk):
        end = min(start + rows_per_chunk, n * s)
        logits = _policy_logits(
            consistent_linear(flat_hidden[start:end], weight), temperature
        )
        picked = logits.gather(-1, flat_targets[start:end].unsqueeze(-1)).squeeze(-1)
        out[start:end] = picked - torch.logsumexp(logits, dim=-1)
    return out.view(n, s)


def _chunked_token_logprobs_grad(
    hidden_states: Tensor, weight: Tensor, targets: Tensor, temperature: float = 1.0
) -> Tensor:
    """Gradient-enabled twin of :func:`_chunked_token_logprobs`.

    When the CUDA ``cross_entropy`` extension is available and batch-invariant
    ``cuda_consistent`` mode is not active, delegates to ``linear_logprobs``
    (C++ autograd with online softmax and saved ``[N*S]`` LSE). Otherwise falls
    back to non-reentrant activation checkpointing over row chunks.
    """
    n, s, hidden = hidden_states.shape
    flat_hidden = hidden_states.reshape(n * s, hidden)
    flat_targets = targets.reshape(n * s)
    vocab, dtype_bytes = weight.shape[0], weight.element_size()
    rows_per_chunk = max(1, _CHUNK_LOGIT_BYTES // (vocab * dtype_bytes))
    if _can_use_cuda_linear_logprobs(hidden_states, weight):
        return linear_logprobs(
            flat_hidden,
            weight,
            flat_targets,
            temperature=temperature,
            chunk_size=rows_per_chunk,
        ).view(n, s)

    use_consistent = snapshot_op_selection().choice("attention")[0] == "cuda_consistent"

    def chunk_logprobs(chunk_hidden: Tensor, chunk_targets: Tensor) -> Tensor:
        logits = _policy_logits(
            consistent_linear(chunk_hidden, weight, consistent=use_consistent),
            temperature,
        )
        picked = logits.gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1)
        return picked - torch.logsumexp(logits, dim=-1)

    pieces = []
    for start in range(0, n * s, rows_per_chunk):
        end = min(start + rows_per_chunk, n * s)
        pieces.append(
            torch_checkpoint(
                chunk_logprobs,
                flat_hidden[start:end],
                flat_targets[start:end],
                use_reentrant=False,
            )
        )
    return torch.cat(pieces).view(n, s)


def _uses_head_loss_fn(model: nn.Module) -> bool:
    """Return True when chunked log-probs should execute inside ``lm_head.forward``.

    FSDP2 (both ``fully_shard`` and ``replicate``) wraps ``model.lm_head``
    in-place with a ``DTensor`` weight that is unsharded to a plain tensor
    only inside ``lm_head.forward``; reading ``model.lm_head.weight`` directly
    outside forward fails with a mixed ``Tensor``/``DTensor`` matmul error and
    also disables the CUDA fused ``linear_logprobs`` kernel.  Classic
    ``DistributedDataParallel`` must instead keep using the weight returned
    from ``model.forward`` so DDP's backward bucket hooks stay attached.
    """
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return False
    return isinstance(getattr(model, "lm_head", None), LinearCrossEntropyHead)


def _run_chunked_logprobs(
    model: nn.Module,
    hidden_states: Tensor,
    targets: Tensor,
    temperature: float,
    *,
    fallback_weight: Optional[Tensor] = None,
) -> Tensor:
    chunk_fn = (
        _chunked_token_logprobs_grad
        if torch.is_grad_enabled()
        else _chunked_token_logprobs
    )
    if _uses_head_loss_fn(model):
        # ``.clone()`` materializes a non-view tensor because FSDP2's post-
        # forward hook warns (and can drop pre-backward hooks under in-place
        # ops) when a wrapped module returns a view such as ``.view(n, s)``.
        return model.lm_head(
            hidden_states,
            loss_fn=lambda h, w, _b: chunk_fn(h, w, targets, temperature).clone(),
        )
    weight = fallback_weight if fallback_weight is not None else model.lm_head.weight
    return chunk_fn(hidden_states, weight, targets, temperature)


def _truncation_metric(finish_reasons: List[List[str]]) -> Dict[str, Tensor]:
    """Response-termination observability from rollout finish reasons.

    Distinguishes natural stops from length-truncated generations: a high
    truncation rate means the overlong penalty (and PPO's no-bootstrap-at-
    truncation convention) dominates the objective rather than the request
    reward.  Empty when the rollout carried no finish reasons (offline
    batches, or rollouts produced before the field existed).
    """
    flat = [reason for group in finish_reasons for reason in group]
    if not flat:
        return {}
    return {
        "truncation_rate": torch.tensor(
            sum(1 for reason in flat if reason == "length") / len(flat)
        ),
        "stop_rate": torch.tensor(
            sum(1 for reason in flat if reason == "stop") / len(flat)
        ),
    }


def _importance_ratio_metrics(
    ratio: Tensor, token_masks: Tensor, clip_low: float, clip_high: float
) -> Dict[str, Tensor]:
    """Drift observability for the importance ratio ``exp(logπ - logπ_old)``.

    Reports the ratio distribution over valid tokens plus the fraction
    touching the clip band — a cheap canary for replayed rollouts going
    stale (``max_policy_lag`` too loose) or behaviour log-probs that no
    longer match the sampling policy.
    """
    with torch.no_grad():
        valid = token_masks.bool()
        zero = ratio.sum() * 0.0
        if not bool(valid.any()):
            return {
                "ratio_mean": zero,
                "ratio_min": zero,
                "ratio_max": zero,
                "clip_fraction": zero,
            }
        ratios = ratio[valid]
        clipped = ((ratios < 1 - clip_low) | (ratios > 1 + clip_high)).float().mean()
        return {
            "ratio_mean": ratios.mean(),
            "ratio_min": ratios.min(),
            "ratio_max": ratios.max(),
            "clip_fraction": clipped,
        }


def get_logprobs(
    model: nn.Module,
    input_ids: Tensor,
    attn_mask: Tensor,
    loss_mask: Tensor,
    reduction: str,
    grad_chunked: bool = False,
    temperature: float = 1.0,
) -> LogprobsOutput:
    """Compute token-wise log probabilities from model outputs.

    Args:
        model: The language model
        input_ids: Input token IDs of shape [batch_size, seq_len]
        attn_mask: Attention mask passed to the model (may include causal).
        loss_mask: Per-token mask for loss reduction.
        reduction: How to reduce over sequence dimension ("mean", "sum", "none")
        grad_chunked: Opt in to the checkpointed chunked lm_head even with
            gradients enabled (see :func:`_chunked_token_logprobs_grad`).

    Returns:
        Log probabilities with reduction applied over sequence dimension

    Under ``torch.no_grad`` the forward runs with ``skip_lm_head=True`` and
    log-probs are computed in row chunks from the hidden states (see
    :func:`_chunked_token_logprobs`) — the reference/old-policy passes never
    materialize the full ``[N, S, V]`` fp32 log-softmax.  With gradients
    enabled the full-tensor path runs unless ``grad_chunked`` is set (or the
    model cannot skip its lm_head), in which case the checkpointed chunked
    path computes the same log-probs without retaining the logits.
    """
    allowed_reductions = ["mean", "sum", "none"]
    if reduction not in allowed_reductions:
        raise ValueError(
            f"reduction must be one of {allowed_reductions}, got '{reduction}'"
        )

    shifted_input_ids = input_ids[:, 1:]
    shifted_loss_mask = loss_mask[:, 1:]

    sliced_mask = (
        attn_mask[:, :, :-1, :-1] if attn_mask.dim() == 4 else attn_mask[:, :-1]
    )
    use_chunked = (
        isinstance(model, nn.Module)
        and getattr(model, "lm_head", None) is not None
        and (grad_chunked or not torch.is_grad_enabled())
    )
    if use_chunked:
        try:
            outputs = model(input_ids[:, :-1], sliced_mask, skip_lm_head=True)
        except TypeError:
            # Model or wrapper does not accept the kwarg; full path below.
            outputs = None
        if outputs is not None and outputs.get("logits") is not None:
            # A wrapper silently ignored the flag; the chunked contract
            # (logits is None) did not hold.
            outputs = None
    else:
        outputs = None
    if outputs is None:
        outputs = model(input_ids[:, :-1], sliced_mask)

    if outputs["logits"] is None:
        token_logprobs = _run_chunked_logprobs(
            model,
            outputs["hidden_states"],
            shifted_input_ids,
            temperature,
        )
    else:
        log_probs = torch.log_softmax(
            _policy_logits(outputs["logits"], temperature), dim=-1
        )
        token_logprobs = torch.gather(
            log_probs, dim=-1, index=shifted_input_ids.unsqueeze(-1)
        ).squeeze(-1)

    if reduction == "mean":
        logprobs = (token_logprobs * shifted_loss_mask).sum(
            dim=-1
        ) / shifted_loss_mask.sum(dim=-1).clamp(min=1.0)
    elif reduction == "sum":
        logprobs = (token_logprobs * shifted_loss_mask).sum(dim=-1)
    else:
        logprobs = token_logprobs * shifted_loss_mask
    return {
        "logprobs": logprobs,
        "aux_loss": outputs.get("aux_loss"),
        "router_stats": outputs.get("router_stats"),
    }


def rollout_sequences(
    prompts: Tensor,
    prompt_mask: Tensor,
    responses: Tensor,
    response_masks: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Concatenate grouped prompts with responses for sequence scoring.

    Expands ``prompts`` [B, P] across the group dimension of ``responses``
    [B, G, R] and builds the combined key-padding + causal attention mask.

    Returns:
        ``(full_sequences, attn_mask)`` each shaped [B*G, P + R]; the
        attention mask is 4-D boolean.
    """
    group_size = responses.size(1)
    responses_flat = responses.view(-1, responses.size(-1))
    masks_flat = response_masks.view(-1, responses.size(-1)).bool()
    prompt_expanded = prompts.unsqueeze(1).repeat(1, group_size, 1).flatten(0, 1)
    prompt_mask_expanded = (
        prompt_mask.unsqueeze(1).expand(-1, group_size, -1).flatten(0, 1).bool()
    )

    full_sequences = torch.cat([prompt_expanded, responses_flat], dim=-1)
    # Build full attention mask: key-padding + causal
    key_pad = torch.cat([prompt_mask_expanded, masks_flat], dim=-1)[:, None, None, :]
    S = key_pad.shape[-1]
    causal = torch.tril(
        torch.ones(S, S, dtype=torch.bool, device=full_sequences.device)
    )[None, None, :, :]
    attn_mask = key_pad & causal
    return full_sequences, attn_mask


def _packed_rollout_token_logprobs(
    model: nn.Module,
    prompts: Tensor,
    prompt_mask: Tensor,
    responses: Tensor,
    response_masks: Tensor,
    grad_chunked: bool = False,
    temperature: float = 1.0,
) -> Optional[LogprobsOutput]:
    """Score responses on unpadded (prompt, response) runs packed into rows.

    Each run keeps positions from zero and attends only within itself through a
    block-diagonal causal mask; lm_head projects only the predicting positions.
    Returns None when the model cannot take packed 4-D masks.
    """
    # DDP keeps the model in ``.module``; the forward still goes through the
    # wrapper, and the head is applied inside it via ``logits_positions``.
    inner = getattr(model, "module", model)
    layer_types = getattr(getattr(inner, "model", None), "layer_types", ())
    if getattr(inner, "lm_head", None) is None or not layer_types:
        return None
    if not set(layer_types) <= {"gqa", "mla"}:
        return None
    batch_size, group_size, response_len = responses.shape
    prompt_len = prompts.size(1)
    width = prompt_len + response_len
    device = prompts.device
    prompt_valid = prompt_mask.bool()
    response_valid = response_masks.reshape(-1, response_len).bool()
    prompt_count = prompt_valid.sum(-1)
    response_count = response_valid.sum(-1)
    # Runs are left-padded prompts and right-padded responses; other layouts
    # keep the padded path.
    steps_p = torch.arange(prompt_len, device=device)
    steps_r = torch.arange(response_len, device=device)
    left = steps_p >= (prompt_len - prompt_count)[:, None]
    right = steps_r < response_count[:, None]
    if not (torch.equal(left, prompt_valid) and torch.equal(right, response_valid)):
        return None
    prompt_lens = prompt_count.tolist()
    response_lens = response_count.tolist()
    runs = sorted(
        (
            (prompt_lens[i // group_size] + n, i)
            for i, n in enumerate(response_lens)
            if n
        ),
        reverse=True,
    )
    if not runs:
        return None
    # Align packed run starts to the same logical KV segments as generation.
    alignment = (
        ROLLOUT_KV_SPLIT_SIZE
        if snapshot_op_selection().choice("attention")[0] == "cuda_consistent"
        else 1
    )
    fill, place = [], {}
    for length, i in runs:  # first-fit decreasing; every run fits in width
        row = next((r for r, used in enumerate(fill) if used + length <= width), None)
        if row is None:
            row = len(fill)
            fill.append(0)
        place[i] = (row, fill[row])
        fill[row] += (length + alignment - 1) // alignment * alignment
    rows = len(fill)
    source = np.full((rows, width), -1, dtype=np.int64)
    segment = -1 - np.arange(rows * width, dtype=np.int64).reshape(rows, width)
    position = np.zeros((rows, width), dtype=np.int64)
    gather_row, gather_col, scatter = [], [], []
    for i, (row, start) in place.items():
        p, n = prompt_lens[i // group_size], response_lens[i]
        span = slice(start, start + p + n)
        base = i * width
        source[row, span] = np.concatenate(
            [
                base + np.arange(prompt_len - p, prompt_len),
                base + prompt_len + np.arange(n),
            ]
        )
        segment[row, span] = i
        position[row, span] = np.arange(p + n)
        gather_row.append(np.full(n, row))
        gather_col.append(np.arange(start + p - 1, start + p - 1 + n))
        scatter.append(i * response_len + np.arange(n))
    flat = torch.cat(
        [
            prompts.repeat_interleave(group_size, dim=0),
            responses.reshape(-1, response_len),
        ],
        dim=-1,
    ).reshape(-1)
    source = torch.from_numpy(source).to(device)
    tokens = torch.where(source >= 0, flat[source.clamp(min=0)], 0)
    segment = torch.from_numpy(segment).to(device)
    causal = torch.ones(width, width, dtype=torch.bool, device=device).tril()
    attn_mask = (segment[:, :, None] == segment[:, None, :]) & causal
    gather_row = torch.from_numpy(np.concatenate(gather_row)).to(device)
    gather_col = torch.from_numpy(np.concatenate(gather_col)).to(device)
    targets = tokens[gather_row, gather_col + 1]
    # Same choice as get_logprobs: full log-softmax for gradients unless
    # grad_chunked, row-chunked otherwise.
    chunked = grad_chunked or not torch.is_grad_enabled()
    need_weight = chunked and not _uses_head_loss_fn(model)
    outputs = model(
        tokens,
        attn_mask[:, None],
        position_ids=torch.from_numpy(position).to(device),
        logits_positions=(gather_row, gather_col),
        skip_lm_head=chunked,
        return_lm_head_weight=need_weight,
    )
    if not chunked:
        log_probs = torch.log_softmax(
            _policy_logits(outputs["logits"], temperature), dim=-1
        )
        picked = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    else:
        picked = _run_chunked_logprobs(
            model,
            outputs["hidden_states"].unsqueeze(0),
            targets.unsqueeze(0),
            temperature,
            fallback_weight=outputs.get("lm_head_weight"),
        ).squeeze(0)
    scatter = torch.from_numpy(np.concatenate(scatter)).to(device)
    logprobs = picked.new_zeros(batch_size * group_size * response_len)
    logprobs = logprobs.index_put((scatter,), picked)
    return {
        "logprobs": logprobs.view(batch_size, group_size, response_len),
        "aux_loss": outputs.get("aux_loss"),
        "router_stats": outputs.get("router_stats"),
    }


def rollout_token_logprobs(
    model: nn.Module,
    prompts: Tensor,
    prompt_mask: Tensor,
    responses: Tensor,
    response_masks: Tensor,
    grad_chunked: bool = False,
    temperature: float = 1.0,
) -> LogprobsOutput:
    """Per-response-token log probabilities for a grouped rollout batch.

    Prompt tokens are masked out (0) so logprobs are computed only for
    response tokens.  ``get_logprobs`` shifts the mask by one position, so
    the first response token's logprob (predicted from the last prompt
    token) is correctly included.

    Full-attention models score unpadded (prompt, response) runs packed into
    rows (see :func:`_packed_rollout_token_logprobs`); other models keep the
    padded layout below.

    Returns:
        ``logprobs`` reshaped to [B, G, R]: position j is the log-probability
        of response token j under ``model``.
    """
    packed = _packed_rollout_token_logprobs(
        model,
        prompts,
        prompt_mask,
        responses,
        response_masks,
        grad_chunked,
        temperature,
    )
    if packed is not None:
        return packed
    batch_size, group_size, response_len = responses.shape
    prompt_len = prompts.size(1)
    full_sequences, attn_mask = rollout_sequences(
        prompts, prompt_mask, responses, response_masks
    )
    masks_flat = response_masks.view(-1, response_len)
    full_masks = torch.cat(
        [
            torch.zeros(
                batch_size * group_size,
                prompt_len,
                dtype=torch.bool,
                device=full_sequences.device,
            ),
            masks_flat,
        ],
        dim=-1,
    )

    # get_logprobs returns [B*G, S-1] (S = prompt_len + response_len).
    # Response token logprobs occupy the last ``response_len`` positions.
    output = get_logprobs(
        model,
        full_sequences,
        attn_mask,
        full_masks,
        "none",
        grad_chunked=grad_chunked,
        temperature=temperature,
    )
    output["logprobs"] = output["logprobs"][:, prompt_len - 1 :].view(
        batch_size, group_size, response_len
    )
    return output


def rollout_token_values(
    model: nn.Module,
    prompts: Tensor,
    prompt_mask: Tensor,
    responses: Tensor,
    response_masks: Tensor,
) -> Tensor:
    """Critic values [B, G, R] aligned with response token positions.

    Position j holds V(s_j) — the value of the state right before response
    token j is emitted — matching the logprob alignment of
    :func:`rollout_token_logprobs`.
    """
    prompt_len = prompts.size(1)
    full_sequences, attn_mask = rollout_sequences(
        prompts, prompt_mask, responses, response_masks
    )
    output = model(full_sequences, input_mask=attn_mask)
    values = output["values"].float()[
        :, prompt_len - 1 : prompt_len - 1 + responses.size(-1)
    ]
    return values.view(responses.shape)


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    mask: Tensor,
    gamma: float,
    gae_lambda: float,
) -> Tuple[Tensor, Tensor]:
    """Generalized advantage estimation over padded response tokens.

    Args:
        rewards: [B, G, R] per-token rewards; the terminal reward must sit
            at each response's last valid position, padded positions 0.
        values: [B, G, R] rollout-time critic values V(s_t) (see
            :func:`rollout_token_values`).
        mask: [B, G, R] valid-token mask; padded positions are excluded
            and cannot leak into valid advantages.
        gamma: Discount factor.
        gae_lambda: GAE bias/variance trade-off.

    Returns:
        ``(advantages, returns)`` shaped [B, G, R].  The episode ends at the
        last valid token (no bootstrap value beyond truncation).
    """
    response_len = rewards.size(-1)
    flat_rewards = rewards.reshape(-1, response_len)
    flat_mask = mask.reshape(-1, response_len).to(values.dtype)
    # Padded values must be zero or the backward scan would leak them.
    flat_values = values.reshape(-1, response_len) * flat_mask

    advantages = torch.zeros_like(flat_rewards)
    gae = torch.zeros_like(flat_values[:, 0])
    for t in range(response_len - 1, -1, -1):
        next_values = (
            flat_values[:, t + 1]
            if t + 1 < response_len
            else torch.zeros_like(flat_values[:, t])
        )
        delta = flat_rewards[:, t] + gamma * next_values - flat_values[:, t]
        gae = flat_mask[:, t] * (delta + gamma * gae_lambda * gae)
        advantages[:, t] = gae
    returns = advantages + flat_values
    return advantages.view_as(rewards), returns.view_as(rewards)


def _validate_behavior_logprobs(behavior_logprobs: Tensor, responses: Tensor) -> None:
    """Reject behaviour-policy logprobs that do not match the responses."""
    if behavior_logprobs.shape != responses.shape:
        raise ValueError(
            "logprobs_old shape must match responses: "
            f"got {tuple(behavior_logprobs.shape)}, "
            f"expected {tuple(responses.shape)}"
        )
    if not torch.isfinite(behavior_logprobs).all():
        raise ValueError("logprobs_old must contain only finite values")


def rollout_result_to_batch(result, **extra) -> Dict[str, Tensor]:
    """Assemble the common rollout batch mapping shared by GRPO and PPO."""
    batch: Dict[str, Tensor] = {
        "prompts": result.prompts,
        "prompt_mask": result.prompt_mask,
        "responses": result.responses,
        "masks": result.response_mask,
        "rewards": result.rewards,
        "logprobs_old": result.logprobs_old,
        "finish_reasons": result.finish_reasons,
    }
    batch.update(extra)
    return batch


def prepare_rollout_batch(
    batch: Dict[str, Tensor],
    device: str,
    *,
    require_logprobs_old: bool = True,
    missing_msg: str = "Batch must provide logprobs_old captured at rollout",
) -> Tuple[Dict[str, Tensor], Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    """Move a rollout batch to ``device`` and validate ``prompt_mask`` / ``logprobs_old``."""
    batch = move_to_device(batch, device)
    prompts = batch["prompts"]
    responses = batch["responses"]
    masks = batch["masks"]

    behavior_logprobs = batch.get("logprobs_old")
    if behavior_logprobs is not None:
        _validate_behavior_logprobs(behavior_logprobs, responses)
        behavior_logprobs = behavior_logprobs.detach().float()
    elif require_logprobs_old:
        raise ValueError(missing_msg)

    prompt_mask = batch.get("prompt_mask")
    if prompt_mask is None:
        prompt_mask = prompts.ne(0)
    return batch, prompts, prompt_mask, responses, masks, behavior_logprobs


def clipped_policy_objective(
    policy_logprobs: Tensor,
    behavior_logprobs: Tensor,
    advantages: Tensor,
    token_masks: Tensor,
    clip_eps_low: float,
    clip_eps_high: float,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute per-token PPO clipped surrogate loss and importance-ratio metrics."""
    ratio = torch.exp(policy_logprobs - behavior_logprobs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - clip_eps_low, 1 + clip_eps_high) * advantages
    per_token_loss = -torch.min(surr1, surr2)
    metrics = _importance_ratio_metrics(ratio, token_masks, clip_eps_low, clip_eps_high)
    return per_token_loss, metrics


def gspo_policy_objective(
    policy_logprobs: Tensor,
    behavior_logprobs: Tensor,
    advantages: Tensor,
    token_masks: Tensor,
    clip_eps_low: float,
    clip_eps_high: float,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute sequence-level importance-ratio clipped loss (GSPO).

    Uses the length-normalized geometric mean ratio across valid response
    tokens so clipping acts coherently at the sequence level under off-policy
    updates.
    """
    mask = token_masks.float()
    seq_len = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    seq_log_ratio = ((policy_logprobs - behavior_logprobs) * mask).sum(
        dim=-1, keepdim=True
    ) / seq_len
    seq_ratio = torch.exp(seq_log_ratio.clamp(min=-20.0, max=20.0))
    surr1 = seq_ratio * advantages
    surr2 = torch.clamp(seq_ratio, 1 - clip_eps_low, 1 + clip_eps_high) * advantages
    per_token_loss = -torch.min(surr1, surr2).expand_as(policy_logprobs)
    metrics = _importance_ratio_metrics(
        seq_ratio.expand_as(policy_logprobs), mask, clip_eps_low, clip_eps_high
    )
    return per_token_loss, metrics


def cispo_policy_objective(
    policy_logprobs: Tensor,
    behavior_logprobs: Tensor,
    advantages: Tensor,
    token_masks: Tensor,
    clip_eps_low: float,
    clip_eps_high: float,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute Clipped Importance Sampling Policy Optimization (CISPO) loss.

    Clips only the detached importance weight instead of zeroing gradients on
    clipped tokens, keeping policy gradients active for rare/high-ratio tokens.
    """
    log_ratio = (policy_logprobs - behavior_logprobs).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_weight = torch.clamp(ratio, 1 - clip_eps_low, 1 + clip_eps_high).detach()
    per_token_loss = -(clipped_weight * advantages * policy_logprobs)
    metrics = _importance_ratio_metrics(ratio, token_masks, clip_eps_low, clip_eps_high)
    return per_token_loss, metrics


def reduce_masked_loss(
    loss: Tensor,
    mask: Tensor,
    aggregation: str = "token",
    *,
    norm_constant: Optional[int] = None,
) -> Tensor:
    """Reduce masked token losses with token, sequence, or Dr.GRPO weighting."""
    mask = mask.float()
    if aggregation == "token":
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)
    lengths = mask.sum(dim=-1)
    valid_sequences = lengths > 0
    if aggregation == "dr_grpo":
        if (
            norm_constant is None
            or isinstance(norm_constant, bool)
            or not isinstance(norm_constant, int)
            or norm_constant <= 0
        ):
            raise ValueError(
                "norm_constant must be a positive integer when aggregation='dr_grpo'"
            )
        denom = valid_sequences.sum().clamp(min=1).to(loss.dtype) * float(norm_constant)
        return (loss * mask).sum() / denom
    per_sequence = (loss * mask).sum(dim=-1) / lengths.clamp(min=1.0)
    return (per_sequence * valid_sequences).sum() / valid_sequences.sum().clamp(min=1)
