"""Mask contracts for full and recurrent decoder attention."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor


@dataclass(frozen=True)
class LayerAttentionMask:
    tensor: Optional[Tensor]
    is_causal: bool


def process_attention_mask(
    input_mask: Optional[Tensor],
    *,
    causal: bool = False,
) -> Optional[Tensor]:
    """Expand masks, optionally adding causality to a 2-D key-padding mask.

    Explicit 3-D/4-D masks already define which query/key pairs may attend.
    """
    if input_mask is None:
        return None
    if input_mask.dim() == 2:
        mask = input_mask[:, None, None, :]
        if causal:
            seq_len = input_mask.size(-1)
            causal_mask = torch.ones(
                seq_len, seq_len, dtype=torch.bool, device=input_mask.device
            ).tril()
            if input_mask.dtype == torch.bool or not input_mask.is_floating_point():
                mask = mask & causal_mask
            else:
                # Preserve additive attention biases on allowed keys.
                mask = mask.expand(-1, 1, seq_len, -1).masked_fill(
                    ~causal_mask, float("-inf")
                )
        return mask
    if input_mask.dim() == 3:
        return input_mask[:, None, :, :]
    return input_mask


def prepare_decoder_masks(
    input_mask: Optional[Tensor],
    layer_types: Tuple[str, ...],
    *,
    is_causal: bool = True,
) -> Dict[str, LayerAttentionMask]:
    """Prepare one mask per attention type, shared by all matching layers."""
    kinds = set(layer_types)
    result: Dict[str, LayerAttentionMask] = {}
    full_attention = kinds & {"gqa", "mla"}
    if full_attention:
        # Keep a 2-D padding mask on its key axis. The attention backend applies
        # causality using each request's query position, including cached chunks.
        key_padding = input_mask is not None and input_mask.ndim == 2
        full = LayerAttentionMask(
            process_attention_mask(input_mask),
            is_causal=is_causal and (input_mask is None or key_padding),
        )
        for kind in full_attention:
            result[kind] = full
    if "gdn" in kinds:
        if not is_causal:
            raise ValueError(
                "Gated DeltaNet is causal-only and does not support bidirectional encoding"
            )
        if input_mask is not None:
            if input_mask.ndim != 2:
                raise ValueError(
                    "Gated DeltaNet states must reset at document boundaries; pass "
                    "cu_seqlens for packed documents instead of a dense mask"
                )
            if input_mask.dtype != torch.bool:
                raise ValueError("GDN requires a boolean 2D right-padding mask")
        result["gdn"] = LayerAttentionMask(input_mask, is_causal=True)
    return result


def is_packed(position_ids: Tensor) -> bool:
    """Whether rows pack multiple documents (positions reset mid-row)."""
    return bool((position_ids[:, 1:] <= position_ids[:, :-1]).any())


def make_doc_boundary_mask(position_ids: Tensor) -> Tensor:
    S = position_ids.size(1)
    device = position_ids.device
    boundaries = position_ids[:, 1:] <= position_ids[:, :-1]
    doc_ids = torch.cat(
        [
            torch.zeros(position_ids.size(0), 1, dtype=torch.long, device=device),
            boundaries.long().cumsum(dim=1),
        ],
        dim=1,
    )
    same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool, device=device))
    return (same_doc & causal).unsqueeze(1)


def make_cu_seqlens(position_ids: Tensor) -> Tensor:
    """Build int32 cumulative document offsets across a [B, S] packed batch."""
    B, S = position_ids.shape
    device = position_ids.device
    starts = torch.zeros((B, S), dtype=torch.bool, device=device)
    starts[:, 0] = True
    if S > 1:
        starts[:, 1:] = position_ids[:, 1:] <= position_ids[:, :-1]
    doc_starts = torch.nonzero(starts.reshape(-1), as_tuple=False).squeeze(-1)
    end = torch.tensor([B * S], dtype=doc_starts.dtype, device=device)
    return torch.cat([doc_starts, end]).to(torch.int32).contiguous()
