"""Bidirectional embedding encoder composing TransformerModel with a pooling head."""

from typing import Callable, Dict, Optional, Tuple

import torch
from torch import Tensor

from astrai.config.model_config import ModelConfig
from astrai.model.architectures.transformer import TransformerModel, init_module_weights
from astrai.model.automodel import AutoModel, ModelFactory

PoolerFn = Callable[[Tensor, Optional[Tensor]], Tensor]


def _pool_cls(hidden_states: Tensor, input_mask: Optional[Tensor]) -> Tensor:
    return hidden_states[:, 0]


def _pool_last(hidden_states: Tensor, input_mask: Optional[Tensor]) -> Tensor:
    if input_mask is not None:
        lengths = input_mask.sum(dim=1) - 1
        return hidden_states[
            torch.arange(hidden_states.size(0), device=hidden_states.device), lengths
        ]
    return hidden_states[:, -1]


def _pool_mean(hidden_states: Tensor, input_mask: Optional[Tensor]) -> Tensor:
    if input_mask is not None:
        mask = input_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return hidden_states.mean(dim=1)


_POOLERS: Dict[str, PoolerFn] = {
    "cls": _pool_cls,
    "last": _pool_last,
    "mean": _pool_mean,
}


@ModelFactory.register("embedding")
class EmbeddingEncoder(AutoModel):
    """Bidirectional encoder sharing the standard ``model.*`` TransformerModel trunk."""

    ignored_checkpoint_prefixes: Tuple[str, ...] = ("lm_head.",)

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.model = TransformerModel(config)
        emb = config.embedding
        pooling_type = (emb.pooling_type if emb is not None else None) or "mean"
        if pooling_type not in _POOLERS:
            raise ValueError(
                f"Unsupported pooling_type {pooling_type!r}; "
                f"expected one of {sorted(_POOLERS)}"
            )
        self.pooling_type = pooling_type
        self.normalize_embeddings = (
            emb.normalize_embeddings if emb is not None else None
        ) or False
        self.apply(init_module_weights)

    def forward(
        self,
        input_ids: Tensor,
        input_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("encoder input_ids must be [batch, seq_len]")
        hidden_states = self.model(
            input_ids,
            input_mask=input_mask,
            position_ids=position_ids,
            is_causal=False,
        )["hidden_states"]

        pooled = _POOLERS[self.pooling_type](hidden_states, input_mask)

        if self.normalize_embeddings:
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)

        return pooled
