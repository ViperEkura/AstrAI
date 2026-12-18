"""Bidirectional embedding encoder composing TransformerModel with a pooling head."""

from typing import Any, Mapping, Optional

import torch
from torch import Tensor

from astrai.config.model_config import ModelConfig
from astrai.model.automodel import AutoModel, ModelFactory
from astrai.model.transformer import TransformerModel, init_module_weights


@ModelFactory.register("embedding")
class EmbeddingEncoder(AutoModel):
    """Bidirectional encoder sharing the standard ``model.*`` TransformerModel trunk."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.model = TransformerModel(config)
        emb = config.embedding
        self.pooling_type = (emb.pooling_type if emb is not None else None) or "mean"
        self.normalize_embeddings = (
            emb.normalize_embeddings if emb is not None else None
        ) or False
        self.apply(init_module_weights)

    def load_state_dict(self, state_dict: Mapping[str, Any], strict=True, assign=False):
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("lm_head.")
        }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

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

        if self.pooling_type == "cls":
            pooled = hidden_states[:, 0]
        elif self.pooling_type == "last":
            if input_mask is not None:
                lengths = input_mask.sum(dim=1) - 1
                pooled = hidden_states[
                    torch.arange(input_ids.size(0), device=input_ids.device), lengths
                ]
            else:
                pooled = hidden_states[:, -1]
        else:
            if input_mask is not None:
                mask = input_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
                pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(
                    min=1.0
                )
            else:
                pooled = hidden_states.mean(dim=1)

        if self.normalize_embeddings:
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)

        return pooled
