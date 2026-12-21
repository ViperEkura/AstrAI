from typing import Optional, TypedDict

import torch.nn as nn
from torch import Tensor

from astrai.config.model_config import TransformerConfig
from astrai.model.components.attention import AttnFactory
from astrai.model.components.mlp import FFNFactory, RouterStats
from astrai.model.components.norm import RMSNorm
from astrai.model.kv_cache import KVCache


class DecoderOutput(TypedDict):
    hidden_states: Tensor
    aux_loss: Optional[Tensor]
    router_stats: Optional[RouterStats]


class DecoderBlock(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        layer_id: int,
        attention_type: Optional[str] = None,
    ):
        super().__init__()
        if not isinstance(config, TransformerConfig):
            raise TypeError(
                f"DecoderBlock requires TransformerConfig, got {type(config).__name__}"
            )
        attn_type = attention_type or config.attention.type_for_layer(layer_id)
        self.attention_type = attn_type
        attn_cls = AttnFactory.get_component_class(attn_type)
        self.attention = attn_cls.from_config(config, layer_id)
        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        ffn_type = config.ffn_type_for_layer(layer_id)
        ffn_cls = FFNFactory.get_component_class(ffn_type)
        self.mlp = ffn_cls.from_config(config, layer_id)

    def forward(
        self,
        x: Tensor,
        rotary_emb: Optional[Tensor],
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        is_causal: bool = False,
        cu_seqlens: Optional[Tensor] = None,
    ) -> DecoderOutput:
        attn_output = self.attention(
            self.input_norm(x),
            rotary_emb,
            attention_mask,
            kv_cache,
            is_causal,
            cu_seqlens=cu_seqlens,
        )
        x = attn_output + x
        normalized = self.post_attention_norm(x)
        mlp_output = self.mlp(normalized)
        x = mlp_output["hidden_states"] + x

        return {
            "hidden_states": x,
            "aux_loss": mlp_output["aux_loss"],
            "router_stats": mlp_output.get("router_stats"),
        }
