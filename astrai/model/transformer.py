from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from astrai.config.model_config import ModelConfig
from astrai.model.components.decoder_block import DecoderBlock
from astrai.model.components.embedding import Embedding
from astrai.model.components.initialization import should_initialize
from astrai.model.components.norm import RMSNorm
from astrai.model.components.rope import RotaryEmbedding
from astrai.model.components.vision import DeepStack
from astrai.model.kv_cache import KVCache
from astrai.model.masking import (
    prepare_decoder_masks,
)


def init_module_weights(module: nn.Module):
    if should_initialize() and hasattr(module, "reset_parameters"):
        module.reset_parameters()


class TransformerModel(nn.Module):
    """The base model every head attaches to: embed → layers → final norm.

    Task wrappers (:class:`AutoRegressiveLM`, :class:`ValueModel`, …) hold
    it as ``self.model``, mirroring HF's ``LlamaForCausalLM.model``.  The
    checkpoint namespace splits accordingly: trunk weights live under
    ``model.*`` and each wrapper's head sits at the top level, so a policy
    checkpoint warm-starts any head by loading its ``model.*`` subset.  The
    forward returns the post-norm hidden states (plus MoE aux statistics);
    input validation stays on the wrappers, which own the calling contract.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        if not isinstance(config, ModelConfig):
            raise TypeError(
                f"TransformerModel requires ModelConfig, got {type(config).__name__}"
            )
        backbone = config.backbone
        self.config = backbone
        config = backbone
        attention = config.attention
        self.layer_types = tuple(
            attention.type_for_layer(layer_id)
            for layer_id in range(config.num_hidden_layers)
        )
        rope_dims = {}
        if "gqa" in self.layer_types:
            rope_dims["gqa"] = (
                attention.gqa.rotary_dim
                or attention.gqa.head_dim
                or config.hidden_size // attention.num_heads
            )
        if "mla" in self.layer_types:
            rope_dims["mla"] = attention.mla.qk_rope_head_dim
        rope_base = config.rope_theta if config.rope_theta is not None else 10000
        self.rotary_embeddings = nn.ModuleDict(
            {
                kind: RotaryEmbedding(
                    dim,
                    config.max_position_embeddings,
                    rope_base,
                    rope_scaling=config.rope_scaling,
                    mrope_section=config.mrope_section,
                    mrope_interleaved=config.mrope_interleaved,
                )
                for kind, dim in rope_dims.items()
            }
        )

        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            neftune_alpha=config.neftune_alpha,
        )

        self.layers = nn.ModuleList(
            [
                DecoderBlock(
                    config,
                    layer_id,
                    attention_type=self.layer_types[layer_id],
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )

        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_ids: Optional[Tensor],
        input_mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        position_ids: Optional[Tensor] = None,
        *,
        logits_positions: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        deepstack: Optional[List[Optional[Tensor]]] = None,
        is_causal: bool = True,
    ) -> Dict[str, Tensor]:
        if cu_seqlens is not None and input_mask is not None:
            raise ValueError("cu_seqlens cannot be combined with input_mask")
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("forward needs input_ids or inputs_embeds")
            if position_ids is None and input_ids.ndim == 2:
                position_ids = (
                    torch.arange(input_ids.size(1), device=input_ids.device)
                    .unsqueeze(0)
                    .expand(input_ids.size(0), -1)
                )
            x = self.embed_tokens(input_ids)
        else:
            # A multimodal front end has already scattered visual features into
            # the placeholder positions, so the token table is skipped.
            x = inputs_embeds
        rotary_by_type = {
            kind: embedding(x, position_ids)
            for kind, embedding in self.rotary_embeddings.items()
        }
        masks = prepare_decoder_masks(input_mask, self.layer_types, is_causal=is_causal)
        if deepstack is not None and len(deepstack) > len(self.layers):
            raise ValueError(
                f"{len(deepstack)} deep-stack levels for {len(self.layers)} layers"
            )

        aux_losses = []
        router_stats_list = []
        for index, (layer, kind) in enumerate(zip(self.layers, self.layer_types)):
            mask = masks[kind]
            layer_output = layer(
                x,
                rotary_by_type.get(kind),
                mask.tensor,
                kv_cache,
                mask.is_causal,
                cu_seqlens=cu_seqlens,
            )
            x = layer_output["hidden_states"]
            # Levels land on the decoder's first layers, so a tower shallower
            # than the decoder simply fuses into fewer of them.
            if deepstack is not None and index < len(deepstack):
                x = DeepStack.inject(x, deepstack[index])
            stats = layer_output.get("router_stats")
            if stats is not None:
                aux_losses.append(layer_output["aux_loss"])
                router_stats_list.append(stats)

        if logits_positions is not None:
            # RMSNorm is per-row, so gathering before it matches gathering after.
            hidden_states = self.norm(x[logits_positions])
        else:
            hidden_states = self.norm(x)

        output = {"hidden_states": hidden_states}
        if aux_losses:
            output["aux_loss"] = torch.stack(aux_losses).mean()
            output["router_stats"] = router_stats_list
        return output
