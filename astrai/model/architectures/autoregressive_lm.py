"""Autoregressive LM: the shared base model plus a vocab head."""

from typing import Any, Dict, Mapping, Optional

import torch
from torch import Tensor

from astrai.config.model_config import ModelConfig
from astrai.model.architectures.transformer import TransformerModel, init_module_weights
from astrai.model.automodel import AutoModel, ModelFactory
from astrai.model.kv_cache import KVCache
from astrai.model.layers.linear import LinearCrossEntropyHead
from astrai.model.layers.vision import (
    DeepStack,
    Projector,
    VisionTower,
    mrope_positions,
    scatter_visual_embeddings,
)


@ModelFactory.register("autoregressive_lm")
class AutoRegressiveLM(AutoModel):
    """Autoregressive language model with paged KV cache.

    A ``vision`` block turns the same class into a multimodal decoder: the tower
    encodes pixels, the projector lands them on the decoder width, and the image
    placeholders in ``input_ids`` are replaced by those embeddings. Positions
    come from :func:`mrope_positions` when the config declares ``mrope_section``,
    because a text RoPE cannot tell two patches of the same image apart.
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        backbone = config.backbone
        self.model = TransformerModel(config)
        self.lm_head = LinearCrossEntropyHead(backbone.hidden_size, backbone.vocab_size)

        if backbone.vision is not None:
            self.vision_tower = VisionTower(backbone.vision)
            merged_width = (
                backbone.vision.hidden_size * backbone.vision.spatial_merge_size**2
            )
            self.projector = Projector(
                merged_width, backbone.hidden_size, backbone.vision.activation
            )
            levels = backbone.vision.deepstack_layers or []
            self.deep_stack = (
                DeepStack(
                    len(levels),
                    merged_width,
                    backbone.hidden_size,
                    backbone.vision.norm_eps,
                )
                if levels
                else None
            )
            if len(levels) > backbone.num_hidden_layers:
                raise ValueError(
                    f"{len(levels)} deep-stack levels for "
                    f"{backbone.num_hidden_layers} decoder layers"
                )
        else:
            self.vision_tower = None
            self.projector = None
            self.deep_stack = None

        if (
            self.config.lm.tie_word_embeddings if self.config.lm is not None else None
        ) is True:
            self.lm_head.weight = self.model.embed_tokens.weight

        self.apply(init_module_weights)

    def load_state_dict(self, state_dict: Mapping[str, Any], strict=True, assign=False):
        lm_head_key = "lm_head.weight"
        embed_key = "model.embed_tokens.weight"

        state_dict = dict(state_dict)

        if (
            self.config.lm.tie_word_embeddings if self.config.lm is not None else None
        ) is True:
            # same tensor for embed and lm_head
            if embed_key in state_dict:
                state_dict[lm_head_key] = state_dict[embed_key]

        return super().load_state_dict(state_dict, strict, assign)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        state_dict = super().state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )

        if (
            self.config.lm.tie_word_embeddings if self.config.lm is not None else None
        ) is True:
            lm_head_key = prefix + "lm_head.weight"
            if lm_head_key in state_dict:
                del state_dict[lm_head_key]

        return state_dict

    def forward(
        self,
        input_ids: Optional[Tensor] = None,
        input_mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        position_ids: Optional[Tensor] = None,
        *,
        logits_positions: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
        skip_lm_head: bool = False,
        return_lm_head_weight: bool = False,
        inputs_embeds: Optional[Tensor] = None,
        deepstack: Optional[list] = None,
        pixel_values: Optional[Tensor] = None,
        grid_thw: Optional[Tensor] = None,
        image_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        if pixel_values is not None:
            if inputs_embeds is not None:
                raise ValueError(
                    "pass pixels or embeddings for the front end, not both"
                )
            if grid_thw is None:
                raise ValueError("pixel_values requires grid_thw")
            inputs_embeds, image_mask, levels = self._visual_front_end(
                input_ids, pixel_values, grid_thw, image_mask, deepstack
            )
            if position_ids is None and self.config.backbone.mrope_section:
                position_ids = mrope_positions(
                    grid_thw,
                    self.config.backbone.vision.spatial_merge_size,
                    image_mask,
                )
            if deepstack is None:
                deepstack = levels
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("forward needs input_ids or inputs_embeds")
            if kv_cache is None:
                if input_ids.ndim != 2:
                    raise ValueError("training input_ids must be [batch, seq_len]")
            elif input_ids.ndim != 1:
                raise ValueError("inference input_ids must be packed [tokens]")

        if return_lm_head_weight and not skip_lm_head:
            raise ValueError("return_lm_head_weight requires skip_lm_head")
        output = self.model(
            input_ids,
            input_mask=input_mask,
            kv_cache=kv_cache,
            position_ids=position_ids,
            logits_positions=logits_positions,
            cu_seqlens=cu_seqlens,
            inputs_embeds=inputs_embeds,
            deepstack=deepstack,
        )

        # skip_lm_head returns post-norm hidden states only, with logits
        # set to None: no-grad consumers compute per-token log-probs from
        # hidden @ lm_head.T in row chunks instead of materializing the
        # full [batch, seq, vocab] tensor (see trainer.strategy.get_logprobs).
        output["logits"] = (
            None if skip_lm_head else self.lm_head(output["hidden_states"])
        )
        if return_lm_head_weight:
            # A view keeps the head reachable from DDP's forward outputs when
            # a training strategy applies the projection outside this module.
            output["lm_head_weight"] = self.lm_head.weight.view_as(self.lm_head.weight)
            if self.lm_head.bias is not None:
                output["lm_head_bias"] = self.lm_head.bias.view_as(self.lm_head.bias)

        return output

    def _image_mask(
        self, input_ids: Optional[Tensor], image_mask: Optional[Tensor]
    ) -> Tensor:
        """Which placeholder positions take a visual embedding."""
        if image_mask is not None:
            if image_mask.dtype != torch.bool:
                raise ValueError("image_mask must be boolean")
            return image_mask
        if input_ids is None:
            raise ValueError(
                "pixels need input_ids with image placeholders, or an explicit "
                "image_mask"
            )
        if self.config.backbone.image_token_id is None:
            raise ValueError(
                "the config has no image_token_id; pass image_mask explicitly"
            )
        return input_ids == self.config.backbone.image_token_id

    def _visual_front_end(
        self,
        input_ids: Optional[Tensor],
        pixel_values: Tensor,
        grid_thw: Tensor,
        image_mask: Optional[Tensor],
        deepstack: Optional[list],
    ):
        """Turn pixels into decoder inputs: embeddings, mask and deep-stack levels."""
        if self.vision_tower is None:
            raise ValueError("this model has no vision block in its config")
        mask = self._image_mask(input_ids, image_mask)
        if mask.ndim != 2:
            raise ValueError("image_mask must be [batch, seq]")
        merged, features = self.vision_tower(
            pixel_values,
            grid_thw,
            deep_stack=self.config.backbone.vision.deepstack_layers,
        )
        visual = self.projector(merged)
        if input_ids is None:
            embeds = visual.new_zeros(*mask.shape, self.config.backbone.hidden_size)
        else:
            embeds = self.model.embed_tokens(input_ids)
        inputs_embeds = scatter_visual_embeddings(embeds, mask, visual)
        levels = deepstack
        if levels is None and self.deep_stack is not None:
            # Level ``i`` is added at decoder layer ``i``; text positions stay
            # zero so the fused stream remains a residual correction.
            levels = [
                scatter_visual_embeddings(torch.zeros_like(inputs_embeds), mask, level)
                for level in self.deep_stack(features)
            ]
        return inputs_embeds, mask, levels
