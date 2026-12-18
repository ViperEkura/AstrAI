"""Contiguous transformer stage wrapper implementing AutoRegressiveLM's forward contract."""

from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import torch.nn as nn
from torch import Tensor
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)

from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.model.components.decoder_block import DecoderBlock
from astrai.trainer.strategy.ops import (
    _is_packed,
    make_cu_seqlens,
    make_doc_boundary_mask,
)


class StageForwardComplete(Exception):
    """Internal control-flow signal short-circuiting Strategy loss on non-last stages."""

    def __init__(self, output: Dict[str, Any]):
        super().__init__()
        self.output = output


class DecoderStage(nn.Module):
    """Own one contiguous layer slice while retaining AutoRegressiveLM's API and parameter names."""

    def __init__(
        self,
        lm: AutoRegressiveLM,
        boundaries: List[int],
        index: int,
        checkpoint_layers: int = 0,
    ):
        super().__init__()
        layers = lm.model.layers
        if (
            not boundaries
            or boundaries[0] != 0
            or boundaries[-1] != len(layers)
            or any(a >= b for a, b in zip(boundaries, boundaries[1:]))
            or not 0 <= index < len(boundaries) - 1
        ):
            raise ValueError("pipeline boundaries must partition all decoder layers")
        begin, end = boundaries[index : index + 2]
        if not 0 <= checkpoint_layers <= end - begin:
            raise ValueError("checkpoint count exceeds the layers on this stage")

        self.config = lm.config
        self.stage_index = index
        self.num_stages = len(boundaries) - 1
        self.is_first = begin == 0
        self.is_last = end == len(layers)
        self.tie_word_embeddings = bool(
            lm.config.lm.tie_word_embeddings if lm.config.lm is not None else False
        )

        self.total_moe_layers = sum(
            1
            for layer_id in range(len(layers))
            if DecoderBlock._resolve_ffn_type(lm.config, layer_id) == "moe"
        )
        self.local_moe_layers = sum(
            1
            for layer_id in range(begin, end)
            if DecoderBlock._resolve_ffn_type(lm.config, layer_id) == "moe"
        )
        self.moe_aux_scale = (
            self.local_moe_layers / self.total_moe_layers
            if self.total_moe_layers > 0
            else 0.0
        )

        self.model = lm.model
        self.model.layers = nn.Sequential(
            OrderedDict(
                (
                    str(i),
                    checkpoint_wrapper(layers[i])
                    if i < begin + checkpoint_layers
                    else layers[i],
                )
                for i in range(begin, end)
            )
        )
        self.model.layer_types = self.model.layer_types[begin:end]

        if not self.is_first:
            self.model.embed_tokens = nn.Identity()

        if self.is_last:
            self.lm_head = lm.lm_head
            if self.tie_word_embeddings and not self.is_first:
                self.lm_head.weight = nn.Parameter(self.lm_head.weight.detach().clone())
        else:
            self.model.norm = nn.Identity()

        self._active_inputs_embeds: Optional[Tensor] = None
        self._stop_after_stage: bool = False

    @property
    def tied_embedding_param(self) -> Optional[nn.Parameter]:
        if not self.tie_word_embeddings or self.num_stages == 1:
            return None
        if self.is_first:
            return self.model.embed_tokens.weight
        if self.is_last:
            return self.lm_head.weight
        return None

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        state = super().state_dict(
            *args, destination=destination, prefix=prefix, keep_vars=keep_vars
        )
        if self.tie_word_embeddings and self.is_last and not self.is_first:
            state.pop(prefix + "lm_head.weight", None)
        return state

    @contextmanager
    def pipeline_context(
        self,
        *,
        inputs_embeds: Optional[Tensor] = None,
        stop_after_stage: bool = False,
    ):
        """Scope incoming pipeline activation and early-exit signal to one forward call."""
        prev_embeds = self._active_inputs_embeds
        prev_stop = self._stop_after_stage
        self._active_inputs_embeds = inputs_embeds
        self._stop_after_stage = stop_after_stage
        try:
            yield
        finally:
            self._active_inputs_embeds = prev_embeds
            self._stop_after_stage = prev_stop

    def _supports_varlen(self) -> bool:
        layer_types = getattr(self.model, "layer_types", None)
        return layer_types is not None and "gdn" not in layer_types

    def forward_stage(
        self,
        inputs: Optional[Tensor] = None,
        *,
        input_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
    ) -> Dict[str, Any]:
        """Run local transformer layers and return raw stage outputs."""
        model_kwargs: Dict[str, Any] = {}
        if inputs_embeds is not None:
            model_kwargs["input_ids"] = None
            model_kwargs["inputs_embeds"] = inputs_embeds
        elif self.is_first:
            model_kwargs["input_ids"] = inputs
        else:
            model_kwargs["input_ids"] = None
            model_kwargs["inputs_embeds"] = inputs

        if position_ids is not None:
            if cu_seqlens is None and input_mask is None and _is_packed(position_ids):
                if self._supports_varlen():
                    cu_seqlens = make_cu_seqlens(position_ids)
                else:
                    input_mask = make_doc_boundary_mask(position_ids)
            model_kwargs["position_ids"] = position_ids
        if input_mask is not None:
            model_kwargs["input_mask"] = input_mask
        if cu_seqlens is not None:
            model_kwargs["cu_seqlens"] = cu_seqlens

        return self.model(**model_kwargs)

    def forward(
        self,
        input_ids: Optional[Tensor] = None,
        input_mask: Optional[Tensor] = None,
        kv_cache=None,
        position_ids: Optional[Tensor] = None,
        *,
        logits_positions: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
        skip_lm_head: bool = False,
        return_lm_head_weight: bool = False,
        inputs_embeds: Optional[Tensor] = None,
        **extra,
    ) -> Dict[str, Any]:
        """Drop-in AutoRegressiveLM forward interface used transparently by any Strategy."""
        effective_embeds = (
            self._active_inputs_embeds
            if self._active_inputs_embeds is not None
            else inputs_embeds
        )
        stage_out = self.forward_stage(
            input_ids,
            input_mask=input_mask,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
            inputs_embeds=effective_embeds,
        )
        if self._stop_after_stage:
            raise StageForwardComplete(stage_out)

        if not self.is_last:
            return stage_out

        # On the last stage, scale local MoE aux_loss by its share of total MoE layers
        # and emit the exact dict shape expected by AutoRegressiveLM callers / Strategies.
        out: Dict[str, Any] = {}
        if "aux_loss" in stage_out:
            out["aux_loss"] = stage_out["aux_loss"] * self.moe_aux_scale
        if "router_stats" in stage_out:
            out["router_stats"] = stage_out["router_stats"]

        hidden = stage_out["hidden_states"]
        if skip_lm_head:
            out["hidden_states"] = hidden
            if return_lm_head_weight:
                out["lm_head_weight"] = self.lm_head.weight
                if getattr(self.lm_head, "bias", None) is not None:
                    out["lm_head_bias"] = self.lm_head.bias
        else:
            out["logits"] = self.lm_head(hidden)
        return out
