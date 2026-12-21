"""Grouped-Query Attention (GQA) layer."""

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from astrai.config.model_config import TransformerConfig
from astrai.extension.rotary import apply_rotary_emb
from astrai.model.components.attention.common import (
    AttnFactory,
    BaseAttention,
    scaled_dot_product_attention,
)
from astrai.model.components.linear import Linear
from astrai.model.components.norm import RMSNorm
from astrai.model.kv_cache import KVCache


@AttnFactory.register("gqa")
class GQA(BaseAttention):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        use_qk_norm: bool,
        norm_eps: float,
        use_gated_attention: bool,
        layer_id: int,
        n_layers: int = 1,
        head_dim: Optional[int] = None,
        rotary_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        assert (head_dim or dim // n_heads) > 0
        assert n_heads % n_kv_heads == 0

        self.head_dim = head_dim or dim // n_heads
        self.rotary_dim = rotary_dim or self.head_dim
        if self.rotary_dim > self.head_dim or self.rotary_dim % 2:
            raise ValueError("rotary_dim must be even and no larger than head_dim")
        self.layer_id = layer_id
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.use_qk_norm = use_qk_norm
        self.use_gated_attention = use_gated_attention

        self.q_proj = Linear(dim, n_heads * self.head_dim)
        self.k_proj = Linear(dim, n_kv_heads * self.head_dim)
        self.v_proj = Linear(dim, n_kv_heads * self.head_dim)
        self.o_proj = Linear(
            n_heads * self.head_dim, dim, init_std=0.02 / (2 * n_layers) ** 0.5
        )

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, norm_eps)
            self.k_norm = RMSNorm(self.head_dim, norm_eps)

        if self.use_gated_attention:
            self.gate = Linear(dim, n_heads * self.head_dim)

    @classmethod
    def rotary_dim(cls, config: TransformerConfig) -> Optional[int]:
        attention = config.attention
        return (
            attention.gqa.rotary_dim
            or attention.gqa.head_dim
            or config.hidden_size // attention.num_heads
        )

    @classmethod
    def from_config(cls, config: TransformerConfig, layer_id: int) -> "GQA":
        attention = config.attention
        return cls(
            dim=config.hidden_size,
            n_heads=attention.num_heads,
            n_kv_heads=attention.num_kv_heads,
            use_qk_norm=attention.qk_norm,
            norm_eps=config.rms_norm_eps,
            use_gated_attention=attention.output_gate,
            layer_id=layer_id,
            n_layers=config.num_hidden_layers,
            head_dim=attention.gqa.head_dim,
            rotary_dim=attention.gqa.rotary_dim,
        )

    def _split_heads(self, x: Tensor, n_heads) -> Tensor:
        return x.reshape(*x.shape[:-1], n_heads, self.head_dim)

    def forward(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        attn_mask: Tensor = None,
        kv_cache: Optional[KVCache] = None,
        is_causal: bool = False,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        q = self._split_heads(self.q_proj(x), self.n_heads)
        k = self._split_heads(self.k_proj(x), self.n_kv_heads)
        v = self._split_heads(self.v_proj(x), self.n_kv_heads)

        # Match the HuggingFace convention (Qwen2/Gemma): normalize Q/K before RoPE.
        # RMSNorm's per-channel gain does not commute with the rotation, so the order changes numerics.
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if self.rotary_dim < self.head_dim:
            q_rot = apply_rotary_emb(q[..., : self.rotary_dim], rotary_emb)
            k_rot = apply_rotary_emb(k[..., : self.rotary_dim], rotary_emb)
            q = torch.cat((q_rot, q[..., self.rotary_dim :]), dim=-1)
            k = torch.cat((k_rot, k[..., self.rotary_dim :]), dim=-1)
        else:
            q = apply_rotary_emb(q, rotary_emb)
            k = apply_rotary_emb(k, rotary_emb)

        sdqa_out = scaled_dot_product_attention(
            q,
            k,
            v,
            kv_cache=kv_cache,
            layer_id=self.layer_id,
            mask=attn_mask,
            is_causal=is_causal,
            cu_seqlens=cu_seqlens,
        )
        sdqa_out = sdqa_out.reshape(*x.shape[:-1], self.n_heads * self.head_dim)

        if self.use_gated_attention:
            sdqa_out = sdqa_out * F.sigmoid(self.gate(x))

        out = self.o_proj(sdqa_out)
        return out


__all__ = ["GQA"]
