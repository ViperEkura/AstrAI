"""Multi-head Latent Attention (MLA) layer."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.backend import apply_rotary_emb
from astrai.extension.backend.mla import mla_absorb_step, mla_attention
from astrai.model.components.attention.common import (
    AttnFactory,
    scaled_dot_product_attention,
)
from astrai.model.components.linear import Linear
from astrai.model.components.norm import RMSNorm
from astrai.model.kv_cache import KVCache


def split_kv_b_projection(
    weight: Tensor,
    n_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> Tuple[Tensor, Tensor]:
    """Split ``kv_b_proj.weight`` into ``(w_uk [H, nope, lora], w_uv [H, v, lora])``."""
    per_head = qk_nope_head_dim + v_head_dim
    if weight.ndim != 2 or weight.size(0) != n_heads * per_head:
        raise ValueError(
            f"kv_b_proj weight must have shape [{n_heads * per_head}, lora], "
            f"got {tuple(weight.shape)}"
        )
    grouped = weight.reshape(n_heads, per_head, weight.size(1))
    return (
        grouped[:, :qk_nope_head_dim].contiguous(),
        grouped[:, qk_nope_head_dim:].contiguous(),
    )


@AttnFactory.register("mla")
class MLA(nn.Module):
    """Multi-head Latent Attention with optional low-rank query compression.

    ``forward`` and ``prefill`` run the materialized multi-head form, while
    ``decode_step`` runs the absorbed single-head latent form using ``W_UK`` on
    the query and ``W_UV`` on the attention output before ``o_proj``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = False,
        use_gated_attention: bool = False,
        layer_id: int = 0,
        n_layers: int = 1,
        v_head_dim: Optional[int] = None,
        q_lora_rank: Optional[int] = None,
        sliding_window: Optional[int] = None,
        **_,
    ):
        super().__init__()
        for name, value in (
            ("n_heads", n_heads),
            ("kv_lora_rank", kv_lora_rank),
            ("qk_nope_head_dim", qk_nope_head_dim),
            ("qk_rope_head_dim", qk_rope_head_dim),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"MLA requires a positive {name}, got {value!r}")
        if qk_rope_head_dim % 2:
            raise ValueError("qk_rope_head_dim must be even for RoPE")

        self.dim = dim
        self.n_heads = n_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim or self.head_dim
        if self.v_head_dim < 1:
            raise ValueError("MLA v_head_dim must be positive")
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.use_qk_norm = use_qk_norm
        self.use_gated_attention = use_gated_attention
        self.window = (
            None
            if not sliding_window or sliding_window <= 0
            else (sliding_window - 1, 0)
        )

        self.q_proj = None
        self.q_a_proj = None
        self.q_a_norm = None
        self.q_b_proj = None

        if q_lora_rank is not None:
            self.q_a_proj = Linear(dim, q_lora_rank)
            self.q_a_norm = RMSNorm(q_lora_rank, norm_eps)
            self.q_b_proj = Linear(q_lora_rank, n_heads * self.head_dim)
        else:
            self.q_proj = Linear(dim, n_heads * self.head_dim)

        self.kv_a_proj = Linear(dim, kv_lora_rank + qk_rope_head_dim)
        self.kv_norm = RMSNorm(kv_lora_rank, norm_eps)
        self.kv_b_proj = Linear(
            kv_lora_rank, n_heads * (qk_nope_head_dim + self.v_head_dim)
        )
        self.o_proj = Linear(
            n_heads * self.v_head_dim, dim, init_std=0.02 / (2 * n_layers) ** 0.5
        )

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, norm_eps)
            self.k_norm = RMSNorm(self.head_dim, norm_eps)
        if self.use_gated_attention:
            self.gate = Linear(dim, n_heads * self.v_head_dim)

    def _query(self, x: Tensor) -> Tensor:
        proj = (
            self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
            if self.q_a_proj is not None
            else self.q_proj(x)
        )
        return proj.reshape(*x.shape[:-1], self.n_heads, self.head_dim)

    def _compress(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        c_kv, k_rope = torch.split(
            self.kv_a_proj(x), (self.kv_lora_rank, self.qk_rope_head_dim), dim=-1
        )
        return self.kv_norm(c_kv), k_rope

    def _rotate_shared_key(self, k_rope: Tensor, rotary_emb: Tensor) -> Tensor:
        return apply_rotary_emb(k_rope[..., None, :], rotary_emb).squeeze(-2)

    def _gated(self, out: Tensor, x: Tensor) -> Tensor:
        return out * F.sigmoid(self.gate(x)) if self.use_gated_attention else out

    def _materialize(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        attn_mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        is_causal: bool = False,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        q_nope, q_rope = torch.split(
            self._query(x), (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        c_kv, k_rope = self._compress(x)
        q_rope = apply_rotary_emb(q_rope, rotary_emb)
        k_rope_rot = self._rotate_shared_key(k_rope, rotary_emb)

        expanded = self.kv_b_proj(c_kv).reshape(
            *x.shape[:-1],
            self.n_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        k_nope, v = torch.split(
            expanded, (self.qk_nope_head_dim, self.v_head_dim), dim=-1
        )
        k = torch.cat(
            (k_nope, k_rope_rot[..., None, :].expand(*k_nope.shape[:-1], -1)), dim=-1
        )
        q = torch.cat((q_nope, q_rope), dim=-1)
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if kv_cache is not None:
            out = scaled_dot_product_attention(
                q,
                k,
                v,
                kv_cache=kv_cache,
                layer_id=self.layer_id,
                mask=attn_mask,
                is_causal=is_causal,
                cu_seqlens=cu_seqlens,
                window=self.window,
            )
        else:
            out = mla_attention(
                q,
                k,
                v,
                is_causal=is_causal,
                scale=self.head_dim**-0.5,
                window=self.window,
                mask=attn_mask,
                cu_seqlens=None if cu_seqlens is None else cu_seqlens.tolist(),
            )
        out = self.o_proj(
            self._gated(out.reshape(*x.shape[:-1], self.n_heads * self.v_head_dim), x)
        )
        latent = torch.cat((c_kv, k_rope_rot), dim=-1).unsqueeze(-2)
        return out, latent

    def forward(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        attn_mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        is_causal: bool = False,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        if kv_cache is not None and self.v_head_dim != self.head_dim:
            raise NotImplementedError(
                "MLA paged latent cache is not wired into KVCache yet; "
                "call prefill()/decode_step() instead"
            )
        out, _ = self._materialize(
            x, rotary_emb, attn_mask, kv_cache, is_causal, cu_seqlens
        )
        return out

    def prefill(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Prompt pass returning ``(output, latent [B, S, 1, lora + rope])``."""
        if x.ndim != 3:
            raise ValueError("MLA prefill expects [batch, seq, hidden]")
        return self._materialize(x, rotary_emb, attn_mask, None, is_causal=True)

    def decode_step(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        past_latent: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Single-token absorbed decode against a single-head latent history."""
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("MLA decode_step expects exactly one token per sequence")
        if self.use_qk_norm:
            raise NotImplementedError(
                "MLA absorbed decode_step does not support use_qk_norm"
            )
        w_uk, w_uv = split_kv_b_projection(
            self.kv_b_proj.weight.detach(),
            self.n_heads,
            self.qk_nope_head_dim,
            self.v_head_dim,
        )
        q_nope, q_rope = torch.split(
            self._query(x), (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        c_kv, k_rope = self._compress(x)
        q_absorbed, latent = mla_absorb_step(
            q_nope[:, 0],
            w_uk,
            q_rope[:, 0],
            k_rope[:, 0],
            c_kv[:, 0],
            rotary_emb[:, 0],
        )
        if past_latent is not None:
            if past_latent.size(-1) != latent.size(-1):
                raise ValueError(
                    f"latent history width {past_latent.size(-1)} does not match "
                    f"this layer's {latent.size(-1)}"
                )
            latent = torch.cat((past_latent.to(latent.dtype), latent), dim=1)
        out = mla_attention(
            q_absorbed.unsqueeze(1),
            latent,
            latent[..., : self.kv_lora_rank],
            scale=self.head_dim**-0.5,
            window=self.window,
            mask=attn_mask,
        )
        values = torch.einsum("bshk,hvk->bshv", out.float(), w_uv.float()).to(out.dtype)
        out = self.o_proj(self._gated(values.reshape(x.shape[0], 1, -1), x))
        return out, latent


__all__ = ["MLA", "split_kv_b_projection"]
