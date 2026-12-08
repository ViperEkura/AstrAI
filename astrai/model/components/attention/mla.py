"""Multi-head Latent Attention (MLA) layer and weight-absorption algebra."""

from typing import Optional, Sequence, Tuple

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
from astrai.model.components.initialization import should_initialize
from astrai.model.components.linear import Linear
from astrai.model.components.norm import RMSNorm
from astrai.model.kv_cache import KVCache


def split_kv_b_projection(
    weight: Tensor,
    n_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> Tuple[Tensor, Tensor]:
    """Split ``kv_b_proj`` into the key-up and value-up halves per head.

    The checkpoint stores one ``[n_heads * (qk_nope_head_dim + v_head_dim),
    kv_lora_rank]`` matrix whose rows are grouped by head, key rows first. The
    two halves are what absorption needs, so the split is done once at load time
    and the fused weight is never queried again.

    Returns:
        ``(w_uk [H, qk_nope, lora], w_uv [H, v, lora])``.
    """
    if weight.ndim != 2:
        raise ValueError("kv_b_proj weight must be 2D")
    per_head = qk_nope_head_dim + v_head_dim
    if weight.size(0) != n_heads * per_head:
        raise ValueError(
            f"kv_b_proj weight has {weight.size(0)} rows, expected "
            f"{n_heads} * ({qk_nope_head_dim} + {v_head_dim})"
        )
    grouped = weight.reshape(n_heads, per_head, weight.size(1))
    return (
        grouped[:, :qk_nope_head_dim].contiguous(),
        grouped[:, qk_nope_head_dim:].contiguous(),
    )


def absorb_query(q_nope: Tensor, w_uk: Tensor, scale: float = 1.0) -> Tensor:
    """Fold ``W_UK`` into the non-rotary query so scores need no expansion.

    ``q_nope @ W_UK`` is the identity ``q_nope · (c_kv @ W_UK^T) == (q_nope @
    W_UK) · c_kv``: the same score computed against the latent instead of
    against a reconstructed key. ``scale`` pre-applies the attention scale so the
    absorbed path keeps the materialized path's numerics.

    Args:
        q_nope: ``[batch, seq, heads, qk_nope_head_dim]``.
        w_uk: ``[heads, qk_nope_head_dim, kv_lora_rank]``.

    Returns:
        ``[batch, seq, heads, kv_lora_rank]`` in ``q_nope``'s dtype.
    """
    if q_nope.size(-1) != w_uk.size(-2) or q_nope.size(-2) != w_uk.size(0):
        raise ValueError(
            "absorbed query needs matching head count and qk_nope_head_dim, got "
            f"q_nope {tuple(q_nope.shape)} and w_uk {tuple(w_uk.shape)}"
        )
    projected = torch.einsum("bshd,hdk->bshk", q_nope.float(), w_uk.float())
    return (projected * scale).to(q_nope.dtype)


def fold_output_projection(
    o_proj_weight: Tensor,
    w_uv: Tensor,
    v_head_dim: int,
) -> Tensor:
    """Fold ``W_UV`` into ``o_proj`` so latent values need no un-absorption.

    ``o_proj @ blockdiag(W_UV^T)`` maps the concatenated latent value heads
    straight to the model width, so the decode path multiplies the attention
    output once instead of paying a per-head value expansion first. The folded
    weight has ``heads * kv_lora_rank`` input features; the module keeps the
    original for materialized forwards, so both forms stay available.

    Args:
        o_proj_weight: ``[dim, heads * v_head_dim]``.
        w_uv: ``[heads, v_head_dim, kv_lora_rank]``.

    Returns:
        ``[dim, heads * kv_lora_rank]``.
    """
    heads, v_dim, lora = w_uv.shape
    if v_dim != v_head_dim or o_proj_weight.size(1) != heads * v_head_dim:
        raise ValueError(
            "folded projection needs o_proj in-features heads * v_head_dim, got "
            f"{tuple(o_proj_weight.shape)} and w_uv {tuple(w_uv.shape)}"
        )
    folded = torch.zeros(
        o_proj_weight.size(0),
        heads * lora,
        dtype=o_proj_weight.dtype,
        device=o_proj_weight.device,
    )
    view = folded.reshape(o_proj_weight.size(0), heads, lora)
    for head in range(heads):
        rows = o_proj_weight[:, head * v_dim : (head + 1) * v_dim]
        view[:, head, :] = rows @ w_uv[head].to(o_proj_weight.dtype)
    return folded


def latent_attention(
    q_absorbed: Tensor,
    kv_latent: Tensor,
    *,
    kv_lora_rank: int,
    is_causal: bool = False,
    scale: Optional[float] = None,
    window: Optional[Tuple[int, int]] = None,
    mask: Optional[Tensor] = None,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tensor:
    """Attention directly over a latent KV cache: ``V`` is the latent prefix.

    ``kv_latent`` is ``[batch, seq, heads, kv_lora_rank + qk_rope_head_dim]``,
    exactly what the cache stores. Keys use every dimension; values use the
    latent prefix, which is the same tensor the keys were built from. Nothing is
    reconstructed, so decode memory and bandwidth follow the latent width.

    Returns:
        ``[batch, seq, heads, kv_lora_rank]``, ready for the folded ``o_proj``.
    """
    if kv_latent.size(-1) <= kv_lora_rank:
        raise ValueError(
            "latent KV must carry kv_lora_rank elements plus a rope slice, got "
            f"{kv_latent.size(-1)} for rank {kv_lora_rank}"
        )
    if q_absorbed.size(-1) != kv_latent.size(-1):
        raise ValueError(
            "absorbed query must match the latent KV width, got "
            f"{q_absorbed.size(-1)} and {kv_latent.size(-1)}"
        )
    return mla_attention(
        q_absorbed,
        kv_latent,
        kv_latent[..., :kv_lora_rank],
        is_causal=is_causal,
        scale=scale,
        window=window,
        mask=mask,
        cu_seqlens=cu_seqlens,
    )


@AttnFactory.register("mla")
class MLA(nn.Module):
    """Multi-head Latent Attention with an optional low-rank query path.

    ``kv_b_proj`` is only ever used through :meth:`forward`, which rebuilds
    per-head keys and values for a dense pass. Inference uses the absorbed form
    instead: :meth:`prefill` and :meth:`decode_step` carry ``[c_kv | k_rope]`` as
    the cache and fold ``W_UK`` into the query and ``W_UV`` into ``o_proj``.
    Both forms are exact — the fold is an algebraic identity, not an
    approximation — and the latent cache is what makes decode cost
    ``kv_lora_rank + qk_rope_head_dim`` per token per layer instead of
    ``heads * (qk_nope + v)``. On DeepSeek-V3 shapes that is 1.1 KiB against
    80 KiB per token per layer.

    ``v_head_dim`` defaults to ``qk_nope + qk_rope`` so an architecture whose
    value width equals its key width needs no extra setting; DeepSeek-V2/V3 set
    it explicitly (a 128-wide value against a 192-wide key), and the two widths
    never have to agree because this path does not use the generic attention
    kernel.

    ``use_qk_norm`` normalizes Q and K per head after RoPE. Checkpoints that
    share one rotary key across heads (DeepSeek-V2/V3) do not use it, because the
    shared key has no per-head statistics to normalize; the flag is for the
    variants that rotate per head.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: Optional[int],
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
        self.n_kv_heads = n_kv_heads or n_heads
        if n_heads % self.n_kv_heads:
            raise ValueError("MLA query heads must divide by KV heads")
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim or self.head_dim
        if self.v_head_dim < 1:
            raise ValueError("MLA v_head_dim must be positive")
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.n_rep = n_heads // self.n_kv_heads
        self.use_qk_norm = use_qk_norm
        self.use_gated_attention = use_gated_attention
        self.window = (
            None
            if not sliding_window or sliding_window <= 0
            else (sliding_window - 1, 0)
        )

        if q_lora_rank:
            self.q_a_proj = Linear(dim, q_lora_rank, bias=False)
            self.q_a_norm = RMSNorm(q_lora_rank, norm_eps)
            self.q_b_proj = Linear(q_lora_rank, n_heads * self.head_dim, bias=False)
            self.q_proj = None
        else:
            self.q_a_proj = None
            self.q_a_norm = None
            self.q_b_proj = None
            self.q_proj = Linear(dim, n_heads * self.head_dim, bias=False)

        # One low-rank vector plus one shared rotary key per token, which is the
        # whole point: the rotary part must bypass the low-rank bottleneck.
        self.kv_a_proj = Linear(dim, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_norm = RMSNorm(kv_lora_rank, norm_eps)
        self.kv_b_proj = Linear(
            kv_lora_rank,
            n_heads * (qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = Linear(
            n_heads * self.v_head_dim,
            dim,
            bias=False,
            init_std=0.02 / (2 * n_layers) ** 0.5,
        )

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, norm_eps)
            self.k_norm = RMSNorm(self.head_dim, norm_eps)
        if self.use_gated_attention:
            self.gate = Linear(dim, n_heads * self.v_head_dim, bias=False)
        self._absorbed = None

    def _query(self, x: Tensor) -> Tensor:
        """Per-head query of width ``qk_nope + qk_rope``, low-rank when configured."""
        if self.q_proj is not None:
            projected = self.q_proj(x)
        else:
            projected = self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
        return projected.reshape(*x.shape[:-1], self.n_heads, self.head_dim)

    def _compress(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Normalized latent ``c_kv`` and the shared rotary key, both per token."""
        compressed = self.kv_a_proj(x)
        c_kv = compressed[..., : self.kv_lora_rank]
        k_rope = compressed[..., self.kv_lora_rank :]
        return self.kv_norm(c_kv), k_rope

    @staticmethod
    def _rotate_shared_key(k_rope: Tensor, rotary_emb: Tensor) -> Tensor:
        """Rotate the one rotary key of each token.

        It carries no head axis of its own, so a temporary one keeps the shared
        rotation operator's ``[batch, seq, heads, dim]`` broadcast intact. The
        rotation happens once per token, never once per head.
        """
        return apply_rotary_emb(k_rope.unsqueeze(-2), rotary_emb).squeeze(-2)

    def _absorption_key(self):
        weight = self.kv_b_proj.weight
        out_weight = self.o_proj.weight
        return (
            weight.data_ptr(),
            out_weight.data_ptr(),
            weight._version,
            out_weight._version,
            weight.device,
            weight.dtype,
        )

    def _absorption(self):
        """Absorbed weights, rebuilt whenever the parameters move."""
        key = self._absorption_key()
        if self._absorbed is None or self._absorbed[0] != key:
            w_uk, w_uv = split_kv_b_projection(
                self.kv_b_proj.weight.detach(),
                self.n_heads,
                self.qk_nope_head_dim,
                self.v_head_dim,
            )
            folded = fold_output_projection(
                self.o_proj.weight.detach(), w_uv, self.v_head_dim
            )
            self._absorbed = (key, w_uk, w_uv, folded)
        return self._absorbed[1:]

    def _gated(self, out: Tensor, x: Tensor) -> Tensor:
        return out * F.sigmoid(self.gate(x)) if self.use_gated_attention else out

    def forward(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        attn_mask: Tensor = None,
        kv_cache: Optional[KVCache] = None,
        is_causal: bool = False,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        if kv_cache is not None and self.v_head_dim != self.head_dim:
            raise NotImplementedError(
                "the paged cache stores one width for K and V, but this layer has "
                f"v_head_dim={self.v_head_dim} against head_dim={self.head_dim}; "
                "call prefill()/decode_step() for the absorbed latent path"
            )
        q = self._query(x)
        q_nope, q_rope = torch.split(
            q, (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        c_kv, k_rope = self._compress(x)
        q_rope = apply_rotary_emb(q_rope, rotary_emb)
        # The rotary key is shared by every head, so it rotates once and expands
        # afterwards: the rotation is per token, not per head.
        k_rope = self._rotate_shared_key(k_rope, rotary_emb)[..., None, :]
        expanded = self.kv_b_proj(c_kv).reshape(
            *x.shape[:-1],
            self.n_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        k_nope, v = torch.split(
            expanded, (self.qk_nope_head_dim, self.v_head_dim), dim=-1
        )
        k = torch.cat(
            (k_nope, k_rope.expand(*k_nope.shape[:-1], self.qk_rope_head_dim)), dim=-1
        )
        q = torch.cat((q_nope, q_rope), dim=-1)
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if kv_cache is not None:
            # Degenerate MLA (value width == key width) can use the token-indexed
            # cache and therefore the paged kernels.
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
        out = out.reshape(*x.shape[:-1], self.n_heads * self.v_head_dim)
        return self.o_proj(self._gated(out, x))

    def prefill(self, x: Tensor, rotary_emb: Tensor, attn_mask: Tensor = None):
        """Prompt pass. Returns ``(output, latent [batch, seq, 1, lora + rope])``."""
        if x.ndim != 3:
            raise ValueError("MLA prefill expects [batch, seq, hidden]")
        out = self.forward(x, rotary_emb, attn_mask, is_causal=True)
        c_kv, k_rope = self._compress(x)
        latent = torch.cat((c_kv, self._rotate_shared_key(k_rope, rotary_emb)), dim=-1)
        return out, latent.unsqueeze(-2)

    def decode_step(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        past_latent: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ):
        """One token per sequence against a latent history.

        Args:
            x: ``[batch, 1, hidden]``.
            past_latent: ``[batch, past, 1, kv_lora_rank + qk_rope_head_dim]``, or
                ``None`` to start from this token alone.

        Returns:
            ``(output [batch, 1, hidden], latent [batch, past + 1, 1, width])``.
        """
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("MLA decode_step expects exactly one token per sequence")
        if self.use_qk_norm:
            raise NotImplementedError(
                "MLA absorbed decode_step does not support use_qk_norm"
            )
        w_uk, w_uv, folded = self._absorption()
        q = self._query(x)
        q_nope, q_rope = torch.split(
            q, (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        c_kv, k_rope = self._compress(x)
        # Absorb, rotate both slices and assemble the latent row in one operator
        # call; the sequence axis is gone, so the tensors are the operator's
        # [B, H, D] form rather than the [B, 1, H, D] decoder layout.
        q_absorbed, latent = mla_absorb_step(
            q_nope[:, 0],
            w_uk,
            q_rope[:, 0],
            k_rope[:, 0],
            c_kv[:, 0],
            rotary_emb[:, 0],
        )
        q_absorbed = q_absorbed.unsqueeze(1)
        if past_latent is not None:
            if past_latent.size(-1) != latent.size(-1):
                raise ValueError(
                    f"latent history width {past_latent.size(-1)} does not match "
                    f"this layer's {latent.size(-1)}"
                )
            latent = torch.cat((past_latent.to(latent.dtype), latent), dim=1)
        # A single query sees the history up to the configured sliding window.
        out = latent_attention(
            q_absorbed,
            latent,
            kv_lora_rank=self.kv_lora_rank,
            scale=self.head_dim**-0.5,
            window=self.window,
            mask=attn_mask,
        )
        flat = out.reshape(x.shape[0], 1, -1)
        if self.use_gated_attention:
            # The gate scales value-space channels, so it must run before the
            # output projection: un-absorb this token's values instead of folding.
            values = torch.einsum("bshk,hvk->bshv", out.float(), w_uv.float()).to(
                out.dtype
            )
            out = self.o_proj(self._gated(values.reshape(x.shape[0], 1, -1), x))
        else:
            out = F.linear(flat, folded)
        return out, latent


__all__ = [
    "MLA",
    "absorb_query",
    "fold_output_projection",
    "latent_attention",
    "split_kv_b_projection",
]
