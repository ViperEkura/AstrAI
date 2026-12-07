"""Multi-head Latent Attention (MLA): the parameter surgery around the operator.

MLA keeps a single low-rank KV vector per token instead of a K and a V per head.
The layer projects the hidden state to

    c_kv = kv_norm(kv_a_proj(x))                  [kv_lora_rank]
    k_rope = qk_rope(kv_a_proj_with_mqa(x))       [qk_rope_head_dim]

and reconstructs the per-head keys and values on demand through ``kv_b_proj``.
Storing the reconstruction instead is what makes naive MLA decode cost ~70x the
latent cache on DeepSeek-V3 shapes (128 heads, 61 layers, ``nope=128``,
``rope=64``, ``v=128``, ``lora=512``): 80 KiB versus 1.1 KiB per token per layer.

Two paths therefore exist, and both are exact:

* **Materialized** (training and prefill with a known T): expand ``kv_b_proj``,
  rotate the rope slice, and attend with Q/K of ``qk_nope + qk_rope`` and V of
  ``v_head_dim``. No assumption ties the two widths together.
* **Absorbed** (decode): fold ``W_UK`` into the query and ``W_UV`` into the
  output projection, so attention runs directly on ``[c_kv | k_rope]`` with V
  equal to ``c_kv``. Output features never leave the latent space before the
  folded projection, so the fold costs nothing at runtime.

The attention call those two paths share is an extension operator, not code in
this module: :func:`astrai.extension.backend.mla.mla_attention` is where a
native MLA kernel plugs in. What lives here is the weight algebra that both
paths need, and the decode entry built from the folds. ``mla_attention`` is
re-exported so model code keeps one import for MLA.
"""

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor

from astrai.extension.backend.mla import mla_absorb_step, mla_attention

__all__ = [
    "absorb_query",
    "fold_output_projection",
    "latent_attention",
    "mla_absorb_step",
    "mla_attention",
    "split_kv_b_projection",
]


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
