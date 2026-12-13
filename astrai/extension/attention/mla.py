"""FlashMLA-aligned MLA training (varlen fwd/bwd) and inference (paged kvcache) operators.

Follows the same ownership split as GQA (``cuda.py``): Python only performs
lightweight backend capability routing and Torch reference fallbacks; all CUDA
tensor shape/stride/bounds/SMEM validation and output/scratch allocation live
in ``csrc/attention/mla.cpp`` and ``mla_*.cuh``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention.varlen import AuxRequest
from torch.nn.attention.varlen import varlen_attn as _torch_varlen_attn

from astrai.extension.attention.common import repeat_kv
from astrai.extension.attention.native import _causal_mask
from astrai.extension.attention.native import forward as _torch_dense_attention
from astrai.extension.runtime import (
    Backend,
    Dispatcher,
    is_available,
    needs_backward,
    require_op,
)

_mla_varlen_fwd_op = require_op("attention", "mla_varlen_fwd")
_mla_varlen_bwd_op = require_op("attention", "mla_varlen_bwd")
_mla_with_kvcache_op = require_op("attention", "mla_with_kvcache")

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_DIM_PAIRS = frozenset(((64, 64), (96, 64), (128, 64), (128, 128), (192, 128)))


def _positive_scale(scale: Optional[float]) -> bool:
    return scale is None or (math.isfinite(scale) and scale > 0.0)


def _safe_softmax_probs(scores: Tensor) -> Tuple[Tensor, Tensor]:
    """Compute ``(probs, lse)`` without leaking NaN gradients from all-masked rows."""
    lse = torch.logsumexp(scores, dim=-1)
    valid = torch.isfinite(lse)
    safe_lse = torch.where(valid, lse, 0.0)
    probs = torch.where(
        valid.unsqueeze(-1), torch.exp(scores - safe_lse.unsqueeze(-1)), 0.0
    )
    return probs, lse


def _validate_cu_seqlens(bounds: Sequence[int], total: int, name: str) -> None:
    if len(bounds) < 1 or bounds[0] != 0 or bounds[-1] != total:
        raise ValueError(f"{name} must start at 0 and end at {total}")
    if any(a > b for a, b in zip(bounds, bounds[1:])):
        raise ValueError(f"{name} must be non-decreasing")


# ---------------------------------------------------------------------------
# 1. Training & Dense Varlen Prefill (FlashAttnVarlenFunc)
# ---------------------------------------------------------------------------


class FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_seqlens_qo: Tensor,
        cu_seqlens_kv: Tensor,
        max_seqlen_qo: int,
        max_seqlen_kv: int,
        causal: bool = False,
        softmax_scale: Optional[float] = None,
        is_varlen: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        out, lse = _mla_varlen_fwd_op(
            q,
            k,
            v,
            cu_seqlens_qo,
            cu_seqlens_kv,
            int(max_seqlen_qo),
            int(max_seqlen_kv),
            bool(causal),
            None if softmax_scale is None else float(softmax_scale),
            bool(is_varlen),
        )
        ctx.mark_non_differentiable(lse)
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_qo, cu_seqlens_kv)
        ctx.max_seqlen_qo = int(max_seqlen_qo)
        ctx.max_seqlen_kv = int(max_seqlen_kv)
        ctx.causal = bool(causal)
        ctx.softmax_scale = None if softmax_scale is None else float(softmax_scale)
        ctx.is_varlen = bool(is_varlen)
        return out, lse

    @staticmethod
    def backward(
        ctx, do: Tensor, dlse: Optional[Tensor]
    ) -> Tuple[Optional[Tensor], ...]:
        del dlse
        q, k, v, out, lse, cu_qo, cu_kv = ctx.saved_tensors
        dq, dk, dv = _mla_varlen_bwd_op(
            do,
            q,
            k,
            v,
            out,
            lse,
            cu_qo,
            cu_kv,
            ctx.max_seqlen_qo,
            ctx.max_seqlen_kv,
            ctx.causal,
            ctx.softmax_scale,
            ctx.is_varlen,
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def _torch_varlen_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_qo: Tensor,
    cu_seqlens_kv: Tensor,
    max_seqlen_qo: int,
    max_seqlen_kv: int,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_varlen: bool = True,
) -> Tuple[Tensor, Tensor]:
    total_qo, num_qo_heads, head_dim_qk = q.shape
    num_kv_heads, head_dim_vo = k.shape[1], v.shape[2]
    scale = head_dim_qk ** (-0.5) if softmax_scale is None else float(softmax_scale)
    batch = int(cu_seqlens_qo.numel()) - 1
    if batch < 0 or cu_seqlens_kv.numel() != cu_seqlens_qo.numel():
        raise ValueError("cu_seqlens_qo and cu_seqlens_kv must share length >= 1")
    if total_qo == 0 or batch == 0:
        return (
            q.new_empty(total_qo, num_qo_heads, head_dim_vo),
            torch.empty(num_qo_heads, total_qo, device=q.device, dtype=torch.float32).T,
        )

    if is_varlen:
        qo_bounds, kv_bounds = cu_seqlens_qo.tolist(), cu_seqlens_kv.tolist()
        _validate_cu_seqlens(qo_bounds, total_qo, "cu_seqlens_qo")
        _validate_cu_seqlens(kv_bounds, k.shape[0], "cu_seqlens_kv")
    else:
        if total_qo % batch != 0 or k.shape[0] % batch != 0:
            raise ValueError(
                "fixed-length mode (is_varlen=False) requires token counts divisible by batch"
            )
        qo_bounds = [i * (total_qo // batch) for i in range(batch + 1)]
        kv_bounds = [i * (k.shape[0] // batch) for i in range(batch + 1)]

    q_lens = [b - a for a, b in zip(qo_bounds, qo_bounds[1:])]
    k_lens = [b - a for a, b in zip(kv_bounds, kv_bounds[1:])]
    if is_varlen and max(q_lens, default=0) > max_seqlen_qo:
        raise ValueError(
            f"max_seqlen_qo ({max_seqlen_qo}) is smaller than max segment ({max(q_lens)})"
        )
    if is_varlen and max(k_lens, default=0) > max_seqlen_kv:
        raise ValueError(
            f"max_seqlen_kv ({max_seqlen_kv}) is smaller than max segment ({max(k_lens)})"
        )

    if (
        q.is_cuda
        and q.dtype in _SUPPORTED_DTYPES
        and 0 < head_dim_qk <= 256
        and head_dim_qk % 8 == 0
        and head_dim_vo <= head_dim_qk
        and all(n > 0 for n in q_lens)
        and all(n > 0 for n in k_lens)
        and (not causal or all(ql <= kl for ql, kl in zip(q_lens, k_lens)))
    ):
        cu_q = (
            cu_seqlens_qo
            if is_varlen
            else torch.tensor(qo_bounds, device=q.device, dtype=torch.int32)
        )
        cu_k = (
            cu_seqlens_kv
            if is_varlen
            else torch.tensor(kv_bounds, device=q.device, dtype=torch.int32)
        )
        v_in = (
            F.pad(v.contiguous(), (0, head_dim_qk - head_dim_vo))
            if head_dim_vo < head_dim_qk
            else v.contiguous()
        )
        out, lse = _torch_varlen_attn(
            q.contiguous(),
            k.contiguous(),
            v_in,
            cu_q,
            cu_k,
            max(q_lens),
            max(k_lens),
            return_aux=AuxRequest(lse=True),
            scale=scale,
            window_size=(-1, 0) if causal else (-1, -1),
            enable_gqa=num_qo_heads != num_kv_heads,
        )
        return out[..., :head_dim_vo].contiguous(), lse.T

    n_rep = num_qo_heads // num_kv_heads
    out_pieces, lse_pieces = [], []
    for (qs, qe), (ks, ke) in zip(
        zip(qo_bounds, qo_bounds[1:]), zip(kv_bounds, kv_bounds[1:])
    ):
        ql, kl = qe - qs, ke - ks
        if ql == 0:
            continue
        qb = q[qs:qe].float().transpose(0, 1)
        kb = repeat_kv(k[ks:ke], n_rep).float().transpose(0, 1)
        vb = repeat_kv(v[ks:ke], n_rep).float().transpose(0, 1)
        scores = torch.matmul(qb, kb.transpose(-1, -2)) * scale
        if causal:
            scores = scores.masked_fill(~_causal_mask(ql, kl, q.device), float("-inf"))
        probs, lse_b = _safe_softmax_probs(scores)
        out_pieces.append(torch.matmul(probs, vb).transpose(0, 1).to(q.dtype))
        lse_pieces.append(lse_b)
    return torch.cat(out_pieces, dim=0), torch.cat(lse_pieces, dim=1).contiguous().T


def _cuda_varlen_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_qo: Tensor,
    cu_seqlens_kv: Tensor,
    max_seqlen_qo: int,
    max_seqlen_kv: int,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_varlen: bool = True,
) -> Tuple[Tensor, Tensor]:
    return FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        cu_seqlens_qo,
        cu_seqlens_kv,
        max_seqlen_qo,
        max_seqlen_kv,
        causal,
        softmax_scale,
        is_varlen,
    )


def _varlen_cuda_capable(
    q: Tensor,
    _k: Tensor,
    v: Tensor,
    *_args,
    softmax_scale: Optional[float] = None,
    **_kwargs,
) -> bool:
    return (
        q.is_cuda
        and is_available("attention")
        and q.dtype in _SUPPORTED_DTYPES
        and q.ndim == 3
        and v.ndim == 3
        and (q.size(2), v.size(2)) in SUPPORTED_DIM_PAIRS
        and _positive_scale(softmax_scale)
    )


mla_varlen_dispatcher = Dispatcher(
    "mla_varlen",
    (
        Backend("cuda", _cuda_varlen_func, _varlen_cuda_capable),
        Backend("torch", _torch_varlen_func),
    ),
    family="mla",
)


def flash_attn_varlen_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_qo: Tensor,
    cu_seqlens_kv: Tensor,
    max_seqlen_qo: int,
    max_seqlen_kv: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    deterministic: bool = False,
    is_varlen: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Dense MLA/MHA/GQA varlen forward and backward (FlashMLA interface)."""
    assert dropout_p == 0.0, "dropout is not supported, `dropout_p` must be 0.0"
    assert not deterministic, (
        "the `deterministic` flag is not supported: deterministic backward mode is "
        "not implemented and dq is not guaranteed to be bitwise reproducible"
    )
    args = (q, k, v, cu_seqlens_qo, cu_seqlens_kv, max_seqlen_qo, max_seqlen_kv)
    fn = mla_varlen_dispatcher.select(
        *args, softmax_scale=softmax_scale, causal=causal, is_varlen=is_varlen
    )
    return fn(*args, softmax_scale=softmax_scale, causal=causal, is_varlen=is_varlen)


def flash_attn_varlen_qkvpacked_func(
    qkv: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    head_dim_qk: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    deterministic: bool = False,
    is_varlen: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Dense MLA/MHA varlen attention with q/k/v packed along the last axis."""
    return flash_attn_varlen_func(
        qkv[:, :, :head_dim_qk],
        qkv[:, :, head_dim_qk : head_dim_qk * 2],
        qkv[:, :, head_dim_qk * 2 :],
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        deterministic=deterministic,
        is_varlen=is_varlen,
    )


def flash_attn_varlen_kvpacked_func(
    q: Tensor,
    kv: Tensor,
    cu_seqlens_qo: Tensor,
    cu_seqlens_kv: Tensor,
    max_seqlen_qo: int,
    max_seqlen_kv: int,
    head_dim_qk: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    deterministic: bool = False,
    is_varlen: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Dense MLA/MHA/GQA varlen attention with k/v packed along the last axis."""
    return flash_attn_varlen_func(
        q,
        kv[:, :, :head_dim_qk],
        kv[:, :, head_dim_qk:],
        cu_seqlens_qo,
        cu_seqlens_kv,
        max_seqlen_qo,
        max_seqlen_kv,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        deterministic=deterministic,
        is_varlen=is_varlen,
    )


# ---------------------------------------------------------------------------
# 2. Dense & Ragged BSHD MLA Attention (mla_attention)
# ---------------------------------------------------------------------------


def _torch_mla(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
    scale: Optional[float] = None,
    mask: Optional[Tensor] = None,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tensor:
    if cu_seqlens is None:
        return _torch_dense_attention(
            q, k, v, attn_mask=mask, is_causal=is_causal, scale=scale
        )
    offsets = [int(o) for o in cu_seqlens]
    pieces = [
        _torch_dense_attention(
            q[:, s:e], k[:, s:e], v[:, s:e], is_causal=is_causal, scale=scale
        )
        for s, e in zip(offsets, offsets[1:])
        if e > s
    ]
    return (
        torch.cat(pieces, dim=1) if pieces else q.new_zeros(*q.shape[:-1], v.size(-1))
    )


def _cuda_mla_capable(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
    scale: Optional[float] = None,
    mask: Optional[Tensor] = None,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> bool:
    del is_causal
    return (
        mask is None
        and q.is_cuda
        and is_available("attention")
        and q.dtype in _SUPPORTED_DTYPES
        and (q.size(-1), v.size(-1)) in SUPPORTED_DIM_PAIRS
        and (cu_seqlens is None or (q.size(0) == 1 and q.size(1) == k.size(1)))
        and _positive_scale(scale)
    )


def _cuda_mla(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
    scale: Optional[float] = None,
    mask: Optional[Tensor] = None,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tensor:
    del mask
    batch, q_len, q_heads, qk_dim = q.shape
    kv_len, kv_heads, v_dim = k.shape[1], k.shape[2], v.shape[3]
    if batch == 0 or q_len == 0:
        return q.new_empty(batch, q_len, q_heads, v_dim)
    if kv_len == 0:
        return q.new_zeros(batch, q_len, q_heads, v_dim)

    if cu_seqlens is not None:
        offsets = [int(o) for o in cu_seqlens]
        cu = torch.tensor(offsets, device=q.device, dtype=torch.int32)
        max_len = max((b - a for a, b in zip(offsets, offsets[1:])), default=0)
        q3 = q[0].contiguous() if q[0].stride(-1) != 1 else q[0]
        k3 = k[0].contiguous() if k[0].stride(-1) != 1 else k[0]
        v3 = v[0].contiguous() if v[0].stride(-1) != 1 else v[0]
        out3, _ = FlashAttnVarlenFunc.apply(
            q3, k3, v3, cu, cu, max_len, max_len, is_causal, scale, True
        )
        return out3.unsqueeze(0)

    q3 = q.contiguous().view(batch * q_len, q_heads, qk_dim)
    k3 = k.contiguous().view(batch * kv_len, kv_heads, qk_dim)
    v3 = v.contiguous().view(batch * kv_len, kv_heads, v_dim)
    cu_q = torch.arange(
        0, (batch + 1) * q_len, q_len, device=q.device, dtype=torch.int32
    )
    cu_k = torch.arange(
        0, (batch + 1) * kv_len, kv_len, device=q.device, dtype=torch.int32
    )
    out3, _ = FlashAttnVarlenFunc.apply(
        q3, k3, v3, cu_q, cu_k, q_len, kv_len, is_causal, scale, False
    )
    return out3.view(batch, q_len, q_heads, v_dim)


mla_dispatcher = Dispatcher(
    "mla_attention",
    (
        Backend("cuda", _cuda_mla, _cuda_mla_capable),
        Backend("torch", _torch_mla),
    ),
    family="mla",
)


def mla_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
    scale: Optional[float] = None,
    mask: Optional[Tensor] = None,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tensor:
    """Dense or ragged attention with independent Q/K and V head widths."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("MLA attention expects [batch, seq, heads, dim] tensors")
    if q.size(0) != k.size(0) or k.size(0) != v.size(0):
        raise ValueError("MLA attention expects a shared batch axis")
    if q.size(-1) != k.size(-1):
        raise ValueError(
            f"MLA query/key widths must match, got {q.size(-1)} and {k.size(-1)}"
        )
    if k.size(2) != v.size(2) or k.size(1) != v.size(1):
        raise ValueError("MLA key and value must share heads and sequence length")
    if q.size(2) <= 0 or k.size(2) <= 0 or q.size(2) % k.size(2):
        raise ValueError("MLA query heads must be a positive multiple of KV heads")
    if cu_seqlens is not None:
        if mask is not None:
            raise ValueError("ragged MLA attention does not accept an explicit mask")
        offsets = [int(o) for o in cu_seqlens]
        if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != q.size(1):
            raise ValueError("cu_seqlens must start at zero and end at the token count")
        if any(a > b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("cu_seqlens must be non-decreasing")
        cu_seqlens = offsets
    selected = mla_dispatcher.select(
        q, k, v, is_causal=is_causal, scale=scale, mask=mask, cu_seqlens=cu_seqlens
    )
    return selected(
        q, k, v, is_causal=is_causal, scale=scale, mask=mask, cu_seqlens=cu_seqlens
    )


# ---------------------------------------------------------------------------
# 3. Inference Paged Decode (FlashMLASchedMeta + flash_mla_with_kvcache)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class FlashMLASchedMeta:
    """Stores tile scheduler metadata for ``flash_mla_with_kvcache``."""

    @dataclasses.dataclass
    class Config:
        b: int
        s_q: int
        h_q: int
        page_block_size: int
        h_k: int
        causal: bool
        enable_batch_invariant: bool

    have_initialized: bool = False
    config: Optional[Config] = None
    tile_scheduler_metadata: Optional[Tensor] = None
    num_splits: Optional[Tensor] = None


def get_mla_metadata(*args, **kwargs) -> Tuple[FlashMLASchedMeta, None]:
    """Return an empty ``FlashMLASchedMeta`` lazily populated on first decode call."""
    del args, kwargs
    return FlashMLASchedMeta(), None


def _check_sched_meta(
    sched_meta: FlashMLASchedMeta,
    q: Tensor,
    k_cache: Tensor,
    causal: bool,
    enable_batch_invariant: bool,
) -> None:
    assert isinstance(sched_meta, FlashMLASchedMeta), (
        "tile_scheduler_metadata must be of type FlashMLASchedMeta"
    )
    current = FlashMLASchedMeta.Config(
        b=q.shape[0],
        s_q=q.shape[1],
        h_q=q.shape[2],
        page_block_size=k_cache.shape[1],
        h_k=k_cache.shape[2],
        causal=causal,
        enable_batch_invariant=enable_batch_invariant,
    )
    if not sched_meta.have_initialized:
        sched_meta.have_initialized = True
        sched_meta.config = current
        return
    cfg = sched_meta.config
    assert cfg is not None
    if cfg != current:
        for field in dataclasses.fields(cfg):
            if getattr(cfg, field.name) != getattr(current, field.name):
                raise AssertionError(
                    f"sched_meta.config.{field.name} mismatch. Input arguments are "
                    "inconsistent with sched_meta across invocations of flash_mla_with_kvcache."
                )


def _torch_kvcache(
    q: Tensor,
    k_cache: Tensor,
    block_table: Tensor,
    cache_seqlens: Tensor,
    head_dim_v: int,
    sched_meta: Optional[FlashMLASchedMeta],
    *,
    softmax_scale: Optional[float],
    causal: bool,
    enable_batch_invariant: bool,
    new_latent: Optional[Tensor] = None,
    o_part: Optional[Tensor] = None,
    ml_part: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    del sched_meta, enable_batch_invariant, o_part, ml_part
    batch, s_q, h_q, head_dim_k = q.shape
    if new_latent is not None:
        if s_q != 1:
            raise ValueError("new_latent in-place append requires s_q == 1")
        if new_latent.shape != (batch, head_dim_k):
            raise ValueError(
                f"new_latent must have shape {(batch, head_dim_k)}, got {tuple(new_latent.shape)}"
            )
    if batch == 0 or s_q == 0:
        return (
            q.new_empty(batch, s_q, h_q, head_dim_v),
            torch.empty(batch, h_q, s_q, device=q.device, dtype=torch.float32),
        )

    eff_scale = head_dim_k ** (-0.5) if softmax_scale is None else float(softmax_scale)
    ps, num_pages = k_cache.size(1), k_cache.size(0)
    pos_l = cache_seqlens.long()
    b_idx = torch.arange(batch, device=q.device)
    if new_latent is not None:
        k_cache[block_table[b_idx, pos_l // ps].long(), pos_l % ps, 0] = new_latent
        seq_lens = pos_l + 1
    else:
        seq_lens = pos_l

    max_len = int(seq_lens.max().item())
    if max_len == 0:
        return (
            q.new_zeros(batch, s_q, h_q, head_dim_v),
            torch.full(
                (batch, h_q, s_q), float("-inf"), device=q.device, dtype=torch.float32
            ),
        )

    t = torch.arange(max_len, device=q.device)
    t_clamped = torch.minimum(
        t.unsqueeze(0), torch.clamp(seq_lens - 1, min=0).unsqueeze(1)
    )
    page_ids = (
        block_table[b_idx.unsqueeze(1), t_clamped // ps]
        .long()
        .clamp(0, max(num_pages - 1, 0))
    )
    kv_exp = (
        k_cache.reshape(-1, head_dim_k)[page_ids * ps + (t_clamped % ps)]
        .float()
        .unsqueeze(1)
        .expand(batch, s_q, max_len, head_dim_k)
    )
    scores = torch.matmul(q.float(), kv_exp.transpose(-1, -2)) * eff_scale
    if causal:
        q_off = torch.arange(s_q, device=q.device).view(1, s_q, 1)
        valid = t.view(1, 1, max_len) < (
            seq_lens.view(batch, 1, 1) - (s_q - 1 - q_off)
        ).clamp(min=0)
    else:
        valid = t.view(1, 1, max_len) < seq_lens.view(batch, 1, 1)
    probs, lse = _safe_softmax_probs(
        scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    )
    out = torch.matmul(probs, kv_exp[..., :head_dim_v]).to(q.dtype)
    return out, lse.transpose(1, 2).contiguous()


def _cuda_kvcache(
    q: Tensor,
    k_cache: Tensor,
    block_table: Tensor,
    cache_seqlens: Tensor,
    head_dim_v: int,
    sched_meta: Optional[FlashMLASchedMeta],
    *,
    softmax_scale: Optional[float],
    causal: bool,
    enable_batch_invariant: bool,
    new_latent: Optional[Tensor] = None,
    o_part: Optional[Tensor] = None,
    ml_part: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    del sched_meta
    return _mla_with_kvcache_op(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        int(head_dim_v),
        None if softmax_scale is None else float(softmax_scale),
        bool(causal),
        bool(enable_batch_invariant),
        new_latent,
        o_part,
        ml_part,
    )


def _kvcache_cuda_capable(
    q: Tensor,
    k_cache: Tensor,
    _bt: Tensor,
    _lens: Tensor,
    head_dim_v: int,
    _meta: Optional[FlashMLASchedMeta],
    *,
    softmax_scale: Optional[float] = None,
    new_latent: Optional[Tensor] = None,
    **_kwargs,
) -> bool:
    return (
        q.is_cuda
        and is_available("attention")
        and q.dtype in _SUPPORTED_DTYPES
        and q.ndim == 4
        and 0 < head_dim_v <= q.size(-1) <= 1024
        and _positive_scale(softmax_scale)
        and not needs_backward(
            q, k_cache, *(() if new_latent is None else (new_latent,))
        )
    )


mla_kvcache_dispatcher = Dispatcher(
    "mla_kvcache",
    (
        Backend("cuda", _cuda_kvcache, _kvcache_cuda_capable),
        Backend("torch", _torch_kvcache),
    ),
    family="mla",
)


def flash_mla_with_kvcache(
    q: Tensor,
    k_cache: Tensor,
    block_table: Tensor,
    cache_seqlens: Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: Optional[FlashMLASchedMeta] = None,
    num_splits: None = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    enable_batch_invariant: bool = False,
    *,
    new_latent: Optional[Tensor] = None,
    o_part: Optional[Tensor] = None,
    ml_part: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Run dense paged MLA decode attention (FlashMLA interface).

    Returns ``(out [B, s_q, h_q, head_dim_v], softmax_lse [B, h_q, s_q] fp32)``.
    """
    assert num_splits is None, "num_splits must be None"
    if tile_scheduler_metadata is not None:
        _check_sched_meta(
            tile_scheduler_metadata, q, k_cache, causal, enable_batch_invariant
        )
    args = (q, k_cache, block_table, cache_seqlens, head_dim_v, tile_scheduler_metadata)
    fn = mla_kvcache_dispatcher.select(
        *args,
        softmax_scale=softmax_scale,
        causal=causal,
        enable_batch_invariant=enable_batch_invariant,
        new_latent=new_latent,
        o_part=o_part,
        ml_part=ml_part,
    )
    return fn(
        *args,
        softmax_scale=softmax_scale,
        causal=causal,
        enable_batch_invariant=enable_batch_invariant,
        new_latent=new_latent,
        o_part=o_part,
        ml_part=ml_part,
    )


mla_with_kvcache = flash_mla_with_kvcache

__all__ = [
    "FlashAttnVarlenFunc",
    "FlashMLASchedMeta",
    "SUPPORTED_DIM_PAIRS",
    "flash_attn_varlen_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_mla_with_kvcache",
    "get_mla_metadata",
    "mla_attention",
    "mla_dispatcher",
    "mla_kvcache_dispatcher",
    "mla_varlen_dispatcher",
    "mla_with_kvcache",
]
