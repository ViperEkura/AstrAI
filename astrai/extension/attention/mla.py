"""FlashMLA-aligned MLA training (varlen fwd/bwd) and inference (paged kvcache) operators."""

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
from astrai.extension.attention.native import (
    _causal_mask,
    _combine_mask,
    _mask_view,
)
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
_INT32_MAX = 2**31 - 1
SUPPORTED_DIM_PAIRS = frozenset(((64, 64), (96, 64), (128, 64), (128, 128), (192, 128)))


# ---------------------------------------------------------------------------
# Training & Dense Varlen Prefill (FlashAttnVarlenFunc)
# ---------------------------------------------------------------------------


def _flash_attn_varlen_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_qo: Tensor,
    cu_seqlens_kv: Tensor,
    max_seqlen_qo: int,
    max_seqlen_kv: int,
    out: Optional[Tensor] = None,
    lse: Optional[Tensor] = None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    is_varlen: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Run native CUDA dense MLA varlen forward."""
    qo_total_len, num_qo_heads, head_dim_qk = q.shape
    head_dim_vo = v.shape[-1]

    mask_mode_code = 1 if causal else 0
    if softmax_scale is None:
        softmax_scale = head_dim_qk ** (-0.5)

    if out is None:
        out = torch.empty(
            qo_total_len, num_qo_heads, head_dim_vo, device=q.device, dtype=q.dtype
        )
    if lse is None:
        lse = torch.empty(
            num_qo_heads, qo_total_len, device=q.device, dtype=torch.float32
        ).T

    workspace_buffer = torch.empty(0, dtype=torch.uint8, device=q.device)
    _mla_varlen_fwd_op(
        workspace_buffer,
        q,
        k,
        v,
        cu_seqlens_qo,
        cu_seqlens_kv,
        out,
        lse,
        mask_mode_code,
        float(softmax_scale),
        int(max_seqlen_qo),
        int(max_seqlen_kv),
        bool(is_varlen),
    )
    return out, lse


def _flash_attn_varlen_backward(
    do: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    lse: Tensor,
    cu_seqlens_qo: Tensor,
    cu_seqlens_kv: Tensor,
    max_seqlen_qo: int,
    max_seqlen_kv: int,
    dq: Optional[Tensor] = None,
    dk: Optional[Tensor] = None,
    dv: Optional[Tensor] = None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    is_varlen: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Run native CUDA dense MLA varlen backward (supports MHA and GQA)."""
    qo_total_len, num_qo_heads, head_dim_qk = q.shape
    kv_total_len, num_kv_heads, head_dim_vo = v.shape

    mask_mode_code = 1 if causal else 0
    if softmax_scale is None:
        softmax_scale = head_dim_qk ** (-0.5)

    if dq is None:
        dq = torch.empty(
            qo_total_len, num_qo_heads, head_dim_qk, device=q.device, dtype=q.dtype
        )
    if dk is None:
        dk = torch.empty(
            kv_total_len, num_kv_heads, head_dim_qk, device=q.device, dtype=q.dtype
        )
    if dv is None:
        dv = torch.empty(
            kv_total_len, num_kv_heads, head_dim_vo, device=q.device, dtype=q.dtype
        )

    bs = cu_seqlens_qo.shape[0] - 1
    if bs > 0:
        seqlen_qo_for_workspace = max_seqlen_qo if is_varlen else qo_total_len // bs
        max_seqlen_qo_aligned = (seqlen_qo_for_workspace + 7) // 8 * 8
        workspace_bytes = 4 * bs * max_seqlen_qo_aligned * num_qo_heads * head_dim_qk
        workspace_bytes += 4 * max_seqlen_qo_aligned * bs * num_qo_heads * 2
    else:
        workspace_bytes = 0
    workspace_buffer = torch.empty(workspace_bytes, dtype=torch.uint8, device=q.device)
    _mla_varlen_bwd_op(
        workspace_buffer,
        do,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens_qo,
        cu_seqlens_kv,
        dq,
        dk,
        dv,
        mask_mode_code,
        float(softmax_scale),
        int(max_seqlen_qo),
        int(max_seqlen_kv),
        bool(is_varlen),
    )
    return dq, dk, dv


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
        out, lse = _flash_attn_varlen_forward(
            q,
            k,
            v,
            cu_seqlens_qo,
            cu_seqlens_kv,
            max_seqlen_qo,
            max_seqlen_kv,
            causal=causal,
            softmax_scale=softmax_scale,
            is_varlen=is_varlen,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_qo, cu_seqlens_kv)
        ctx.max_seqlen_qo = max_seqlen_qo
        ctx.max_seqlen_kv = max_seqlen_kv
        ctx.causal = causal
        ctx.softmax_scale = softmax_scale
        ctx.is_varlen = is_varlen
        return out, lse

    @staticmethod
    def backward(
        ctx,
        do: Tensor,
        dlse: Tensor,
    ) -> Tuple[Optional[Tensor], ...]:
        del dlse
        q, k, v, out, lse, cu_seqlens_qo, cu_seqlens_kv = ctx.saved_tensors
        if do.stride(-1) != 1:
            do = do.contiguous()
        dq, dk, dv = _flash_attn_varlen_backward(
            do,
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens_qo,
            cu_seqlens_kv,
            ctx.max_seqlen_qo,
            ctx.max_seqlen_kv,
            causal=ctx.causal,
            softmax_scale=ctx.softmax_scale,
            is_varlen=ctx.is_varlen,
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
    num_kv_heads = k.shape[1]
    head_dim_vo = v.shape[2]
    scale = head_dim_qk ** (-0.5) if softmax_scale is None else float(softmax_scale)
    batch = int(cu_seqlens_qo.numel()) - 1

    if total_qo == 0 or batch == 0:
        return (
            q.new_empty(total_qo, num_qo_heads, head_dim_vo),
            torch.empty(num_qo_heads, total_qo, device=q.device, dtype=torch.float32).T,
        )

    if is_varlen:
        qo_bounds = cu_seqlens_qo.tolist()
        kv_bounds = cu_seqlens_kv.tolist()
    else:
        q_step = total_qo // batch
        k_step = k.shape[0] // batch
        qo_bounds = [i * q_step for i in range(batch + 1)]
        kv_bounds = [i * k_step for i in range(batch + 1)]
    q_lens = [b - a for a, b in zip(qo_bounds, qo_bounds[1:])]
    k_lens = [b - a for a, b in zip(kv_bounds, kv_bounds[1:])]

    # Prefer PyTorch's native varlen_attn (with padded V when head_dim_vo < head_dim_qk).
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

    # Generic fallback for CPU, FP32, odd dims, or causal q_len > kv_len.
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
        lse_b = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(torch.isfinite(lse_b).unsqueeze(-1), probs, 0.0)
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
) -> bool:
    del causal, max_seqlen_qo, max_seqlen_kv
    if (
        q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or cu_seqlens_qo.ndim != 1
        or cu_seqlens_kv.ndim != 1
    ):
        return False
    scale = q.size(-1) ** (-0.5) if softmax_scale is None else float(softmax_scale)
    batch = cu_seqlens_qo.numel() - 1
    return (
        q.is_cuda
        and is_available("attention")
        and q.dtype in _SUPPORTED_DTYPES
        and k.device == q.device
        and v.device == q.device
        and cu_seqlens_qo.device == q.device
        and cu_seqlens_kv.device == q.device
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and cu_seqlens_qo.dtype == torch.int32
        and cu_seqlens_kv.dtype == torch.int32
        and cu_seqlens_qo.is_contiguous()
        and cu_seqlens_kv.is_contiguous()
        and cu_seqlens_qo.numel() == cu_seqlens_kv.numel()
        and batch >= 0
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and q.size(2) == k.size(2)
        and k.size(0) == v.size(0)
        and k.size(1) == v.size(1)
        and q.size(1) > 0
        and k.size(1) > 0
        and q.size(1) % k.size(1) == 0
        and (q.size(2), v.size(2)) in SUPPORTED_DIM_PAIRS
        and math.isfinite(scale)
        and scale > 0.0
        and (
            is_varlen
            or batch == 0
            or (q.size(0) % batch == 0 and k.size(0) % batch == 0)
        )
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
    options = {
        "softmax_scale": softmax_scale,
        "causal": causal,
        "is_varlen": is_varlen,
    }
    selected = mla_varlen_dispatcher.select(
        q, k, v, cu_seqlens_qo, cu_seqlens_kv, max_seqlen_qo, max_seqlen_kv, **options
    )
    return selected(
        q, k, v, cu_seqlens_qo, cu_seqlens_kv, max_seqlen_qo, max_seqlen_kv, **options
    )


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
# Dense & Ragged BSHD MLA Attention (mla_attention)
# ---------------------------------------------------------------------------


def _torch_dense(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool,
    scale: Optional[float],
    mask: Optional[Tensor],
) -> Tensor:
    n_rep = q.size(2) // k.size(2)
    if n_rep != 1:
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
    causal_flag = is_causal
    attn_mask = _mask_view(mask)
    if is_causal and (attn_mask is not None or q.size(1) != k.size(1)):
        attn_mask = _combine_mask(
            _causal_mask(q.size(1), k.size(1), q.device), attn_mask
        )
        causal_flag = False
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=causal_flag and attn_mask is None,
        scale=scale,
    )
    return out.transpose(1, 2).contiguous()


def _torch_segments(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    offsets: Sequence[int],
    *,
    is_causal: bool,
    scale: Optional[float],
) -> Tensor:
    pieces = [
        _torch_dense(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            is_causal=is_causal,
            scale=scale,
            mask=None,
        )
        for start, end in zip(offsets, offsets[1:])
        if end > start
    ]
    if not pieces:
        return q.new_zeros(*q.shape[:-1], v.size(-1))
    return torch.cat(pieces, dim=1)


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
        return _torch_dense(q, k, v, is_causal=is_causal, scale=scale, mask=mask)
    return _torch_segments(
        q, k, v, [int(o) for o in cu_seqlens], is_causal=is_causal, scale=scale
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
    if mask is not None or not q.is_cuda or not is_available("attention"):
        return False
    if q.dtype not in _SUPPORTED_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if k.device != q.device or v.device != q.device:
        return False
    if (q.size(-1), v.size(-1)) not in SUPPORTED_DIM_PAIRS:
        return False
    if cu_seqlens is not None and (q.size(0) != 1 or q.size(1) != k.size(1)):
        return False
    eff_scale = q.size(-1) ** (-0.5) if scale is None else float(scale)
    return math.isfinite(eff_scale) and eff_scale > 0.0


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
    kv_len, kv_heads = k.shape[1], k.shape[2]
    v_dim = v.shape[3]
    if batch == 0 or q_len == 0:
        return q.new_empty(batch, q_len, q_heads, v_dim)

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
    if q.size(2) % k.size(2):
        raise ValueError("MLA query heads must be a multiple of KV heads")
    if cu_seqlens is not None:
        if mask is not None:
            raise ValueError("ragged MLA attention does not accept an explicit mask")
        offsets = [int(o) for o in cu_seqlens]
        if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != q.size(1):
            raise ValueError("cu_seqlens must start at zero and end at the token count")
        if any(a > b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("cu_seqlens must be non-decreasing")
        cu_seqlens = offsets
    options = dict(
        is_causal=is_causal,
        scale=scale,
        mask=mask,
        cu_seqlens=cu_seqlens,
    )
    return mla_dispatcher.select(q, k, v, **options)(q, k, v, **options)


# ---------------------------------------------------------------------------
# Inference Paged Decode (FlashMLASchedMeta + flash_mla_with_kvcache)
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


def _required_smem_bytes(qk_dim: int, v_dim: int) -> int:
    v_tile = (
        64 if v_dim <= 64 else (128 if v_dim <= 128 else (256 if v_dim <= 256 else 512))
    )
    v_tiles = (v_dim + v_tile - 1) // v_tile
    qk_k16 = (qk_dim + 15) & ~15
    ld = max(qk_k16, v_tiles * v_tile) + 8
    return ((16 + 16) * ld + 16 * 24) * 2 + 4 * 16 * 16 * 4


def _torch_kvcache(
    q: Tensor,
    k_cache: Tensor,
    block_table: Tensor,
    cache_seqlens: Tensor,
    head_dim_v: int,
    sched_meta: FlashMLASchedMeta,
    *,
    softmax_scale: float,
    causal: bool,
    enable_batch_invariant: bool,
    new_latent: Optional[Tensor],
) -> Tuple[Tensor, Tensor]:
    del sched_meta, enable_batch_invariant
    batch, s_q, h_q, head_dim_k = q.shape
    if batch == 0 or s_q == 0:
        return (
            q.new_empty(batch, s_q, h_q, head_dim_v),
            torch.empty(batch, h_q, s_q, device=q.device, dtype=torch.float32),
        )

    ps = k_cache.size(1)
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
                (batch, h_q, s_q),
                float("-inf"),
                device=q.device,
                dtype=torch.float32,
            ),
        )

    t = torch.arange(max_len, device=q.device)
    last_valid = torch.clamp(seq_lens - 1, min=0)
    t_clamped = torch.minimum(t.unsqueeze(0), last_valid.unsqueeze(1))
    slots = block_table[b_idx.unsqueeze(1), t_clamped // ps].long() * ps + (
        t_clamped % ps
    )
    kv_hist = k_cache.reshape(-1, head_dim_k)[slots].float()
    kv_exp = kv_hist.unsqueeze(1).expand(batch, s_q, max_len, head_dim_k)
    scores = torch.matmul(q.float(), kv_exp.transpose(-1, -2)) * softmax_scale
    if causal:
        q_off = torch.arange(s_q, device=q.device).view(1, s_q, 1)
        vis_end = (seq_lens.view(batch, 1, 1) - (s_q - 1 - q_off)).clamp(min=0)
        valid = t.view(1, 1, max_len) < vis_end
    else:
        valid = t.view(1, 1, max_len) < seq_lens.view(batch, 1, 1)
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isfinite(lse).unsqueeze(-1), probs, 0.0)
    out = torch.matmul(probs, kv_exp[..., :head_dim_v]).to(q.dtype)
    return out, lse.transpose(1, 2).contiguous()


def _cuda_kvcache(
    q: Tensor,
    k_cache: Tensor,
    block_table: Tensor,
    cache_seqlens: Tensor,
    head_dim_v: int,
    sched_meta: FlashMLASchedMeta,
    *,
    softmax_scale: float,
    causal: bool,
    enable_batch_invariant: bool,
    new_latent: Optional[Tensor],
) -> Tuple[Tensor, Tensor]:
    out, lse, new_meta, new_splits = _mla_with_kvcache_op(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        int(head_dim_v),
        sched_meta.tile_scheduler_metadata,
        sched_meta.num_splits,
        float(softmax_scale),
        bool(causal),
        bool(enable_batch_invariant),
        new_latent,
    )
    sched_meta.tile_scheduler_metadata = new_meta
    sched_meta.num_splits = new_splits
    return out, lse


def _kvcache_cuda_capable(
    q: Tensor,
    k_cache: Tensor,
    block_table: Tensor,
    cache_seqlens: Tensor,
    head_dim_v: int,
    sched_meta: FlashMLASchedMeta,
    *,
    softmax_scale: float,
    causal: bool,
    enable_batch_invariant: bool,
    new_latent: Optional[Tensor],
) -> bool:
    del sched_meta, causal, enable_batch_invariant
    if q.ndim != 4 or not q.is_cuda or q.dtype not in _SUPPORTED_DTYPES:
        return False
    if not is_available("attention"):
        return False
    batch, s_q, h_q, qk_dim = q.shape
    if (
        batch <= 0
        or s_q <= 0
        or h_q <= 0
        or qk_dim <= 0
        or not (1 <= head_dim_v <= qk_dim)
        or not (math.isfinite(softmax_scale) and softmax_scale > 0.0)
        or q.stride(-1) != 1
        or k_cache.ndim != 4
        or k_cache.device != q.device
        or k_cache.dtype != q.dtype
        or not k_cache.is_contiguous()
        or k_cache.size(1) < 1
        or k_cache.size(2) != 1
        or k_cache.size(3) != qk_dim
        or block_table.ndim != 2
        or block_table.device != q.device
        or block_table.dtype != torch.int32
        or block_table.size(0) != batch
        or block_table.stride(-1) != 1
        or cache_seqlens.shape != (batch,)
        or cache_seqlens.device != q.device
        or cache_seqlens.dtype != torch.int32
        or not cache_seqlens.is_contiguous()
    ):
        return False
    tensors = [q, k_cache, block_table, cache_seqlens]
    if new_latent is not None:
        if (
            s_q != 1
            or new_latent.device != q.device
            or new_latent.dtype != q.dtype
            or new_latent.shape != (batch, qk_dim)
            or new_latent.stride(-1) != 1
        ):
            return False
        tensors.append(new_latent)
    if needs_backward(*tensors):
        return False
    if any(
        v > _INT32_MAX
        for v in (
            batch,
            s_q,
            h_q,
            qk_dim,
            k_cache.size(0),
            k_cache.size(1),
            block_table.size(1),
        )
    ):
        return False
    props = torch.cuda.get_device_properties(q.device)
    max_smem = getattr(
        props, "shared_memory_per_block_optin", props.shared_memory_per_block
    )
    return _required_smem_bytes(qk_dim, head_dim_v) <= max_smem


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
) -> Tuple[Tensor, Tensor]:
    """Run dense paged MLA decode attention (FlashMLA interface).

    Returns ``(out [B, s_q, h_q, head_dim_v], softmax_lse [B, h_q, s_q] fp32)``.
    """
    assert num_splits is None, "num_splits must be None"
    sched_meta = (
        FlashMLASchedMeta()
        if tile_scheduler_metadata is None
        else tile_scheduler_metadata
    )
    assert isinstance(sched_meta, FlashMLASchedMeta), (
        "tile_scheduler_metadata must be of type FlashMLASchedMeta"
    )

    eff_scale = q.shape[-1] ** (-0.5) if softmax_scale is None else float(softmax_scale)
    if not sched_meta.have_initialized:
        sched_meta.have_initialized = True
        sched_meta.config = FlashMLASchedMeta.Config(
            b=q.shape[0],
            s_q=q.shape[1],
            h_q=q.shape[2],
            page_block_size=k_cache.shape[1],
            h_k=k_cache.shape[2],
            causal=causal,
            enable_batch_invariant=enable_batch_invariant,
        )
    else:
        helper_msg = (
            " Input arguments are inconsistent with sched_meta across invocations of "
            "flash_mla_with_kvcache."
        )
        cfg = sched_meta.config
        assert cfg is not None
        assert cfg.b == q.shape[0], "sched_meta.config.b mismatch." + helper_msg
        assert cfg.s_q == q.shape[1], "sched_meta.config.s_q mismatch." + helper_msg
        assert cfg.h_q == q.shape[2], "sched_meta.config.h_q mismatch." + helper_msg
        assert cfg.page_block_size == k_cache.shape[1], (
            "sched_meta.config.page_block_size mismatch." + helper_msg
        )
        assert cfg.h_k == k_cache.shape[2], (
            "sched_meta.config.h_k mismatch." + helper_msg
        )
        assert cfg.causal == causal, "sched_meta.config.causal mismatch." + helper_msg
        assert cfg.enable_batch_invariant == enable_batch_invariant, (
            "sched_meta.config.enable_batch_invariant mismatch." + helper_msg
        )

    options = {
        "softmax_scale": eff_scale,
        "causal": causal,
        "enable_batch_invariant": enable_batch_invariant,
        "new_latent": new_latent,
    }
    selected = mla_kvcache_dispatcher.select(
        q, k_cache, block_table, cache_seqlens, head_dim_v, sched_meta, **options
    )
    return selected(
        q, k_cache, block_table, cache_seqlens, head_dim_v, sched_meta, **options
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
