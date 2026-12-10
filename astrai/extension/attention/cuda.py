"""Native CUDA dense, varlen, paged-cache, and fixed-split consistent attention."""

from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from astrai.extension.attention import native as torch_attention
from astrai.extension.attention.common import is_causal_window
from astrai.extension.runtime import is_available, require_op

_attention_op = require_op("attention", "attention")
_attention_varlen_op = require_op("attention", "attention_varlen")
_attention_with_kvcache_op = require_op("attention", "attention_with_kvcache")

HEAD_DIMS = (32, 64, 128, 256)
ROLLOUT_KV_SPLIT_SIZE = 256


def attention_with_kvcache(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    cache_seqlens: Tensor,
    page_table: Tensor,
    cu_seqlens_q: Optional[Tensor],
    mask: Optional[Tensor],
    is_causal: bool,
    *,
    workspace: Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]] = (
        None,
        None,
        None,
    ),
    kv_split_size: int = 0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> Tensor:
    return _attention_with_kvcache_op(
        q,
        k_cache,
        v_cache,
        k_new,
        v_new,
        cache_seqlens,
        page_table,
        cu_seqlens_q,
        mask,
        is_causal,
        kv_split_size,
        *workspace,
        k_scale,
        v_scale,
    )


def supports(
    q: Tensor,
    mask: Optional[Tensor] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
    window: Optional[Tuple[int, int]] = None,
) -> bool:
    head_dim = q.size(-1) if q.ndim else 0
    return (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and head_dim in HEAD_DIMS
        and (scale is None or scale > 0)
        and is_causal_window(window, is_causal)
        and (
            mask is None
            or (mask.dtype == torch.bool and mask.ndim > 0 and mask.stride(-1) == 1)
        )
        and is_available("attention")
    )


def _reject_window(window, is_causal=True):
    if not is_causal_window(window, is_causal):
        raise ValueError(
            "the native attention kernel has no sliding-window path; select the "
            "flash or torch implementation for windowed attention"
        )


def forward(q, k, v, mask=None, is_causal=False, *, scale=None, window=None):
    _reject_window(window, is_causal)
    return _attention_op(q, k, v, mask, scale, is_causal, 0)


class _ConsistentPrefill(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, is_causal, scale):
        ctx.save_for_backward(q, k, v, mask)
        ctx.is_causal = is_causal
        ctx.scale = scale
        return _attention_op(q, k, v, mask, scale, is_causal, ROLLOUT_KV_SPLIT_SIZE)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        q, k, v, mask = ctx.saved_tensors
        with torch.enable_grad():
            inputs = tuple(t.detach().requires_grad_(True) for t in (q, k, v))
            result = torch_attention.forward(
                *inputs, mask, ctx.is_causal, scale=ctx.scale
            )
            grads = torch.autograd.grad(result, inputs, grad_output)
        return *grads, None, None, None


def forward_consistent(q, k, v, mask=None, is_causal=False, *, scale=None, window=None):
    _reject_window(window, is_causal)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        return _ConsistentPrefill.apply(q, k, v, mask, is_causal, scale)
    return _attention_op(q, k, v, mask, scale, is_causal, ROLLOUT_KV_SPLIT_SIZE)


def forward_varlen(q, k, v, qs, ks, is_causal, scale):
    return _attention_varlen_op(q, k, v, qs, ks, is_causal, scale)


def forward_cache(
    q,
    kc,
    vc,
    k,
    v,
    past,
    pages,
    qs,
    mask,
    causal,
    workspace=(None, None, None),
    window=None,
    *,
    kv_split_size: int = 0,
):
    _reject_window(window, causal)
    return attention_with_kvcache(
        q,
        kc,
        vc,
        k,
        v,
        past,
        pages,
        qs,
        mask,
        causal,
        workspace=workspace,
        kv_split_size=kv_split_size,
    )


def forward_cache_consistent(
    q,
    kc,
    vc,
    k,
    v,
    past,
    pages,
    qs,
    mask,
    causal,
    workspace=(None, None, None),
    window=None,
):
    return forward_cache(
        q,
        kc,
        vc,
        k,
        v,
        past,
        pages,
        qs,
        mask,
        causal,
        workspace=workspace,
        window=window,
        kv_split_size=ROLLOUT_KV_SPLIT_SIZE,
    )
