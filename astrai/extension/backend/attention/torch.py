"""Torch reference attention backend."""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention.varlen import varlen_attn as _varlen_attn

from astrai.extension.backend.attention.common import _cache_view, repeat_kv


def _mask_view(mask):
    """Attention masks use batch/key, batch/query/key or batch/head/query/key."""
    if mask is None:
        return None
    if mask.dtype != torch.bool and not mask.is_floating_point():
        raise ValueError("attention mask must be boolean or floating point")
    if mask.ndim not in (2, 3, 4):
        raise ValueError("attention mask must be 2D, 3D or 4D")
    if mask.ndim == 2:
        return mask[:, None, None, :]
    if mask.ndim == 3:
        return mask[:, None, :, :]
    return mask


def _causal_mask(q_len: int, kv_len: int, device: torch.device) -> Tensor:
    q_pos = torch.arange(q_len, device=device) + kv_len - q_len
    k_pos = torch.arange(kv_len, device=device)
    return q_pos[:, None] >= k_pos[None, :]


def window_visibility(
    q_len: int,
    kv_len: int,
    window: Optional[Tuple[int, int]],
    is_causal: bool,
    device: torch.device,
) -> Tensor:
    """Boolean rows a query may attend to, aligned bottom-right like causality.

    ``window`` is ``(left, right)`` in tokens with ``-1`` meaning unbounded,
    matching FlashAttention's ``window_size`` convention: query ``i`` sees keys
    ``i - left .. i + right``.
    """
    if window is None:
        left, right = (-1, 0) if is_causal else (-1, -1)
    else:
        left, right = window
    if is_causal:
        right = 0 if right < 0 else min(right, 0)
    q_pos = torch.arange(q_len, device=device) + kv_len - q_len
    k_pos = torch.arange(kv_len, device=device)
    allowed = torch.ones((q_len, kv_len), dtype=torch.bool, device=device)
    if right >= 0:
        allowed = allowed & (k_pos[None, :] <= q_pos[:, None] + right)
    if left >= 0:
        allowed = allowed & (k_pos[None, :] >= q_pos[:, None] - left)
    return allowed


def _window_is_causal_only(
    q_len: int, kv_len: int, window: Optional[Tuple[int, int]], is_causal: bool
) -> bool:
    """Whether a window adds no restriction beyond ``is_causal``."""
    if window is None:
        return True
    left, right = window
    limit = max(kv_len - 1, 0)
    left_unbounded = left < 0 or left >= limit
    if is_causal:
        return left_unbounded
    right_unbounded = right < 0 or right >= limit
    return left_unbounded and right_unbounded


def _combine_mask(allowed: Tensor, mask: Optional[Tensor]) -> Tensor:
    if mask is None:
        return allowed
    if mask.dtype == torch.bool:
        return allowed & mask
    return mask.masked_fill(~allowed, float("-inf"))


def _packed_mask(mask: Optional[Tensor], allowed: Tensor, max_q: int) -> Tensor:
    """Apply the paged mask's broadcast and out-of-extent rules."""
    if mask is None:
        return allowed
    max_kv = allowed.size(-1)
    missing = False if mask.dtype == torch.bool else float("-inf")
    mask_rows = mask.size(-2)
    mask = mask[..., :max_q, :max_kv]
    if mask_rows != 1 and mask.size(-2) < max_q:
        mask = F.pad(mask, (0, 0, 0, max_q - mask.size(-2)), value=missing)
    if mask.size(-1) < max_kv:
        mask = F.pad(mask, (0, max_kv - mask.size(-1)), value=missing)
    return _combine_mask(allowed, mask)


def forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Optional[Tensor] = None,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
    window: Optional[Tuple[int, int]] = None,
) -> Tensor:
    # Reference execution can run without the CUDA extension.
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("dense attention requires 4D Q/K/V")
    if (
        k.shape != v.shape
        or q.size(0) != k.size(0)
        or q.size(-1) != k.size(-1)
        or k.size(2) == 0
        or q.size(2) == 0
        or q.size(2) % k.size(2)
    ):
        raise ValueError("incompatible dense Q/K/V shapes or heads")
    if scale is not None and not math.isfinite(scale):
        raise ValueError("attention scale must be finite")
    n_rep = q.size(2) // k.size(2)
    if (
        q.size(1) == 1
        and k.size(1) > 1
        and attn_mask is None
        and _window_is_causal_only(1, k.size(1), window, is_causal)
    ):
        # A rectangular last query sees every key. Keep square causal calls
        # intact: a single local token may be part of a context-parallel shard.
        # Use the queries sharing a KV head as SDPA rows instead of copying KV.
        grouped_q = q.reshape(q.size(0), k.size(2), n_rep, q.size(-1))
        out = F.scaled_dot_product_attention(
            grouped_q, k.transpose(1, 2), v.transpose(1, 2), scale=scale
        )
        return out.reshape_as(q).contiguous()
    k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
    mask = _mask_view(attn_mask)
    sdpa_causal = is_causal
    if not _window_is_causal_only(q.size(1), k.size(1), window, is_causal) or (
        is_causal and (mask is not None or q.size(1) != k.size(1))
    ):
        allowed = window_visibility(q.size(1), k.size(1), window, is_causal, q.device)
        mask = _combine_mask(allowed, mask)
        sdpa_causal = False
    return (
        F.scaled_dot_product_attention(
            q.permute(0, 2, 1, 3),
            k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3),
            mask,
            is_causal=sdpa_causal,
            scale=scale,
        )
        .permute(0, 2, 1, 3)
        .contiguous()
    )


def forward_varlen(q, k, v, qs, ks, is_causal, scale):
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape:
        raise ValueError("expected matching THD Q/K/V layouts")
    if ks is None and q.size(0) != k.size(0):
        raise ValueError("shared offsets require equal Q and KV token counts")
    ks = qs if ks is None else ks
    for ptr in (qs, ks):
        if (
            ptr.ndim != 1
            or ptr.numel() < 2
            or ptr.dtype != torch.int32
            or ptr.device != q.device
            or not ptr.is_contiguous()
        ):
            raise ValueError("expected contiguous int32 segment offsets on Q's device")
    if qs.numel() != ks.numel():
        raise ValueError("Q and KV segment counts must match")
    qoffs = qs.tolist()
    koffs = qoffs if ks is qs else ks.tolist()
    for offsets, tokens in ((qoffs, q.size(0)), (koffs, k.size(0))):
        if (
            offsets[0] != 0
            or offsets[-1] != tokens
            or any(a > b for a, b in zip(offsets, offsets[1:]))
        ):
            raise ValueError("invalid segment offsets")
    q_lens = [b - a for a, b in zip(qoffs, qoffs[1:])]
    k_lens = q_lens if ks is qs else [b - a for a, b in zip(koffs, koffs[1:])]
    if (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and 0 < q.size(-1) <= 256
        and q.size(-1) % 8 == 0
        and all(n > 0 for n in q_lens)
        and all(n > 0 for n in k_lens)
        and (not is_causal or all(ql <= kl for ql, kl in zip(q_lens, k_lens)))
    ):
        return _varlen_attn(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            qs,
            ks,
            max(q_lens),
            max(k_lens),
            scale=scale,
            window_size=(-1, 0) if is_causal else (-1, -1),
            enable_gqa=q.size(1) != k.size(1),
        )
    result = []
    for i in range(len(qoffs) - 1):
        qr = q[qoffs[i] : qoffs[i + 1]]
        kr = k[koffs[i] : koffs[i + 1]]
        vr = v[koffs[i] : koffs[i + 1]]
        if not qr.size(0) or not kr.size(0):
            result.append(torch.zeros_like(qr))
        else:
            result.append(
                forward(
                    qr[None],
                    kr[None],
                    vr[None],
                    is_causal=is_causal,
                    scale=scale,
                )[0]
            )
    return torch.cat(result)


_MAX_BATCHED_PAGED_BYTES = 128 * 1024 * 1024


def _storage_byte_range(tensor: Tensor):
    """Compare addresses: distinct storage wrappers may share external memory."""
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    return start, start + storage.nbytes()


def _has_cache_alias(q: Tensor, k: Tensor, v: Tensor, kc: Tensor, vc: Tensor) -> bool:
    """Return True if any input aliases a cache or the two caches overlap."""
    spans = [_storage_byte_range(t) for t in (q, k, v)]
    for cache in (kc, vc):
        begin, end = _storage_byte_range(cache)
        if any(begin < hi and lo < end for lo, hi in spans):
            return True
        spans.append((begin, end))
    return False


def _active_and_write_pages(
    page_rows: Tensor, lengths: List[int], page_size: int, equal_len: bool
) -> Tuple[Tensor, Tensor]:
    if equal_len:
        return page_rows.reshape(-1), page_rows[:, -1]
    row_blocks = torch.tensor(
        [(n + page_size) // page_size for n in lengths], dtype=torch.int64
    )
    active_mask = torch.arange(page_rows.size(1), dtype=torch.int64).unsqueeze(
        0
    ) < row_blocks.unsqueeze(1)
    return page_rows[active_mask], page_rows[torch.arange(len(lengths)), row_blocks - 1]


def _validate_active_pages(active_vals: Tensor, num_pages: int) -> None:
    if int(active_vals.min()) < 0 or int(active_vals.max()) >= num_pages:
        raise ValueError("page index outside cache")


def _try_batched_decode(
    q, kc, vc, k, v, page_rows, length, *, check_alias: bool = True
) -> Optional[Tensor]:
    """Append and attend through cache views for disjoint, evenly spaced rows.

    The caller supplies equal-length single-token requests and live page rows
    on CPU. Each row must contain consecutive physical pages. Return None
    without writing either cache when layout or aliasing requires fallback.
    """
    batch, pages_per_row = page_rows.shape
    starts = page_rows[:2, 0].tolist()
    first_page = starts[0]
    page_stride = starts[1] - first_page if batch > 1 else pages_per_row
    last_page = first_page + (batch - 1) * page_stride
    if (
        first_page < 0
        or page_stride < pages_per_row
        or last_page + pages_per_row > kc.size(0)
    ):
        return None
    expected = torch.arange(
        first_page, first_page + pages_per_row, device="cpu", dtype=torch.int64
    )
    for row in page_rows.unbind():
        if not torch.equal(row, expected):
            return None
        expected.add_(page_stride)

    # Batched appends must not change inputs or another cache before it is read.
    # Keep request-ordered execution for Q/K/V-cache and K-cache/V-cache aliases.
    if check_alias and _has_cache_alias(q, k, v, kc, vc):
        return None

    page_size = kc.size(1)
    first_token = first_page * page_size
    end_token = last_page * page_size + length
    token_stride = page_stride * page_size
    # [pages, page_size, Hkv, D] -> [B, live_length, Hkv, D].
    # unfold selects each request's live history without copying cache data.
    keys, values = (
        cache.flatten(0, 1)[first_token:end_token]
        .unfold(0, length, token_stride)
        .movedim(-1, 1)
        for cache in (kc, vc)
    )
    # All eligibility checks precede mutation. Each query sees its full history.
    keys[:, -1].copy_(k)
    values[:, -1].copy_(v)
    return forward(q[:, None], keys, values)


def _try_batched_paged_decode(
    q,
    kc,
    vc,
    k,
    v,
    past,
    pages,
    lengths,
    page_rows,
    *,
    active_vals: Optional[Tensor] = None,
    write_pages: Optional[Tensor] = None,
    check_alias: bool = True,
) -> Optional[Tensor]:
    """Batch CUDA decode over arbitrary paged or mixed-length histories.

    Validates every active page index before mutating either cache. Falls back
    to request-ordered execution when a writable page is referenced elsewhere,
    when inputs alias cache storage, or when gathered scratch would exceed
    memory or padding limits.
    """
    batch = len(lengths)
    page_size = kc.size(1)
    max_len = max(lengths) + 1
    max_blocks = page_rows.size(1)
    equal_len = lengths.count(lengths[0]) == batch

    if active_vals is None or write_pages is None:
        active_vals, write_pages = _active_and_write_pages(
            page_rows, lengths, page_size, equal_len
        )
        _validate_active_pages(active_vals, kc.size(0))

    total_live = sum(lengths) + batch
    # Single-block gathers slice directly to max_len; multi-block gathers retain
    # the full [B, max_blocks, page_size, ...] allocation behind the view.
    gather_tokens = (
        0 if max_len == 1 else max_len if max_blocks == 1 else max_blocks * page_size
    )
    gather_bytes = (
        2 * batch * gather_tokens * kc.size(2) * kc.size(3) * kc.element_size()
    )
    if gather_bytes > _MAX_BATCHED_PAGED_BYTES or (
        not equal_len and batch * max_len > 4 * total_live + 512
    ):
        return None

    write_list = write_pages.tolist()
    # Every row's write page must be unique and absent from all other live rows;
    # read-only prefix pages shared by earlier positions remain eligible.
    if batch > 1 and (
        len(set(write_list)) != batch
        or int(torch.isin(active_vals, write_pages).sum()) != batch
    ):
        return None

    if check_alias and _has_cache_alias(q, k, v, kc, vc):
        return None

    write_slots = torch.tensor(
        [page * page_size + (n % page_size) for page, n in zip(write_list, lengths)],
        device=q.device,
        dtype=torch.long,
    )
    kc.view(-1, *kc.shape[2:]).index_copy_(0, write_slots, k)
    vc.view(-1, *vc.shape[2:]).index_copy_(0, write_slots, v)

    n_rep = q.size(1) // kc.size(2)
    grouped_q = q.reshape(batch, kc.size(2), n_rep, q.size(-1))
    if max_len == 1:
        out = F.scaled_dot_product_attention(
            grouped_q, k[:, None].transpose(1, 2), v[:, None].transpose(1, 2)
        )
        return out.reshape_as(q).contiguous()

    if max_blocks == 1:
        first_pages = pages[:, 0].long()
        gathered_k = kc[first_pages, :max_len]
        gathered_v = vc[first_pages, :max_len]
    else:
        active_pages = pages[:, :max_blocks].long()
        if not equal_len:
            # Inactive tail entries may hold invalid sentinels; clamp in-bounds
            # before gathering since tail slots are zeroed and masked below.
            active_pages = active_pages.clamp_(0, kc.size(0) - 1)
        gathered_k = kc[active_pages].flatten(1, 2)[:, :max_len]
        gathered_v = vc[active_pages].flatten(1, 2)[:, :max_len]

    if equal_len:
        out = F.scaled_dot_product_attention(
            grouped_q, gathered_k.transpose(1, 2), gathered_v.transpose(1, 2)
        )
    else:
        valid = torch.arange(max_len, device=q.device).unsqueeze(
            0
        ) <= past.long().unsqueeze(1)
        # Zero padded tail slots in-place so uninitialized cache storage cannot
        # introduce NaNs into SDPA.
        invalid = ~valid[:, :, None, None]
        gathered_k.masked_fill_(invalid, 0)
        gathered_v.masked_fill_(invalid, 0)
        out = F.scaled_dot_product_attention(
            grouped_q,
            gathered_k.transpose(1, 2),
            gathered_v.transpose(1, 2),
            attn_mask=valid[:, None, None, :],
        )
    return out.reshape_as(q).contiguous()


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
    dense=forward,
):
    if (
        q.ndim not in (3, 4)
        or k.ndim != q.ndim
        or k.shape != v.shape
        or q.shape[:-2] != k.shape[:-2]
        or kc.ndim != 4
        or kc.shape != vc.shape
        or kc.size(1) <= 0
        or k.shape[-2:] != kc.shape[-2:]
        or q.size(-1) != k.size(-1)
        or k.size(-2) == 0
        or q.size(-2) == 0
        or q.size(-2) % k.size(-2)
        or not kc.is_contiguous()
        or not vc.is_contiguous()
        or any(t.device != q.device or t.dtype != q.dtype for t in (k, v, kc, vc))
    ):
        raise ValueError("incompatible cache and appended Q/K/V tensors")
    if (
        past.ndim != 1
        or past.numel() == 0
        or pages.ndim != 2
        or pages.size(0) != past.numel()
    ):
        raise ValueError("expected past lengths [B] and page table [B, blocks]")
    if qs is not None:
        if q.ndim != 3 or qs.ndim != 1 or qs.numel() != past.numel() + 1:
            raise ValueError("expected THD queries and [B+1] offsets")
    elif q.size(0) != past.numel():
        raise ValueError("expected BSHD queries or one THD row per request")
    for tensor in (past, pages, qs):
        if tensor is not None and (
            tensor.dtype != torch.int32
            or tensor.device != q.device
            or not tensor.is_contiguous()
        ):
            raise ValueError("expected contiguous int32 metadata on Q's device")
    q, k, v, qs, original = _cache_view(q, k, v, qs)
    offsets = list(range(past.numel() + 1)) if qs is None else qs.tolist()
    lengths = past.tolist()
    size = kc.size(1)
    if (
        offsets[0] != 0
        or offsets[-1] != q.size(0)
        or any(a > b for a, b in zip(offsets, offsets[1:]))
    ):
        raise ValueError("invalid query offsets")
    mask = _mask_view(mask)
    if mask is not None and (
        mask.device != q.device
        or mask.size(0) not in (1, past.numel())
        or mask.size(1) not in (1, q.size(1))
        or not 0 < mask.size(-1) <= pages.size(1) * size
        or not 0 < mask.size(-2) <= (q.size(0) if qs is not None else 1)
    ):
        raise ValueError("invalid request-local paged mask")
    pages_validated = False
    can_try_batched_decode = (
        qs is None
        and mask is None
        and window is None
        and dense is forward
        and not torch.is_grad_enabled()
        and q.device.type in ("cpu", "cuda")
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    )
    if can_try_batched_decode:
        if any(n < 0 or n + 1 > pages.size(1) * size for n in lengths):
            raise ValueError("request exceeds cache capacity")
        batch = len(lengths)
        max_len = max(lengths) + 1
        max_blocks = (max_len + size - 1) // size
        equal_len = lengths.count(lengths[0]) == batch
        try_strided = equal_len and lengths[0] > 0
        try_paged = q.device.type == "cuda" and (batch > 1 or max_len > 1)
        if (try_strided or try_paged) and not _has_cache_alias(q, k, v, kc, vc):
            page_rows = pages[:, :max_blocks].cpu()
            out = (
                _try_batched_decode(
                    q, kc, vc, k, v, page_rows, max_len, check_alias=False
                )
                if try_strided
                else None
            )
            if out is None and try_paged:
                active_vals, write_pages = _active_and_write_pages(
                    page_rows, lengths, size, equal_len
                )
                _validate_active_pages(active_vals, kc.size(0))
                pages_validated = True
                out = _try_batched_paged_decode(
                    q,
                    kc,
                    vc,
                    k,
                    v,
                    past,
                    pages,
                    lengths,
                    page_rows,
                    active_vals=active_vals,
                    write_pages=write_pages,
                    check_alias=False,
                )
            if out is not None:
                return out.reshape(original)

    slots = []
    for i, n in enumerate(lengths):
        length = n + offsets[i + 1] - offsets[i]
        if not pages_validated and (n < 0 or length > pages.size(1) * size):
            raise ValueError("request exceeds cache capacity")
        blocks = (length + size - 1) // size
        active = pages[i, :blocks]
        if not pages_validated and any(
            page < 0 or page >= kc.size(0) for page in active.tolist()
        ):
            raise ValueError("page index outside cache")
        pos = torch.arange(length, device=q.device)
        slots.append(active[pos // size].long() * size + pos % size)
    keys = kc.view(-1, *kc.shape[-2:])
    values = vc.view_as(keys)
    output = []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        sl = slots[i]
        keys[sl[lengths[i] :]] = k[start:end]
        values[sl[lengths[i] :]] = v[start:end]
        if start == end:
            output.append(q[start:end])
            continue
        row_causal = causal
        local = None
        if mask is not None or not _window_is_causal_only(
            end - start, sl.numel(), window, causal
        ):
            item = None
            if mask is not None:
                item = mask[:1] if mask.size(0) == 1 else mask[i : i + 1]
            allowed = window_visibility(
                end - start, sl.numel(), window, causal, q.device
            )[None, None]
            local = _packed_mask(item, allowed, end - start)
            row_causal = False
        # Any materialized mask (explicit or sliding window) needs the
        # reference entry: the optional accelerated dense call cannot take it.
        impl = forward if local is not None else dense
        output.append(
            impl(
                q[None, start:end],
                keys[sl][None],
                values[sl][None],
                local,
                row_causal,
            )[0]
        )

    return torch.cat(output).reshape(original)
