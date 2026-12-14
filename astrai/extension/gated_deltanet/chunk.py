"""Chunked Gated DeltaNet dispatch (family "gdn").

The delta rule has one published definition and two ways to evaluate it:

``torch`` is the in-tree float32 reference — L2-normalize q/k, run the
WY/UT-transform with dense matmuls, carry one state per chunk.
``cuda`` takes the prepared tensors from
:func:`astrai.extension.gated_deltanet.chunk.gdn_fwd`, which folds the normalization, the
token-major to head-major transpose and the per-chunk gate scan into two
launches. Done with torch, those three steps alone are 53% of the operator's
wall clock at T=2048.

Both run :func:`chunk_from_prepared`, so the kernel only changes how the inputs
arrive, never the arithmetic. That is also what makes the kernel path testable
without the kernel: the preparation can be replayed in torch.

Layout: ``q/k/v`` are ``[B, T, H, D]`` in the caller's dtype, ``g/beta`` are
``[B, T, H]``. Everything past preparation is head-major float32.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.runtime import (
    Backend,
    Dispatcher,
    is_available,
    needs_backward,
    require_op,
)

_gdn_fwd_op = require_op("gated_deltanet", "gated_deltanet_fwd")


def gdn_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    eps: float = 1e-6,
    chunk: int = 64,
):
    """Normalize, transpose and gate-scan in one pass (the forward's preparation)."""
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.stride(1) != 1:
            raise ValueError(
                f"{name} must carry the projection layout (token axis contiguous), "
                f"got strides {tuple(tensor.stride())}"
            )
    for name, tensor in (("g", g), ("beta", beta)):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    return _gdn_fwd_op(q, k, v, g, beta, eps, chunk)


_cuda_prepare = gdn_fwd

#: Tokens per chunk for the training/prefill operator; the kernels use 64.
DEFAULT_CHUNK_SIZE = 64

#: Window the preparation kernel scans the gate in.
_PREP_CHUNK = 64
#: Wider window the prepared tensors are refolded into before the body runs.
_BODY_CHUNK = 128


def l2norm(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """L2 normalization with eps inside the sqrt, matching FLA's ``l2norm``."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _to_heads_fp32(x: Tensor) -> Tensor:
    """[B, T, H, ...] -> contiguous float32 [B, H, T, ...]."""
    return x.transpose(1, 2).contiguous().float()


def _from_heads(x: Tensor, dtype: torch.dtype) -> Tensor:
    """[B, H, T, ...] -> contiguous ``dtype`` [B, T, H, ...]."""
    return x.transpose(1, 2).contiguous().to(dtype)


def _normalize_and_scale(query: Tensor, key: Tensor) -> Tuple[Tensor, Tensor]:
    """L2-normalize both, then scale q by 1/sqrt(K). Order matches the reference:
    the scale is applied to the normalized query, not before."""
    query, key = l2norm(query), l2norm(key)
    return query * (key.shape[-1] ** -0.5), key


def _body_operands(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int,
    g_scanned: bool,
):
    """WY/UT transform and the chunk-invariant operands the body consumes.

    Returns ``(q_gate, attn, k_gate, value, k_cumdecay, g, total)``. Everything is
    head-major float32 and shaped ``[B, H, C, chunk, *]`` except the gate, which is
    ``[B, H, C, chunk]``. ``value``/``k_cumdecay`` are the two right-hand sides of
    the triangular solve, i.e. the chunk's write and its cumulative decay.
    """
    batch, heads, seq_len, key_dim = key.shape
    value_dim = value.shape[-1]
    query = query * (key_dim**-0.5)

    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad:
        query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
        beta = F.pad(beta, (0, pad))
        # A zero-padded gate is inert only when the body still scans it: the
        # cumsum then keeps the last live value across the padding. A gate the
        # kernel already scanned is *not* rescanned, so zeros would make the
        # last chunk carry ``exp(0)`` instead of the gate's own decay and the
        # returned state would be off by that factor. Repeat the last value.
        g = (
            torch.cat((g, g[..., -1:].expand(*g.shape[:-1], pad)), dim=-1)
            if g_scanned
            else F.pad(g, (0, pad))
        )
    total = seq_len + pad
    num_chunks = total // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = (
        x.reshape(batch, heads, num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    )
    g = g.reshape(batch, heads, num_chunks, chunk_size)

    # Padded rows carry g = 0 and beta = 0, so they neither decay the state nor
    # contribute a write: the final state is identical to the unpadded run.
    if not g_scanned:
        g = g.cumsum(dim=-1)
    # e^(G_i - G_j) for i >= j, zero above the diagonal.
    decay_mask = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril()
    upper = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=0,
    )

    # UT transform: solve (I - M) Y = [v_beta | k_beta * e^g] with M the strictly
    # lower decayed key correlation. One batched triangular solve replaces the
    # row-at-a-time forward substitution (chunk_size - 1 Python iterations, each
    # cloning two slices), so the sequential depth stays inside cuBLAS instead of
    # the autograd graph. The solve is exact; it is the same inverse the
    # substitution builds, applied to both right-hand sides at once.
    lower = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(upper, 0)
    identity = torch.eye(chunk_size, dtype=lower.dtype, device=lower.device)
    rhs = torch.cat((v_beta, k_beta * g.exp().unsqueeze(-1)), dim=-1)
    solved = torch.linalg.solve_triangular(
        identity - lower, rhs, upper=False, unitriangular=True
    )
    value, k_cumdecay = solved.split((value_dim, key_dim), dim=-1)

    # Chunk-invariant operands: the intra-chunk scores and the gate-scaled K/V
    # terms do not depend on the running state.
    attn = (query @ key.transpose(-1, -2)) * decay_mask
    q_gate = query * g.exp().unsqueeze(-1)
    k_gate = (key * (g[..., -1:] - g).exp().unsqueeze(-1)).transpose(-1, -2)
    return q_gate, attn, k_gate, value, k_cumdecay, g, total


def chunk_from_prepared(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    out_dtype: torch.dtype = torch.float32,
    g_scanned: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Run the chunked delta rule over head-major float32 inputs.

    ``query``/``key`` must already be L2-normalized and *unscaled*: the
    ``1/sqrt(K)`` scale is applied here, once, so a kernel that normalizes but
    does not scale cannot disagree with the reference.

    Args:
        query/key/value: ``[B, H, T, D]`` float32.
        g: ``[B, H, T]`` float32 log decay. When ``g_scanned`` it is taken as the
            chunk-local cumsum already, which is what the preparation kernel
            returns; it must carry the real token length, the body pads it back.
        beta: ``[B, H, T]`` float32 write gate.
        chunk_size: tokens per chunk; any positive divisor gives the same result.
        initial_state: ``[B, H, K, V]`` float32 state to continue from.
        output_final_state: also return the state after the last token.
        out_dtype: dtype of the returned output.

    Returns:
        ``(output [B, T, H, V] in ``out_dtype``, final_state or None)``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    seq_len = key.shape[2]
    q_gate, attn, k_gate, value, k_cumdecay, g, total = _body_operands(
        query, key, value, g, beta, chunk_size, g_scanned
    )
    batch, heads, value_dim = value.shape[0], value.shape[1], value.shape[-1]
    key_dim = k_cumdecay.shape[-1]
    num_chunks = total // chunk_size

    state = (
        torch.zeros(
            batch,
            heads,
            key_dim,
            value_dim,
            dtype=value.dtype,
            device=value.device,
        )
        if initial_state is None
        else initial_state.to(value)
    )
    output = torch.empty_like(value)
    for i in range(num_chunks):
        v_new = value[:, :, i] - k_cumdecay[:, :, i] @ state
        output[:, :, i] = q_gate[:, :, i] @ state + attn[:, :, i] @ v_new
        state = state * g[:, :, i, -1, None, None].exp() + k_gate[:, :, i] @ v_new

    output = output.reshape(batch, heads, total, value_dim)[:, :, :seq_len]
    return _from_heads(output, out_dtype), (state if output_final_state else None)


def _torch_chunked(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Reference path: prepare with torch, then run the shared body."""
    q_hat, k_hat, v_hat = (_to_heads_fp32(x) for x in (query, key, value))
    g_hat, beta_hat = (_to_heads_fp32(x) for x in (g, beta))
    return chunk_from_prepared(
        l2norm(q_hat),
        l2norm(k_hat),
        v_hat,
        g_hat,
        beta_hat,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        out_dtype=query.dtype,
    )


def _cuda_chunked(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Kernel path: take the kernel's prepared tensors into the same body.

    The kernel returns bf16 for q/k/v and the gate scan at the requested width.
    The body is ~1.5x faster at 128 tokens per chunk (half the serial chunk
    updates, larger matmuls), so the wide window is requested whenever the
    sequence allows it.
    """
    seq_len = query.shape[1]
    width = (
        _BODY_CHUNK
        if chunk_size == _PREP_CHUNK and seq_len % _BODY_CHUNK == 0
        else chunk_size
    )
    q_hat, k_hat, v_hat, g_hat, beta_hat = _cuda_prepare(
        query, key, value, g, beta, 1e-6, width
    )
    trimmed = (
        t.float()[:, :, :seq_len] for t in (q_hat, k_hat, v_hat, g_hat, beta_hat)
    )
    q_hat, k_hat, v_hat, g_hat, beta_hat = trimmed
    return chunk_from_prepared(
        q_hat,
        k_hat,
        v_hat,
        g_hat,
        beta_hat,
        chunk_size=width,
        initial_state=initial_state,
        output_final_state=output_final_state,
        out_dtype=query.dtype,
        g_scanned=True,
    )


def _cuda_capable(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
) -> bool:
    seq = query.size(1) if query.dim() == 4 else 0
    return (
        query.is_cuda
        and all(t.device == query.device for t in (key, value, g, beta))
        and (initial_state is None or initial_state.device == query.device)
        and query.dtype == key.dtype == value.dtype
        and query.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and g.dtype == torch.float32
        and beta.dtype == torch.float32
        and not needs_backward(query, key, value, g, beta, initial_state)
        and (
            chunk_size == _PREP_CHUNK
            or (chunk_size == _BODY_CHUNK and seq % _BODY_CHUNK == 0)
        )
        and key.shape[-1] == 128
        and query.dim() == 4
        and query.shape == key.shape == value.shape
        and g.shape == beta.shape == query.shape[:3]
        and query.size(0) > 0
        and seq > 0
        and query.size(2) > 0
        and seq % 64 == 0
        and query.numel() <= 2**31 - 1
        and all(
            t.stride(1) == 1 and t.stride(3) == seq and t.stride(2) == seq * 128
            for t in (query, key, value)
        )
        and g.is_contiguous()
        and beta.is_contiguous()
        and is_available("gated_deltanet")
    )


gdn_dispatcher = Dispatcher(
    "gdn_chunk",
    (
        Backend("cuda", _cuda_chunked, _cuda_capable),
        Backend("torch", _torch_chunked),
    ),
    family="gdn",
)


def gdn_chunk(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Chunked (WY/UT-transform) delta rule over one dense batch."""
    if query.dim() != 4 or g.dim() != 3:
        raise ValueError("gdn expects [B, T, H, D] tokens and [B, T, H] gates")
    options = dict(
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
    )
    selected = gdn_dispatcher.select(query, key, value, g, beta, **options)
    return selected(query, key, value, g, beta, **options)


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "chunk_from_prepared",
    "gdn_chunk",
    "gdn_dispatcher",
    "gdn_fwd",
    "l2norm",
]
