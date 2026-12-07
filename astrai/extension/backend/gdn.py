"""Chunked Gated DeltaNet dispatch (family "gdn").

The delta rule has one published definition and two ways to evaluate it:

``torch`` is the in-tree float32 reference — L2-normalize q/k, run the
WY/UT-transform with dense matmuls, carry one state per chunk.
``cuda`` takes the prepared tensors from
:func:`astrai.extension.kernel.gdn.gdn_fwd`, which folds the normalization, the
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

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.kernel.gdn import gdn_fwd as _cuda_prepare
from astrai.extension.kernel.gdn import gdn_step as _cuda_step_kernel
from astrai.extension.runtime.loader import is_available
from astrai.extension.runtime.operation import (
    ExplicitSelectionError,
    OpDispatcher,
    OpSpec,
)

#: Tokens per chunk for the training/prefill operator; the kernels use 64.
DEFAULT_CHUNK_SIZE = 64

#: Key widths the fused decode step supports; the kernel stages one column tile.
_MAX_STEP_KEY_DIM = 128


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
    output = torch.zeros_like(value)
    for i in range(num_chunks):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_i = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_new = v_i - k_cumdecay[:, :, i] @ state
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ state
        output[:, :, i] = attn_inter + attn_i @ v_new
        state = (
            state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(
                -1, -2
            )
            @ v_new
        )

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

    The kernel returns bf16 for q/k/v and pads the token axis to a multiple of
    ``chunk``. Both are normalized here: widen to the body's float32 contract and
    drop the padding, which the body adds back with inert rows. The gate is
    already the chunk-local cumsum, so it must not be scanned twice.
    """
    seq_len = query.shape[1]
    q_hat, k_hat, v_hat, g_hat, beta_hat = _cuda_prepare(
        query, key, value, g, beta, 1e-6, chunk_size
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
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        out_dtype=query.dtype,
        g_scanned=True,
    )


@dataclass(frozen=True)
class GDNSpec(OpSpec):
    """What a candidate implementation has to accept."""

    chunk_size: int
    seq_len: int
    head_dim: int
    value_dim: int
    has_initial_state: bool
    output_final_state: bool

    @property
    def operation(self) -> str:
        return "gdn"


class GDNDispatcher(OpDispatcher[GDNSpec]):
    @property
    def operation(self) -> str:
        return "gdn"

    def build_spec(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        g: Tensor,
        beta: Tensor,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        initial_state: Optional[Tensor] = None,
        output_final_state: bool = False,
    ) -> GDNSpec:
        return GDNSpec(
            device=query.device,
            dtype=query.dtype,
            phase="train" if torch.is_grad_enabled() else "infer",
            needs_backward=torch.is_grad_enabled()
            and any(t.requires_grad for t in (query, key, value)),
            chunk_size=chunk_size,
            seq_len=query.shape[1],
            head_dim=key.shape[-1],
            value_dim=value.shape[-1],
            has_initial_state=initial_state is not None,
            output_final_state=output_final_state,
        )

    def select(
        self,
        spec: GDNSpec,
        choice: Any,
        origin: str,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        g: Tensor,
        beta: Tensor,
        **_: Any,
    ):
        if choice == "torch" or choice is _torch_chunked:
            return _torch_chunked
        if choice is None or choice == "cuda" or choice is _cuda_chunked:
            capable = _cuda_capable(spec, query, key, value, g, beta)
            if capable:
                return _cuda_chunked
            if choice is not None and origin in ("explicit", "context"):
                raise ExplicitSelectionError(
                    "Explicitly-set gdn cuda cannot handle this call"
                )
            return _torch_chunked
        if callable(choice):
            supports = getattr(choice, "supports_call", None)
            if supports is None or supports(spec):
                return choice
            if origin in ("explicit", "context"):
                raise ExplicitSelectionError(
                    "Explicitly-set gdn implementation cannot handle this call"
                )
            return _torch_chunked
        if origin in ("explicit", "context"):
            raise ValueError(f"Unknown gdn implementation: {choice!r}")
        return _torch_chunked


def _cuda_capable(
    spec: GDNSpec,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
) -> bool:
    """Whether the preparation kernel accepts this call.

    Mirrors every ``TORCH_CHECK`` in ``csrc/gated_deltanet/gated_deltanet_fwd.cu``:
    forward-only, bf16 Q/K/V of matching shape with ``D == 128`` and exact
    ``[B, H, D, T]`` memory strides, fp32 contiguous gates, ``chunk == 64``,
    and ``seq_len`` a positive multiple of 64.
    """
    seq = spec.seq_len
    return (
        spec.device.type == "cuda"
        and query.device == key.device == value.device == g.device == beta.device
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and beta.dtype == torch.float32
        and not spec.needs_backward
        and spec.chunk_size == 64
        and spec.head_dim == 128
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


def delta_rule_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One token of the delta rule, in float32, on already-normalized inputs.

    This is the definition the chunked operator and the decode kernel are each
    checked against. The caller owns the normalization, so the full-sequence
    reference does it once for the whole sequence instead of once per token.
    Einsum keeps the ``[B, H, K, V]`` products out of memory, which is what a
    caller running one token at a time cares about.
    """
    decayed = state * g.exp().unsqueeze(-1).unsqueeze(-1)
    prediction = torch.einsum("bhkv,bhk->bhv", decayed, key)
    delta = (value - prediction) * beta.unsqueeze(-1)
    new_state = decayed + torch.einsum("bhk,bhv->bhkv", key, delta)
    return torch.einsum("bhkv,bhk->bhv", new_state, query), new_state


def _torch_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Reference decode step: normalize in torch, then run the shared update."""
    dtype = query.dtype
    query, key = _normalize_and_scale(query.float(), key.float())
    output, new_state = delta_rule_step(
        query, key, value.float(), g.float(), beta.float(), state
    )
    return output.to(dtype), new_state


def _cuda_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Kernel decode step: one launch, and the state crosses HBM once each way.

    The kernel folds the two L2 norms, the ``1/sqrt(K)`` scale and the whole
    update into a single launch, so no intermediate ``[B, H, K, V]`` tensor is
    ever materialized.
    """
    return _cuda_step_kernel(query, key, value, g, beta, state, query.shape[-1] ** -0.5)


@dataclass(frozen=True)
class GDNStepSpec(OpSpec):
    """What a candidate decode-step implementation has to accept."""

    key_dim: int
    value_dim: int
    batch_heads: int

    @property
    def operation(self) -> str:
        return "gdn"


class GDNStepDispatcher(OpDispatcher[GDNStepSpec]):
    @property
    def operation(self) -> str:
        return "gdn"

    def build_spec(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        g: Tensor,
        beta: Tensor,
        state: Tensor,
    ) -> GDNStepSpec:
        return GDNStepSpec(
            device=query.device,
            dtype=query.dtype,
            phase="train" if torch.is_grad_enabled() else "infer",
            needs_backward=torch.is_grad_enabled()
            and any(t.requires_grad for t in (query, key, value, state)),
            key_dim=query.shape[-1],
            value_dim=value.shape[-1],
            batch_heads=query.shape[0] * query.shape[1],
        )

    def select(
        self,
        spec: GDNStepSpec,
        choice: Any,
        origin: str,
        *tensors: Tensor,
        **_: Any,
    ):
        if choice == "torch" or choice is _torch_step:
            return _torch_step
        if choice is None or choice == "cuda" or choice is _cuda_step:
            if _step_cuda_capable(spec, *tensors):
                return _cuda_step
            if choice is not None and origin in ("explicit", "context"):
                raise ExplicitSelectionError(
                    "Explicitly-set gdn cuda cannot handle this decode step"
                )
            return _torch_step
        if callable(choice):
            supports = getattr(choice, "supports_call", None)
            if supports is None or supports(spec):
                return choice
            if origin in ("explicit", "context"):
                raise ExplicitSelectionError(
                    "Explicitly-set gdn implementation cannot handle this decode step"
                )
            return _torch_step
        if origin in ("explicit", "context"):
            raise ValueError(f"Unknown gdn implementation: {choice!r}")
        return _torch_step


def _step_cuda_capable(spec: GDNStepSpec, *tensors: Tensor) -> bool:
    """Whether the fused step kernel accepts this call.

    It is forward-only (it returns plain tensors, with no autograd node), covers
    the three activation dtypes the model layer produces, and binds key widths
    up to the shared-memory budget of one column tile.
    """
    return (
        spec.device.type == "cuda"
        and spec.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and not spec.needs_backward
        and 1 <= spec.key_dim <= _MAX_STEP_KEY_DIM
        and spec.value_dim >= 1
        and all(t.is_contiguous() for t in tensors)
        and is_available("gated_deltanet")
    )


_gdn_step_dispatcher = GDNStepDispatcher()


def gdn_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> Tuple[Tensor, Tensor]:
    """One token of the delta rule with the state carried by the caller.

    Args:
        query/key: ``[B, H, K]`` in the caller's dtype. Both are normalized
            inside the operator, so callers pass the raw projections.
        value: ``[B, H, V]``. ``g``: ``[B, H]`` log decay, ``beta``: ``[B, H]``
            write gate.
        state: ``[B, H, K, V]`` float32. It is read, never modified: a decode
            loop feeds the returned state back in.

    Returns:
        ``(output [B, H, V] in the input dtype, new_state fp32)``.
    """
    if query.dim() != 3 or g.dim() != 2:
        raise ValueError("a decode step takes [B, H, D] tokens and [B, H] gates")
    if state.dtype != torch.float32:
        raise ValueError(f"the recurrent state must be float32, got {state.dtype}")
    selected = _gdn_step_dispatcher.dispatch(query, key, value, g, beta, state)
    return selected(query, key, value, g, beta, state)


_gdn_dispatcher = GDNDispatcher()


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
    """Chunked (WY/UT-transform) delta rule over one dense batch.

    Args:
        query/key/value: ``[B, T, H, D]``; the kernel path wants the projection
            layout (token axis contiguous), which is what the layer produces.
        g/beta: ``[B, T, H]``.
        chunk_size: tokens per chunk; the kernels use 64.
        initial_state: ``[B, H, K, V]`` float32 state to continue from.
        output_final_state: also return the state after the last token.

    Returns:
        ``(output [B, T, H, V], final_state [B, H, K, V] float32 or None)``.

    Packed documents are a separate composition: gather the segments into a
    padded batch and call this operator once, which is what
    :func:`astrai.model.components.gdn_ops.chunk_gated_delta_rule_varlen` does.
    """
    if query.dim() != 4 or g.dim() != 3:
        raise ValueError("gdn expects [B, T, H, D] tokens and [B, T, H] gates")
    options = dict(
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
    )
    selected = _gdn_dispatcher.dispatch(query, key, value, g, beta, **options)
    return selected(query, key, value, g, beta, **options)


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "GDNDispatcher",
    "GDNSpec",
    "GDNStepDispatcher",
    "GDNStepSpec",
    "chunk_from_prepared",
    "delta_rule_step",
    "gdn_chunk",
    "gdn_step",
]
