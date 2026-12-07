from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.backend import apply_rotary_emb, attention
from astrai.factory import BaseFactory
from astrai.model.components.conv import Conv1d
from astrai.model.components.gdn_ops import (
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_varlen,
    recurrent_gated_delta_rule_step,
)
from astrai.model.components.initialization import should_initialize
from astrai.model.components.linear import Linear
from astrai.model.components.mla_ops import (
    fold_output_projection,
    latent_attention,
    mla_absorb_step,
    mla_attention,
    split_kv_b_projection,
)
from astrai.model.components.norm import RMSNorm
from astrai.model.kv_cache import DecodeKVCache, KVCache


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    kv_cache: Optional[KVCache],
    layer_id: int,
    mask: Optional[Tensor],
    is_causal: bool,
    cu_seqlens: Optional[Tensor] = None,
    window: Optional[Tuple[int, int]] = None,
) -> Tensor:
    """Bind the model layer's cache metadata to the tensor-only attention call."""
    if kv_cache is None:
        if cu_seqlens is not None:
            shape = q.shape
            out = attention(
                q.reshape(-1, shape[-2], shape[-1]),
                k.reshape(-1, k.size(-2), k.size(-1)),
                v.reshape(-1, v.size(-2), v.size(-1)),
                cu_seqlens_q=cu_seqlens,
                is_causal=is_causal,
                # Forwarded, not dropped: the packed operator has no windowed
                # path yet and raises, which beats silently attending globally
                # in a model that was configured with a sliding window.
                window=window,
            )
            return out.view(shape)
        return attention(q, k, v, mask=mask, is_causal=is_causal, window=window)
    shape = q.shape
    k_cache, v_cache = kv_cache.layer(layer_id)
    cu_seqlens_q, workspace = None, (None, None, None)
    if isinstance(kv_cache, DecodeKVCache):
        workspace = (
            kv_cache.o_part,
            kv_cache.ml_part,
            kv_cache.output,
        )
    else:
        cu_seqlens_q = kv_cache.cu_seqlens_q
        if cu_seqlens_q is None and q.ndim == 3:
            batch = kv_cache.cache_seqlens.size(0)
            q, k, v = (t.unflatten(0, (batch, kv_cache.q_len)) for t in (q, k, v))
    out = attention(
        q,
        k,
        v,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=kv_cache.cache_seqlens,
        page_table=kv_cache.page_table,
        cu_seqlens_q=cu_seqlens_q,
        mask=mask,
        is_causal=is_causal,
        workspace=workspace,
        window=window,
    )
    return out.view(shape) if out.ndim != len(shape) else out


class AttnFactory(BaseFactory[nn.Module]):
    pass


@AttnFactory.register("gqa")
class GQA(nn.Module):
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
        sliding_window: Optional[int] = None,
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
        # A window counts the tokens a query may see, itself included; the
        # operator wants the (left, right) distance form.
        self.window = (
            None
            if not sliding_window or sliding_window <= 0
            else (sliding_window - 1, 0)
        )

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
            window=self.window,
        )
        sdqa_out = sdqa_out.reshape(*x.shape[:-1], self.n_heads * self.head_dim)

        if self.use_gated_attention:
            sdqa_out = sdqa_out * F.sigmoid(self.gate(x))

        out = self.o_proj(sdqa_out)
        return out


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

    # -- projections ------------------------------------------------------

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

    # -- training and prefill ---------------------------------------------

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

    # -- decode ------------------------------------------------------------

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


class GDNState(NamedTuple):
    """Inference state of one Gated DeltaNet layer.

    Attributes:
        conv: ``[B, conv_kernel_size - 1, C]`` — the trailing mixed q/k/v inputs
            the causal convolution still needs. The width follows the
            sglang/FLA convention (``width - 1``); HF stores ``width`` instead
            and the two are not interchangeable.
        recurrent: ``[B, HV, K, V]`` float32 — the delta-rule state matrix. Its
            shape is fixed, so decode memory does not grow with history.
    """

    conv: Tensor
    recurrent: Tensor


@AttnFactory.register("gdn")
class GDN(nn.Module):
    """Gated DeltaNet layer: chunked training forward plus recurrent inference.

    Training (:meth:`forward`) runs the chunked operator, whose sequential cost
    is O(T/64) rather than O(T). Inference runs through :meth:`prefill` and
    :meth:`decode_step`, which carry an explicit :class:`GDNState`; ``forward``
    rejects a KV cache because that cache is token-indexed K/V, not a recurrent
    matrix, and the state pool is not wired up yet.

    Position information comes from the recurrence and the local convolution, so
    ``rotary_emb`` is accepted for interface compatibility and ignored.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        gdn_num_key_heads: Optional[int] = None,
        gdn_num_value_heads: Optional[int] = None,
        gdn_key_head_dim: Optional[int] = None,
        gdn_value_head_dim: Optional[int] = None,
        gdn_conv_kernel_size: int = 4,
        norm_eps: float = 1e-6,
        n_layers: int = 1,
        **_,
    ):
        super().__init__()
        self.dim = dim
        self.n_key_heads = gdn_num_key_heads or n_heads
        self.n_value_heads = gdn_num_value_heads or n_heads
        self.key_dim = gdn_key_head_dim or dim // n_heads
        self.value_dim = gdn_value_head_dim or dim // n_heads
        self.conv_kernel_size = gdn_conv_kernel_size
        if self.n_value_heads % self.n_key_heads:
            raise ValueError(
                "gdn_num_value_heads must be divisible by gdn_num_key_heads"
            )
        if dim % n_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if min(self.n_key_heads, self.n_value_heads, self.key_dim, self.value_dim) < 1:
            raise ValueError(
                "Gated DeltaNet head counts and dimensions must be positive"
            )
        if self.conv_kernel_size < 1:
            raise ValueError("gdn_conv_kernel_size must be at least 1")

        q_size = self.n_key_heads * self.key_dim
        k_size = q_size
        v_size = self.n_value_heads * self.value_dim
        self.conv_channels = q_size + k_size + v_size
        self.conv_width = self.conv_kernel_size - 1
        self.q_proj = Linear(dim, q_size)
        self.k_proj = Linear(dim, k_size)
        self.v_proj = Linear(dim, v_size)
        self.conv = Conv1d(
            self.conv_channels,
            self.conv_channels,
            self.conv_kernel_size,
            groups=self.conv_channels,
            bias=False,
        )
        self.gate_proj = Linear(dim, self.n_value_heads)
        self.beta_proj = Linear(dim, self.n_value_heads)
        self.z_proj = Linear(dim, v_size)
        self.g_norm = RMSNorm(self.value_dim, norm_eps)
        self.A_log = nn.Parameter(torch.empty(self.n_value_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.n_value_heads))
        self.o_proj = Linear(v_size, dim, init_std=0.02 / (2 * n_layers) ** 0.5)
        self.reset_parameters()

    def reset_parameters(self):
        if not should_initialize():
            return
        # Qwen's parameterization: decay = exp(-exp(A_log) * softplus(a + dt_bias))
        # with A = exp(A_log) drawn from U(0, 16) and dt_bias = 1. The lower bound
        # is kept just above zero because log(0) is -inf.
        with torch.no_grad():
            self.A_log.uniform_(1e-3, 16.0).log_()
            self.dt_bias.fill_(1.0)

    # -- shared pieces ----------------------------------------------------

    def _mix_qkv(self, x: Tensor) -> Tensor:
        """Concatenated q/k/v projections feeding the local convolution."""
        return torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)

    def _share_key_heads(self, q: Tensor, k: Tensor):
        """Repeat key heads across value heads (Qwen uses 32 value : 16 key)."""
        repeat = self.n_value_heads // self.n_key_heads
        if repeat == 1:
            return q, k
        return q.repeat_interleave(repeat, dim=2), k.repeat_interleave(repeat, dim=2)

    def _split_qkv(self, mixed: Tensor, batch: int, seq_len: int):
        q_size = self.n_key_heads * self.key_dim
        v_size = self.n_value_heads * self.value_dim
        q, k, v = torch.split(mixed, (q_size, q_size, v_size), dim=-1)
        q = q.reshape(batch, seq_len, self.n_key_heads, self.key_dim)
        k = k.reshape(batch, seq_len, self.n_key_heads, self.key_dim)
        v = v.reshape(batch, seq_len, self.n_value_heads, self.value_dim)
        return (*self._share_key_heads(q, k), v)

    def _conv_input(self, mixed: Tensor, previous: Optional[Tensor]) -> Tensor:
        """Prefix the mixed q/k/v with the carried convolution context.

        ``previous`` always holds exactly ``conv_width`` rows, so the result is
        long enough for the convolution to return one output per input token.
        """
        if self.conv_width == 0:
            return mixed
        context = (
            mixed.new_zeros(mixed.shape[0], self.conv_width, mixed.shape[-1])
            if previous is None
            else previous
        )
        return torch.cat((context, mixed), dim=1)

    def _project_qkv(
        self,
        x: Tensor,
        previous: Optional[Tensor] = None,
        mixed: Optional[Tensor] = None,
    ):
        """Causal depthwise convolution over the mixed q/k/v, then the split.

        The convolution sees the three projections as one tensor, so it runs as
        a single depthwise pass rather than one per projection. Only the mixed
        tensor is convolved; q/k/v are already separate by the time the delta
        rule runs. ``mixed`` lets a caller that also needs the unconvolved
        projections (to carry the decode window) share one set of GEMMs.
        """
        mixed = self._mix_qkv(x) if mixed is None else mixed
        context = self._conv_input(mixed, previous)
        convolved = F.silu(self.conv(context.transpose(1, 2))).transpose(1, 2)
        return self._split_qkv(convolved, x.shape[0], x.shape[1])

    def _convolve_packed(self, mixed: Tensor, offsets) -> Tensor:
        """Convolve packed documents one at a time, then restore the packing.

        A single pass over the packed axis would let each document's first
        ``conv_kernel_size - 1`` tokens see the previous document's tail, which
        is the one place a document boundary is not already handled by the
        recurrence. Each segment is prefixed with zeros instead, exactly as a
        document starting at position zero would be.
        """
        pieces = [
            F.silu(
                self.conv(self._conv_input(mixed[:, start:end], None).transpose(1, 2))
            ).transpose(1, 2)
            for start, end in zip(offsets, offsets[1:])
            if end > start
        ]
        if not pieces:
            return mixed[:, :0]
        return torch.cat(pieces, dim=1)

    def _gates(self, x: Tensor):
        """Log-space decay ``g`` and write gate ``beta``, per value head, fp32."""
        log_decay = -self.A_log.float().exp() * F.softplus(
            self.gate_proj(x).float() + self.dt_bias.float()
        )
        return log_decay, torch.sigmoid(self.beta_proj(x).float())

    def _finalize(self, core: Tensor, z: Tensor) -> Tensor:
        """Per-head gated RMSNorm (silu gate), then the output projection."""
        core = core.reshape(*core.shape[:2], self.n_value_heads, self.value_dim)
        core = self.g_norm(core) * F.silu(z.reshape_as(core))
        return self.o_proj(core.flatten(start_dim=-2))

    def _next_conv_window(self, mixed: Tensor, previous: Optional[Tensor]) -> Tensor:
        """Trailing ``conv_width`` mixed inputs, left-padded if still too short."""
        batch = mixed.shape[0]
        history = mixed if previous is None else torch.cat((previous, mixed), dim=1)
        if history.shape[1] < self.conv_width:
            short = self.conv_width - history.shape[1]
            history = torch.cat(
                (history.new_zeros(batch, short, history.shape[-1]), history), dim=1
            )
        if self.conv_width == 0:
            return history[:, :0]
        return history[:, -self.conv_width :].contiguous()

    def _padding_mask(self, x: Tensor, attn_mask: Optional[Tensor]):
        """Validate the recurrent layer's 2-D boolean right-padding mask."""
        if attn_mask is None:
            return None
        if attn_mask.ndim != 2 or attn_mask.dtype != torch.bool:
            raise ValueError("Gated DeltaNet requires a boolean 2D padding mask")
        valid = attn_mask
        if valid.shape != x.shape[:2]:
            raise ValueError(
                "Gated DeltaNet padding mask must match batch and sequence dimensions"
            )
        if valid.shape[1] > 1 and (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("Gated DeltaNet supports right padding only")
        return valid

    # -- training ---------------------------------------------------------

    def forward(
        self,
        x: Tensor,
        rotary_emb: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        is_causal: bool = True,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        if kv_cache is not None:
            raise NotImplementedError(
                "Gated DeltaNet inference state is not wired into the paged cache; call "
                "prefill()/decode_step() with a GDNState instead"
            )
        if x.ndim != 3:
            raise ValueError(
                "Gated DeltaNet expects training inputs with shape [batch, seq, hidden]"
            )
        if cu_seqlens is not None:
            # Packed documents reset the recurrence at their boundaries, which
            # the dense state carry cannot express; the operator gathers the
            # segments into a padded batch instead. The convolution resets with
            # them, so no window reaches across a boundary.
            if attn_mask is not None:
                raise ValueError("cu_seqlens cannot be combined with a padding mask")
            offsets = cu_seqlens.tolist()
            mixed = self._mix_qkv(x)
            q, k, v = self._split_qkv(
                self._convolve_packed(mixed, offsets), x.shape[0], x.shape[1]
            )
            log_decay, beta = self._gates(x)
            core, _ = chunk_gated_delta_rule_varlen(q, k, v, log_decay, beta, offsets)
            return self._finalize(core, self.z_proj(x))
        valid = self._padding_mask(x, attn_mask)
        q, k, v = self._project_qkv(x)
        log_decay, beta = self._gates(x)
        # Right padding has no later valid tokens, so updates on padded rows
        # cannot affect valid outputs. Zero padded outputs for the caller.
        core, _ = chunk_gated_delta_rule(q, k, v, log_decay, beta)
        if valid is not None:
            core = core * valid[:, :, None, None].to(core.dtype)
        return self._finalize(core, self.z_proj(x))

    # -- inference --------------------------------------------------------

    def init_state(
        self,
        batch: int,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> GDNState:
        """Zero state for ``batch`` sequences.

        ``dtype`` is the activation dtype: the convolution window follows it so
        decode reproduces the batch path's convolution, while the recurrent
        matrix is always float32.
        """
        return GDNState(
            conv=torch.zeros(
                batch, self.conv_width, self.conv_channels, dtype=dtype, device=device
            ),
            recurrent=torch.zeros(
                batch,
                self.n_value_heads,
                self.key_dim,
                self.value_dim,
                dtype=torch.float32,
                device=device,
            ),
        )

    def prefill(self, x: Tensor, state: Optional[GDNState] = None, cu_seqlens=None):
        """Chunked evaluation of a prompt. Returns ``(output, GDNState)``.

        Padding is rejected rather than ignored: pad rows would be folded into
        the returned state. Packed documents pass ``cu_seqlens`` instead, which
        makes every segment start from a zero state and returns one state row
        per document (flattened ``document x batch`` order, so document ``d`` of
        batch row ``b`` is at ``b * documents + d``).
        """
        if x.ndim != 3:
            raise ValueError("Gated DeltaNet prefill expects [batch, seq, hidden]")
        if cu_seqlens is not None:
            if state is not None:
                raise ValueError(
                    "packed prefill starts every document from a zero state"
                )
            return self._prefill_packed(x, cu_seqlens)
        previous_conv = None if state is None else state.conv
        mixed = self._mix_qkv(x)
        q, k, v = self._project_qkv(x, previous_conv, mixed)
        log_decay, beta = self._gates(x)
        core, recurrent = chunk_gated_delta_rule(
            q,
            k,
            v,
            log_decay,
            beta,
            initial_state=None if state is None else state.recurrent,
            output_final_state=True,
        )
        return self._finalize(core, self.z_proj(x)), GDNState(
            conv=self._next_conv_window(mixed, previous_conv),
            recurrent=recurrent,
        )

    def _prefill_packed(self, x: Tensor, cu_seqlens):
        """Packed prompt: independent recurrences, one state row per document."""
        offsets = [int(offset) for offset in cu_seqlens]
        if len(offsets) < 2:
            raise ValueError("cu_seqlens must carry at least one segment")
        mixed = self._mix_qkv(x)
        q, k, v = self._split_qkv(
            self._convolve_packed(mixed, offsets), x.shape[0], x.shape[1]
        )
        log_decay, beta = self._gates(x)
        core, recurrent = chunk_gated_delta_rule_varlen(
            q,
            k,
            v,
            log_decay,
            beta,
            offsets,
            output_final_state=True,
        )
        windows = torch.stack(
            [
                self._next_conv_window(mixed[:, start:end], None)
                for start, end in zip(offsets, offsets[1:])
            ],
            dim=1,
        )
        return self._finalize(core, self.z_proj(x)), GDNState(
            # [B, documents, ...] flattened in the same order as the states.
            conv=windows.flatten(0, 1).contiguous(),
            recurrent=recurrent.flatten(0, 1).contiguous(),
        )

    def decode_step(self, x: Tensor, state: Optional[GDNState] = None):
        """One token per sequence. ``x`` is ``[B, 1, hidden]``.

        Returns ``(output [B, 1, hidden], GDNState)``. ``state=None`` starts from
        zeros, so decoding from scratch matches ``prefill`` on the same tokens.
        """
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(
                "Gated DeltaNet decode_step expects exactly one token per sequence"
            )
        if state is None:
            state = self.init_state(x.shape[0], dtype=x.dtype, device=x.device)
        mixed = self._mix_qkv(x)
        window = self._conv_input(mixed, state.conv)
        convolved = F.silu(self.conv(window.transpose(1, 2))).transpose(1, 2)
        q, k, v = self._split_qkv(convolved, x.shape[0], 1)
        log_decay, beta = self._gates(x)
        core, recurrent = recurrent_gated_delta_rule_step(
            q[:, 0], k[:, 0], v[:, 0], log_decay[:, 0], beta[:, 0], state.recurrent
        )
        return (
            self._finalize(core.unsqueeze(1), self.z_proj(x)),
            GDNState(
                conv=self._next_conv_window(mixed, state.conv), recurrent=recurrent
            ),
        )
