"""Gated DeltaNet (GDN) linear-attention layer and recurrent state."""

from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.config.model_config import TransformerConfig
from astrai.extension.gated_deltanet import gdn_chunk, gdn_chunk_varlen, gdn_step
from astrai.model.components.attention.common import AttnFactory, BaseAttention
from astrai.model.components.conv import Conv1d
from astrai.model.components.initialization import should_initialize
from astrai.model.components.linear import Linear
from astrai.model.components.norm import RMSNorm
from astrai.model.kv_cache import DecodeKVCache, KVCache, PrefillKVCache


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
class GDN(BaseAttention):
    """Gated DeltaNet layer: chunked training forward plus recurrent inference.

    Training (:meth:`forward` without cache) runs the chunked operator, whose
    sequential cost is O(T/64) rather than O(T). Cached inference routes through
    slot-indexed :class:`RecurrentStateStorage` attached to ``kv_cache``, while
    standalone callers may still invoke :meth:`prefill` and :meth:`decode_step`
    directly with an explicit :class:`GDNState`.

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
        layer_id: int = 0,
        **kwargs,
    ):
        super().__init__()
        self.layer_id = layer_id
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

    @classmethod
    def from_config(cls, config: TransformerConfig, layer_id: int) -> "GDN":
        attention = config.attention
        gdn = attention.gdn
        return cls(
            dim=config.hidden_size,
            n_heads=attention.num_heads,
            gdn_num_key_heads=gdn.num_key_heads,
            gdn_num_value_heads=gdn.num_value_heads,
            gdn_key_head_dim=gdn.key_head_dim,
            gdn_value_head_dim=gdn.value_head_dim,
            gdn_conv_kernel_size=gdn.conv_kernel_size,
            norm_eps=config.rms_norm_eps,
            n_layers=config.num_hidden_layers,
            layer_id=layer_id,
        )

    def _mix_qkv(self, x: Tensor) -> Tensor:
        """Concatenated q/k/v projections feeding the local convolution."""
        return torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)

    def _share_key_heads(self, q: Tensor, k: Tensor):
        """Repeat key heads across value heads (Qwen uses 32 value : 16 key).

        The repeat runs on the head-major view and the result is permuted back,
        so q/k keep the projection layout (token axis contiguous). Repeating on
        the ``[B, T, H, D]`` view would materialize a plain contiguous tensor and
        silently drop the kernel path, whose entry check requires that layout.
        """
        repeat = self.n_value_heads // self.n_key_heads
        if repeat == 1:
            return q, k

        def expand(x: Tensor) -> Tensor:
            head_major = x.permute(0, 2, 3, 1)  # [B, H, D, T], T contiguous
            widened = head_major.repeat_interleave(repeat, dim=1).contiguous()
            return widened.permute(0, 3, 1, 2)  # [B, T, repeat * H, D]

        return expand(q), expand(k)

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
            return self._forward_cached(x, kv_cache)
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
            core, _ = gdn_chunk_varlen(q, k, v, log_decay, beta, offsets)
            return self._finalize(core, self.z_proj(x))
        valid = self._padding_mask(x, attn_mask)
        q, k, v = self._project_qkv(x)
        log_decay, beta = self._gates(x)
        # Right padding has no later valid tokens, so updates on padded rows
        # cannot affect valid outputs. Zero padded outputs for the caller.
        core, _ = gdn_chunk(q, k, v, log_decay, beta)
        if valid is not None:
            core = core * valid[:, :, None, None].to(core.dtype)
        return self._finalize(core, self.z_proj(x))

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
        core, recurrent = gdn_chunk(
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
        core, recurrent = gdn_chunk_varlen(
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
        core, recurrent = gdn_step(
            q[:, 0], k[:, 0], v[:, 0], log_decay[:, 0], beta[:, 0], state.recurrent
        )
        return (
            self._finalize(core.unsqueeze(1), self.z_proj(x)),
            GDNState(
                conv=self._next_conv_window(mixed, state.conv), recurrent=recurrent
            ),
        )

    def _forward_cached(self, x: Tensor, kv_cache: KVCache) -> Tensor:
        """Execute prefill or decode against slot-indexed recurrent state buffers."""
        if (
            not isinstance(kv_cache, (PrefillKVCache, DecodeKVCache))
            or kv_cache.req_indices is None
        ):
            raise ValueError(
                "Gated DeltaNet cached forward requires a KVCache with recurrent state storage and request slot indices"
            )
        slots = kv_cache.req_indices
        conv_pool, rec_pool = kv_cache.layer(self.layer_id)
        prev_conv = conv_pool.index_select(0, slots)
        prev_rec = rec_pool.index_select(0, slots)

        if isinstance(kv_cache, DecodeKVCache):
            squeezed = x.ndim == 2
            x_step = x.unsqueeze(1) if squeezed else x
            out, next_state = self.decode_step(
                x_step, GDNState(conv=prev_conv, recurrent=prev_rec)
            )
            conv_pool.index_copy_(0, slots, next_state.conv)
            rec_pool.index_copy_(0, slots, next_state.recurrent)
            return out.squeeze(1) if squeezed else out

        if kv_cache.cu_seqlens_q is None:
            batch = slots.size(0)
            squeezed = x.ndim == 2
            if squeezed:
                q_len = kv_cache.q_len or (x.size(0) // batch)
                x_batched = x.unflatten(0, (batch, q_len))
            else:
                x_batched = x
            out, next_state = self.prefill(
                x_batched, state=GDNState(conv=prev_conv, recurrent=prev_rec)
            )
            conv_pool.index_copy_(0, slots, next_state.conv)
            rec_pool.index_copy_(0, slots, next_state.recurrent)
            return out.flatten(0, 1) if squeezed else out

        return self._forward_prefill_packed(
            x,
            kv_cache.cu_seqlens_q,
            slots,
            conv_pool,
            rec_pool,
            prev_conv,
            prev_rec,
        )

    def _forward_prefill_packed(
        self,
        x: Tensor,
        cu_seqlens_q: Tensor,
        slots: Tensor,
        conv_pool: Tensor,
        rec_pool: Tensor,
        prev_conv: Tensor,
        prev_rec: Tensor,
    ) -> Tensor:
        """Packed variable-length prefill preserving per-request recurrent carry."""
        squeezed = x.ndim == 2
        tokens_2d = x if squeezed else x.flatten(0, 1)
        offsets = cu_seqlens_q.tolist()
        mixed_all = self._mix_qkv(tokens_2d)
        log_decay_all, beta_all = self._gates(tokens_2d)
        z_all = self.z_proj(tokens_2d)

        cores = []
        next_convs = []
        next_recs = []
        for idx, (start, end) in enumerate(zip(offsets, offsets[1:])):
            seg_prev_conv = prev_conv[idx : idx + 1]
            seg_prev_rec = prev_rec[idx : idx + 1]
            seg_len = end - start
            if seg_len == 0:
                next_convs.append(seg_prev_conv)
                next_recs.append(seg_prev_rec)
                continue
            seg_mixed = mixed_all[start:end].unsqueeze(0)
            context = self._conv_input(seg_mixed, seg_prev_conv)
            convolved = F.silu(self.conv(context.transpose(1, 2))).transpose(1, 2)
            q, k, v = self._split_qkv(convolved, 1, seg_len)
            g_seg = log_decay_all[start:end].unsqueeze(0)
            beta_seg = beta_all[start:end].unsqueeze(0)
            if seg_len == 1:
                core_1, next_rec = gdn_step(
                    q[:, 0], k[:, 0], v[:, 0], g_seg[:, 0], beta_seg[:, 0], seg_prev_rec
                )
                cores.append(core_1)
            else:
                core_seg, next_rec = gdn_chunk(
                    q,
                    k,
                    v,
                    g_seg,
                    beta_seg,
                    initial_state=seg_prev_rec,
                    output_final_state=True,
                )
                cores.append(core_seg.squeeze(0))
            next_convs.append(self._next_conv_window(seg_mixed, seg_prev_conv))
            next_recs.append(next_rec)

        conv_pool.index_copy_(0, slots, torch.cat(next_convs, dim=0))
        rec_pool.index_copy_(0, slots, torch.cat(next_recs, dim=0))
        if not cores:
            out = tokens_2d.new_empty(0, self.dim)
        else:
            core = torch.cat(cores, dim=0).unsqueeze(0)
            out = self._finalize(core, z_all.unsqueeze(0)).squeeze(0)
        return out if squeezed else out.view_as(x)


__all__ = ["GDN", "GDNState"]
