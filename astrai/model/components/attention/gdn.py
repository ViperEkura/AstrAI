"""Gated DeltaNet (GDN) linear-attention layer and recurrent state."""

from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.gated_deltanet import gdn
from astrai.model.components.attention.common import AttnFactory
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
class GDN(nn.Module):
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

    @staticmethod
    def _cu_tensor(cu_seqlens, device: torch.device) -> Tensor:
        if isinstance(cu_seqlens, Tensor):
            if cu_seqlens.device == device and cu_seqlens.dtype in (
                torch.int32,
                torch.int64,
            ):
                return cu_seqlens
            return cu_seqlens.to(device=device, dtype=torch.long)
        return torch.tensor(cu_seqlens, dtype=torch.long, device=device)

    def _packed_conv_and_windows(
        self,
        mixed: Tensor,
        cu_seqlens: Tensor,
        previous: Optional[Tensor] = None,
        need_windows: bool = False,
    ):
        """Boundary-safe causal convolution over concatenated documents.

        Each document is prefixed by ``conv_width`` rows (zeros, or its carried
        window) and the documents are concatenated in one buffer. A single
        depthwise convolution over that buffer therefore sees only one
        document's tokens in every output window; no per-document Python loop
        and no host sync over ``cu_seqlens`` is required.
        """
        batch, tokens, channels = mixed.shape
        width = self.conv_width
        cu = self._cu_tensor(cu_seqlens, mixed.device)
        docs = cu.numel() - 1
        if docs < 1:
            raise ValueError("cu_seqlens must carry at least one document")
        if width == 0:
            convolved = F.silu(self.conv(mixed.transpose(1, 2))).transpose(1, 2)
            windows = (
                mixed.new_zeros(batch, docs, 0, channels) if need_windows else None
            )
            return convolved, windows

        cu64 = cu.to(torch.long)
        token_pos = torch.arange(tokens, device=mixed.device, dtype=torch.long)
        doc_id = torch.searchsorted(cu64, token_pos, right=True) - 1
        total = tokens + docs * width
        cat = mixed.new_zeros(batch, channels, total)
        token_slot = token_pos + doc_id * width + width
        cat = cat.scatter(
            2,
            token_slot.view(1, 1, tokens).expand(batch, channels, tokens),
            mixed.permute(0, 2, 1),
        )
        halo_start = cu64[:-1] + torch.arange(docs, device=mixed.device) * width
        halo_pos = halo_start[:, None] + torch.arange(width, device=mixed.device)
        if previous is not None:
            if previous.shape != (batch, docs, width, channels):
                raise ValueError(
                    "packed convolution context must be [B, documents, width, channels]"
                )
            cat = cat.scatter(
                2,
                halo_pos.reshape(1, 1, docs * width).expand(
                    batch, channels, docs * width
                ),
                previous.permute(0, 3, 1, 2).reshape(batch, channels, docs * width),
            )
        convolved = F.silu(self.conv(cat))
        out_slot = token_pos + doc_id * width
        convolved = convolved.gather(
            2,
            out_slot.view(1, 1, tokens).expand(batch, channels, tokens),
        ).transpose(1, 2)
        windows = None
        if need_windows:
            # The next window is the trailing width rows of each (halo + tokens)
            # segment: rows [cu[d+1] + d * width, +width).
            window_start = cu64[1:] + torch.arange(docs, device=mixed.device) * width
            window_pos = window_start[:, None] + torch.arange(
                width, device=mixed.device
            )
            windows = (
                cat.gather(
                    2,
                    window_pos.reshape(1, 1, docs * width).expand(
                        batch, channels, docs * width
                    ),
                )
                .reshape(batch, channels, docs, width)
                .permute(0, 2, 3, 1)
                .contiguous()
            )
        return convolved, windows

    def _convolve_packed(self, mixed: Tensor, cu_seqlens) -> Tensor:
        convolved, _ = self._packed_conv_and_windows(
            mixed, cu_seqlens, previous=None, need_windows=False
        )
        return convolved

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
            # Packed documents reset the recurrence and convolution at their
            # boundaries; the operator indexes the packed token axis directly
            # instead of letting one state carry traverse document boundaries.
            if attn_mask is not None:
                raise ValueError("cu_seqlens cannot be combined with a padding mask")
            cu = self._cu_tensor(cu_seqlens, x.device)
            mixed = self._mix_qkv(x)
            convolved, _ = self._packed_conv_and_windows(
                mixed, cu, previous=None, need_windows=False
            )
            q, k, v = self._split_qkv(convolved, x.shape[0], x.shape[1])
            log_decay, beta = self._gates(x)
            core, _ = gdn(q, k, v, log_decay, beta, cu_seqlens=cu)
            return self._finalize(core, self.z_proj(x))
        valid = self._padding_mask(x, attn_mask)
        q, k, v = self._project_qkv(x)
        log_decay, beta = self._gates(x)
        # Right padding has no later valid tokens, so updates on padded rows
        # cannot affect valid outputs. Zero padded outputs for the caller.
        core, _ = gdn(q, k, v, log_decay, beta)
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
        the returned state. Packed documents pass ``cu_seqlens`` instead and
        return one state row per document (flattened ``batch x document`` order,
        so document ``d`` of batch row ``b`` is at ``b * documents + d``). An
        optional flattened state carries per-document conv/recurrent state.
        """
        if x.ndim != 3:
            raise ValueError("Gated DeltaNet prefill expects [batch, seq, hidden]")
        if cu_seqlens is None and x.shape[1] == 1:
            # A single-token prefill is a decode step; chunking it would pad
            # 63 inert rows.
            return self.decode_step(x, state)
        if cu_seqlens is not None:
            return self._prefill_packed(x, cu_seqlens, state)
        previous_conv = None if state is None else state.conv
        mixed = self._mix_qkv(x)
        q, k, v = self._project_qkv(x, previous_conv, mixed)
        log_decay, beta = self._gates(x)
        core, recurrent = gdn(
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

    def _prefill_packed(self, x: Tensor, cu_seqlens, state: Optional[GDNState] = None):
        """Packed prompt: independent recurrences, one state row per document."""
        cu = self._cu_tensor(cu_seqlens, x.device)
        docs = cu.numel() - 1
        if docs < 1:
            raise ValueError("cu_seqlens must carry at least one segment")
        batch = x.shape[0]
        previous = None
        initial_state = None
        if state is not None:
            if (
                state.conv.shape[0] != batch * docs
                or state.recurrent.shape[0] != batch * docs
            ):
                raise ValueError(
                    "packed prefill state must carry one row per batch and document"
                )
            previous = state.conv.reshape(
                batch, docs, self.conv_width, self.conv_channels
            )
            initial_state = state.recurrent.reshape(
                batch, docs, self.n_value_heads, self.key_dim, self.value_dim
            )
        mixed = self._mix_qkv(x)
        convolved, windows = self._packed_conv_and_windows(
            mixed, cu, previous=previous, need_windows=True
        )
        q, k, v = self._split_qkv(convolved, batch, x.shape[1])
        log_decay, beta = self._gates(x)
        core, recurrent = gdn(
            q,
            k,
            v,
            log_decay,
            beta,
            initial_state=initial_state,
            cu_seqlens=cu,
            output_final_state=True,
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
        core, recurrent = gdn(
            q[:, 0],
            k[:, 0],
            v[:, 0],
            log_decay[:, 0],
            beta[:, 0],
            initial_state=state.recurrent,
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
            or kv_cache.recurrent is None
            or kv_cache.req_indices is None
        ):
            raise ValueError(
                "Gated DeltaNet cached forward requires a KVCache with recurrent "
                "state storage and request slot indices"
            )
        slots = kv_cache.req_indices
        conv_pool, rec_pool = kv_cache.recurrent_layer(self.layer_id)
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
        batch = 1
        mixed = self._mix_qkv(tokens_2d).unsqueeze(0)
        cu = self._cu_tensor(cu_seqlens_q, mixed.device)
        docs = cu.numel() - 1
        if prev_conv.shape[0] != docs or prev_rec.shape[0] != docs:
            raise ValueError("packed prefill cache slots must match cu_seqlens")
        convolved, windows = self._packed_conv_and_windows(
            mixed,
            cu,
            previous=prev_conv.unsqueeze(0),
            need_windows=True,
        )
        q, k, v = self._split_qkv(convolved, batch, tokens_2d.shape[0])
        log_decay, beta = self._gates(tokens_2d)
        core, recurrent = gdn(
            q,
            k,
            v,
            log_decay.unsqueeze(0),
            beta.unsqueeze(0),
            initial_state=prev_rec.unsqueeze(0),
            cu_seqlens=cu,
            output_final_state=True,
        )
        conv_pool.index_copy_(0, slots, windows.squeeze(0))
        rec_pool.index_copy_(0, slots, recurrent.squeeze(0))
        out = self._finalize(core, self.z_proj(tokens_2d).unsqueeze(0))
        return out.squeeze(0) if squeezed else out.view_as(x)


__all__ = ["GDN", "GDNState"]
