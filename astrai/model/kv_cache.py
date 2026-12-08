"""Device KV and recurrent state storage, page mappings, and per-step metadata."""

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor


@dataclass(frozen=True)
class LatentSpec:
    """Geometry for paged single-tensor MLA compressed latent cache buffers."""

    n_layers: int
    kv_lora_rank: int
    qk_rope_head_dim: int

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim


@dataclass(frozen=True)
class RecurrentSpec:
    """Geometry for slot-indexed Gated DeltaNet inference state buffers."""

    n_layers: int
    conv_width: int
    conv_channels: int
    n_value_heads: int
    key_dim: int
    value_dim: int


@dataclass(frozen=True)
class CacheLayout:
    """Per-model inference cache geometry derived from a model config."""

    layer_types: Tuple[str, ...]
    n_kv_layers: int
    kv_layer_indices: Optional[Tuple[Optional[int], ...]]
    n_kv_heads: int
    head_dim: int
    recurrent_spec: Optional[RecurrentSpec]
    recurrent_layer_indices: Optional[Tuple[Optional[int], ...]]
    latent_spec: Optional[LatentSpec] = None
    latent_layer_indices: Optional[Tuple[Optional[int], ...]] = None

    @property
    def has_recurrent(self) -> bool:
        return self.recurrent_spec is not None

    @property
    def has_mla(self) -> bool:
        return self.latent_spec is not None

    @property
    def has_latent(self) -> bool:
        return self.latent_spec is not None


def cache_layout_from_config(config) -> CacheLayout:
    """Derive paged KV, MLA latent, and recurrent-state layout from a model config."""
    n_layers = config.num_hidden_layers
    attention = getattr(config, "attention", None)
    if attention is not None:
        layer_types = tuple(attention.type_for_layer(i) for i in range(n_layers))
        gqa_head_dim = attention.gqa.head_dim
        gdn_cfg = attention.gdn
        mla_cfg = attention.mla
        n_heads = attention.num_heads
        n_kv_heads = attention.num_kv_heads
    else:
        attn_type = getattr(config, "attn_type", "gqa")
        layer_types = (attn_type,) * n_layers
        gqa_head_dim = getattr(config, "head_dim", None)
        gdn_cfg = None
        mla_cfg = None
        n_heads = config.num_attention_heads
        n_kv_heads = config.num_key_value_heads

    head_dim = (
        gqa_head_dim
        or getattr(config, "head_dim", None)
        or (config.hidden_size // n_heads)
    )

    kv_indices = []
    kv_count = 0
    rec_indices = []
    rec_count = 0
    mla_indices = []
    mla_count = 0
    for kind in layer_types:
        if kind == "gdn":
            kv_indices.append(None)
            mla_indices.append(None)
            rec_indices.append(rec_count)
            rec_count += 1
        elif kind == "mla":
            kv_indices.append(None)
            rec_indices.append(None)
            mla_indices.append(mla_count)
            mla_count += 1
        else:
            kv_indices.append(kv_count)
            kv_count += 1
            rec_indices.append(None)
            mla_indices.append(None)

    kv_layer_indices: Optional[Tuple[Optional[int], ...]] = (
        None if kv_count == n_layers else tuple(kv_indices)
    )

    latent_spec: Optional[LatentSpec] = None
    latent_layer_indices: Optional[Tuple[Optional[int], ...]] = None
    if mla_count > 0:
        if mla_cfg is not None:
            kv_lora_rank = mla_cfg.kv_lora_rank
            qk_rope_head_dim = mla_cfg.qk_rope_head_dim
        else:
            kv_lora_rank = getattr(config, "kv_lora_rank", None)
            qk_rope_head_dim = getattr(config, "qk_rope_head_dim", None)
        if not kv_lora_rank or not qk_rope_head_dim:
            raise ValueError(
                "MLA layers require positive kv_lora_rank and qk_rope_head_dim"
            )
        latent_spec = LatentSpec(
            n_layers=mla_count,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
        )
        latent_layer_indices = None if mla_count == n_layers else tuple(mla_indices)

    recurrent_spec: Optional[RecurrentSpec] = None
    recurrent_layer_indices: Optional[Tuple[Optional[int], ...]] = None
    if rec_count > 0:
        if gdn_cfg is not None:
            n_key_heads = gdn_cfg.num_key_heads or n_heads
            n_value_heads = gdn_cfg.num_value_heads or n_heads
            key_dim = gdn_cfg.key_head_dim or (config.hidden_size // n_heads)
            value_dim = gdn_cfg.value_head_dim or (config.hidden_size // n_heads)
            conv_kernel_size = gdn_cfg.conv_kernel_size
        else:
            n_key_heads = getattr(config, "gdn_num_key_heads", None) or n_heads
            n_value_heads = getattr(config, "gdn_num_value_heads", None) or n_heads
            key_dim = getattr(config, "gdn_key_head_dim", None) or (
                config.hidden_size // n_heads
            )
            value_dim = getattr(config, "gdn_value_head_dim", None) or (
                config.hidden_size // n_heads
            )
            conv_kernel_size = getattr(config, "gdn_conv_kernel_size", 4)
        conv_channels = 2 * n_key_heads * key_dim + n_value_heads * value_dim
        recurrent_spec = RecurrentSpec(
            n_layers=rec_count,
            conv_width=conv_kernel_size - 1,
            conv_channels=conv_channels,
            n_value_heads=n_value_heads,
            key_dim=key_dim,
            value_dim=value_dim,
        )
        recurrent_layer_indices = tuple(rec_indices)

    return CacheLayout(
        layer_types=layer_types,
        n_kv_layers=kv_count,
        kv_layer_indices=kv_layer_indices,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        recurrent_spec=recurrent_spec,
        recurrent_layer_indices=recurrent_layer_indices,
        latent_spec=latent_spec,
        latent_layer_indices=latent_layer_indices,
    )


class KVStorage:
    """Per-layer K/V storage indexed by physical page and in-page position."""

    def __init__(
        self,
        size: int,
        n_layers: int,
        page_size: int,
        n_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        layer_indices: Optional[Tuple[Optional[int], ...]] = None,
    ):
        self.size = size
        self.layer_indices = layer_indices
        with torch.inference_mode(False):
            self.k_buffer = torch.empty(
                (n_layers, size // page_size, page_size, n_kv_heads, head_dim),
                device=device,
                dtype=dtype,
            )
            self.v_buffer = torch.empty(
                (n_layers, size // page_size, page_size, n_kv_heads, head_dim),
                device=device,
                dtype=dtype,
            )
        # Storage never changes shape; create layer views once for every step.
        self.layer_views = tuple(
            (self.k_buffer[i].detach(), self.v_buffer[i].detach())
            for i in range(n_layers)
        )


class LatentStorage:
    """Per-layer single-tensor MLA latent storage indexed by physical page."""

    def __init__(
        self,
        size: int,
        spec: LatentSpec,
        page_size: int,
        device: torch.device,
        dtype: torch.dtype,
        layer_indices: Optional[Tuple[Optional[int], ...]] = None,
    ):
        self.size = size
        self.spec = spec
        self.page_size = page_size
        self.layer_indices = layer_indices
        with torch.inference_mode(False):
            self.buffer = torch.empty(
                (spec.n_layers, size // page_size, page_size, 1, spec.latent_dim),
                device=device,
                dtype=dtype,
            )
        self.layer_views = tuple(self.buffer[i].detach() for i in range(spec.n_layers))

    def layer(self, layer_id: int) -> Tensor:
        if self.layer_indices is None:
            buf_idx = layer_id
        else:
            if layer_id < 0 or layer_id >= len(self.layer_indices):
                raise KeyError(f"layer {layer_id} out of range for latent storage")
            buf_idx = self.layer_indices[layer_id]
            if buf_idx is None:
                raise KeyError(f"layer {layer_id} does not use latent storage")
        return self.layer_views[buf_idx]

    def write_prefill(
        self,
        layer_id: int,
        page_table: Tensor,
        past: Tensor,
        latent: Tensor,
        cu_seqlens: Optional[Tensor] = None,
    ) -> None:
        buf = self.layer(layer_id)
        ps = self.page_size
        past_l = past.long()
        if cu_seqlens is None:
            batch, seq_len = latent.shape[0], latent.shape[1]
            b_idx = torch.arange(batch, device=latent.device).unsqueeze(1)
            pos = past_l.unsqueeze(1) + torch.arange(
                seq_len, device=latent.device
            ).unsqueeze(0)
            buf[page_table[b_idx, pos // ps].long(), pos % ps] = latent
        else:
            bounds = cu_seqlens.tolist()
            for b in range(len(bounds) - 1):
                start, end = bounds[b], bounds[b + 1]
                pos = past_l[b] + torch.arange(end - start, device=latent.device)
                buf[page_table[b, pos // ps].long(), pos % ps] = latent[start:end]

    def gather_seq(self, layer_id: int, page_row: Tensor, total_len: int) -> Tensor:
        buf = self.layer(layer_id)
        ps = self.page_size
        t = torch.arange(total_len, device=page_row.device)
        return buf[page_row[t // ps].long(), t % ps].unsqueeze(0)

    def write_decode_and_gather(
        self,
        layer_id: int,
        page_table: Tensor,
        pos: Tensor,
        latent_token: Tensor,
        *,
        capturing: bool = False,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        buf = self.layer(layer_id)
        ps = self.page_size
        pos_l = pos.long()
        batch = latent_token.shape[0]
        b_idx = torch.arange(batch, device=latent_token.device)
        buf[page_table[b_idx, pos_l // ps].long(), pos_l % ps] = latent_token

        if capturing:
            max_len = page_table.size(1) * ps
            t = torch.arange(max_len, device=latent_token.device)
            t_clamped = torch.minimum(t.unsqueeze(0), pos_l.unsqueeze(1))
            mask = (t.unsqueeze(0) <= pos_l.unsqueeze(1))[:, None, None, :]
        else:
            max_len = int(pos_l.max().item()) + 1
            t = torch.arange(max_len, device=latent_token.device)
            t_clamped = torch.minimum(t.unsqueeze(0), pos_l.unsqueeze(1))
            mask = (
                attn_mask
                if int(pos_l.min().item()) == int(pos_l.max().item())
                else (t.unsqueeze(0) <= pos_l.unsqueeze(1))[:, None, None, :]
            )
        lat_hist = buf[
            page_table[b_idx.unsqueeze(1), t_clamped // ps].long(),
            t_clamped % ps,
        ]
        return lat_hist, mask


class RecurrentStateStorage:
    """Per-layer GDN inference state indexed by active request slot."""

    def __init__(
        self,
        spec: RecurrentSpec,
        max_batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        layer_indices: Optional[Tuple[Optional[int], ...]] = None,
    ):
        self.spec = spec
        self.max_batch_size = max_batch_size
        self.device = device
        self.dtype = dtype
        self.layer_indices = layer_indices
        with torch.inference_mode(False):
            self.conv_buffer = torch.zeros(
                (spec.n_layers, max_batch_size, spec.conv_width, spec.conv_channels),
                device=device,
                dtype=dtype,
            )
            self.recurrent_buffer = torch.zeros(
                (
                    spec.n_layers,
                    max_batch_size,
                    spec.n_value_heads,
                    spec.key_dim,
                    spec.value_dim,
                ),
                device=device,
                dtype=torch.float32,
            )
        self.layer_views = tuple(
            (self.conv_buffer[i].detach(), self.recurrent_buffer[i].detach())
            for i in range(spec.n_layers)
        )

    def layer(self, layer_id: int) -> Tuple[Tensor, Tensor]:
        if self.layer_indices is None:
            buf_idx = layer_id
        else:
            if layer_id < 0 or layer_id >= len(self.layer_indices):
                raise KeyError(f"layer {layer_id} out of range for recurrent storage")
            buf_idx = self.layer_indices[layer_id]
            if buf_idx is None:
                raise KeyError(f"layer {layer_id} does not use recurrent storage")
        return self.layer_views[buf_idx]

    def reset_slots(self, slots: Sequence[int]) -> None:
        if not slots:
            return
        idx = torch.as_tensor(slots, dtype=torch.long, device=self.device)
        with torch.inference_mode(False):
            self.conv_buffer.index_fill_(1, idx, 0)
            self.recurrent_buffer.index_fill_(1, idx, 0.0)


@dataclass
class BaseKVCache:
    """Layer buffers and workspace-backed metadata shared by a model forward."""

    k_buffer: Tensor
    v_buffer: Tensor
    page_table: Tensor
    cache_seqlens: Tensor
    layer_views: Optional[Tuple[Tuple[Tensor, Tensor], ...]] = field(
        default=None, kw_only=True, repr=False
    )
    layer_indices: Optional[Tuple[Optional[int], ...]] = field(
        default=None, kw_only=True, repr=False
    )
    req_indices: Optional[Tensor] = field(default=None, kw_only=True, repr=False)
    recurrent: Optional[RecurrentStateStorage] = field(
        default=None, kw_only=True, repr=False
    )
    latent: Optional[LatentStorage] = field(default=None, kw_only=True, repr=False)

    def layer(self, index: int) -> Tuple[Tensor, Tensor]:
        buf_idx = index if self.layer_indices is None else self.layer_indices[index]
        if buf_idx is None:
            raise KeyError(f"layer {index} does not use paged KV storage")
        if self.layer_views is not None and not torch.is_grad_enabled():
            return self.layer_views[buf_idx]
        return self.k_buffer[buf_idx], self.v_buffer[buf_idx]

    def recurrent_layer(self, index: int) -> Tuple[Tensor, Tensor]:
        if self.recurrent is None:
            raise ValueError("recurrent state storage is not attached to this cache")
        return self.recurrent.layer(index)

    def latent_layer(self, index: int) -> Tensor:
        if self.latent is None:
            raise ValueError("latent storage is not attached to this cache")
        return self.latent.layer(index)


@dataclass
class PrefillKVCache(BaseKVCache):
    cu_seqlens_q: Optional[Tensor]
    q_len: Optional[int] = field(default=None, kw_only=True)


@dataclass
class DecodeKVCache(BaseKVCache):
    o_part: Tensor
    ml_part: Tensor
    output: Tensor


KVCache = Union[PrefillKVCache, DecodeKVCache]
