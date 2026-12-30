"""Polymorphic cache specs, storage implementations, and single-table step view."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, TypeVar, Union

import torch
from torch import Tensor

from astrai.config.model_config import ModelConfig
from astrai.extension.attention import cuda as attention_cuda
from astrai.extension.runtime import is_available, snapshot_op_selection

_SpecT = TypeVar("_SpecT", bound="CacheSpec")


@dataclass(frozen=True)
class CacheAllocContext:
    """Allocation parameters passed to :meth:`CacheSpec.create_storage`."""

    max_batch_size: int
    n_tokens: int
    page_size: int
    device: torch.device
    dtype: torch.dtype


@dataclass(frozen=True)
class LatentLayerHandle:
    """Single-layer MLA cache handle stored in :attr:`BaseKVCache.layers`."""

    storage: "LatentStorage"
    buffer: Tensor
    layer_id: int


class CacheStorage(ABC):
    """Uniform runtime contract for per-family cache storage."""

    layer_ids: Tuple[int, ...]
    is_paged: bool

    def __init__(self, layer_ids: Tuple[int, ...]) -> None:
        self.layer_ids = layer_ids
        self._slot_of: Dict[int, int] = {
            layer_id: idx for idx, layer_id in enumerate(layer_ids)
        }

    def _slot(self, layer_id: int) -> int:
        slot = self._slot_of.get(layer_id)
        if slot is None:
            raise KeyError(f"layer {layer_id} not managed by {type(self).__name__}")
        return slot

    @abstractmethod
    def layer(self, layer_id: int) -> Any:
        """Return the raw tensor or tensor pair for *layer_id*."""

    def handle(self, layer_id: int) -> Any:
        """Return the object placed into :attr:`BaseKVCache.layers`."""
        return self.layer(layer_id)

    def reset_slots(self, slots: Sequence[int]) -> None:
        """Reset per-request state for *slots* (no-op for paged storages)."""


class CacheSpec(ABC):
    """Immutable cache geometry + factory method for one layer family."""

    layer_ids: Tuple[int, ...]
    is_paged: bool

    @property
    def n_layers(self) -> int:
        return len(self.layer_ids)

    @abstractmethod
    def create_storage(self, ctx: CacheAllocContext) -> CacheStorage:
        """Allocate storage for this spec under *ctx*."""

    def workspace_dim(self) -> int:
        """Head dimension requirement for the shared decode split-KV workspace."""
        return 0

    def supports_cuda_graph(self, config: ModelConfig, dtype: torch.dtype) -> bool:
        """Whether decode steps using this cache spec are CUDA-Graph capturable."""
        return True


@dataclass(frozen=True)
class PagedKVSpec(CacheSpec):
    """Geometry for paged GQA K/V cache buffers."""

    layer_ids: Tuple[int, ...]
    n_kv_heads: int
    head_dim: int
    is_paged: bool = field(default=True, init=False)

    def create_storage(self, ctx: CacheAllocContext) -> "KVStorage":
        return KVStorage(ctx.n_tokens, self, ctx.page_size, ctx.device, ctx.dtype)

    def workspace_dim(self) -> int:
        return self.head_dim

    def supports_cuda_graph(self, config: ModelConfig, dtype: torch.dtype) -> bool:
        choice = snapshot_op_selection().choice("attention")[0] or "auto"
        return (
            choice in ("auto", "cuda", "cuda_consistent")
            and torch.cuda.is_available()
            and dtype in (torch.bfloat16, torch.float16)
            and is_available("attention")
            and self.head_dim in attention_cuda.HEAD_DIMS
        )


@dataclass(frozen=True)
class LatentSpec(CacheSpec):
    """Geometry for paged single-tensor MLA compressed latent cache buffers."""

    layer_ids: Tuple[int, ...]
    kv_lora_rank: int
    qk_rope_head_dim: int
    is_paged: bool = field(default=True, init=False)

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    def create_storage(self, ctx: CacheAllocContext) -> "LatentStorage":
        return LatentStorage(ctx.n_tokens, self, ctx.page_size, ctx.device, ctx.dtype)

    def workspace_dim(self) -> int:
        return self.kv_lora_rank

    def supports_cuda_graph(self, config: ModelConfig, dtype: torch.dtype) -> bool:
        choice = snapshot_op_selection().choice("mla")[0] or "auto"
        return (
            choice in ("auto", "cuda", "cuda_consistent")
            and torch.cuda.is_available()
            and dtype in (torch.bfloat16, torch.float16)
            and is_available("attention")
            and not config.backbone.attention.qk_norm
            and 0 < self.kv_lora_rank <= self.latent_dim <= 1024
        )


@dataclass(frozen=True)
class RecurrentSpec(CacheSpec):
    """Geometry for slot-indexed Gated DeltaNet inference state buffers."""

    layer_ids: Tuple[int, ...]
    conv_width: int
    conv_channels: int
    n_value_heads: int
    key_dim: int
    value_dim: int
    is_paged: bool = field(default=False, init=False)

    def create_storage(self, ctx: CacheAllocContext) -> "RecurrentStateStorage":
        return RecurrentStateStorage(self, ctx.max_batch_size, ctx.device, ctx.dtype)


@dataclass(frozen=True)
class CacheLayout:
    """Per-model inference cache layout composed of polymorphic cache specs."""

    layer_types: Tuple[str, ...]
    specs: Tuple[CacheSpec, ...]

    @property
    def has_paged(self) -> bool:
        return any(spec.is_paged for spec in self.specs)

    @property
    def head_dim(self) -> int:
        return max((spec.workspace_dim() for spec in self.specs), default=0)

    def specs_of(self, spec_type: Type[_SpecT]) -> Tuple[_SpecT, ...]:
        return tuple(s for s in self.specs if isinstance(s, spec_type))

    def supports_cuda_graph(self, config: ModelConfig, dtype: torch.dtype) -> bool:
        return all(spec.supports_cuda_graph(config, dtype) for spec in self.specs)


def cache_layout_from_config(config: ModelConfig) -> CacheLayout:
    """Derive polymorphic cache specs directly from a model config."""
    if not isinstance(config, ModelConfig):
        raise TypeError(
            f"cache_layout_from_config requires ModelConfig, got {type(config).__name__}"
        )
    backbone = config.backbone
    n_layers = backbone.num_hidden_layers
    attention = backbone.attention
    layer_types = tuple(attention.type_for_layer(i) for i in range(n_layers))
    n_heads = attention.num_heads
    n_kv_heads = attention.num_kv_heads
    head_dim = attention.gqa.head_dim or (backbone.hidden_size // n_heads)

    kv_ids: List[int] = []
    mla_ids: List[int] = []
    gdn_ids: List[int] = []
    for layer_id, kind in enumerate(layer_types):
        if kind == "gdn":
            gdn_ids.append(layer_id)
        elif kind == "mla":
            mla_ids.append(layer_id)
        else:
            kv_ids.append(layer_id)

    specs: List[CacheSpec] = []
    if kv_ids:
        specs.append(
            PagedKVSpec(
                layer_ids=tuple(kv_ids),
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
            )
        )
    if mla_ids:
        kv_lora_rank = attention.mla.kv_lora_rank
        qk_rope_head_dim = attention.mla.qk_rope_head_dim
        if not kv_lora_rank or not qk_rope_head_dim:
            raise ValueError(
                "MLA layers require positive kv_lora_rank and qk_rope_head_dim"
            )
        specs.append(
            LatentSpec(
                layer_ids=tuple(mla_ids),
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
            )
        )
    if gdn_ids:
        gdn_cfg = attention.gdn
        n_key_heads = gdn_cfg.num_key_heads or n_heads
        n_value_heads = gdn_cfg.num_value_heads or n_heads
        key_dim = gdn_cfg.key_head_dim or (backbone.hidden_size // n_heads)
        value_dim = gdn_cfg.value_head_dim or key_dim
        conv_width = max(gdn_cfg.conv_kernel_size - 1, 0)
        conv_channels = 2 * n_key_heads * key_dim + n_value_heads * value_dim
        specs.append(
            RecurrentSpec(
                layer_ids=tuple(gdn_ids),
                conv_width=conv_width,
                conv_channels=conv_channels,
                n_value_heads=n_value_heads,
                key_dim=key_dim,
                value_dim=value_dim,
            )
        )

    return CacheLayout(layer_types=layer_types, specs=tuple(specs))


class KVStorage(CacheStorage):
    """Per-layer K/V storage indexed by physical page and in-page position."""

    is_paged = True

    def __init__(
        self,
        size: int,
        spec: PagedKVSpec,
        page_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__(spec.layer_ids)
        self.size = size
        self.spec = spec
        self.page_size = page_size
        n_pages = size // page_size
        with torch.inference_mode(False):
            self.k_buffer = torch.empty(
                (spec.n_layers, n_pages, page_size, spec.n_kv_heads, spec.head_dim),
                device=device,
                dtype=dtype,
            )
            self.v_buffer = torch.empty(
                (spec.n_layers, n_pages, page_size, spec.n_kv_heads, spec.head_dim),
                device=device,
                dtype=dtype,
            )
        self.layer_views = tuple(
            (self.k_buffer[i].detach(), self.v_buffer[i].detach())
            for i in range(spec.n_layers)
        )

    def layer(self, layer_id: int) -> Tuple[Tensor, Tensor]:
        return self.layer_views[self._slot(layer_id)]


class LatentStorage(CacheStorage):
    """Per-layer single-tensor MLA latent storage indexed by physical page."""

    is_paged = True

    def __init__(
        self,
        size: int,
        spec: LatentSpec,
        page_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__(spec.layer_ids)
        self.size = size
        self.spec = spec
        self.page_size = page_size
        with torch.inference_mode(False):
            self.buffer = torch.empty(
                (spec.n_layers, size // page_size, page_size, 1, spec.latent_dim),
                device=device,
                dtype=dtype,
            )
        self.layer_views = tuple(self.buffer[i].detach() for i in range(spec.n_layers))

    def layer(self, layer_id: int) -> Tensor:
        return self.layer_views[self._slot(layer_id)]

    def handle(self, layer_id: int) -> LatentLayerHandle:
        return LatentLayerHandle(
            storage=self, buffer=self.layer(layer_id), layer_id=layer_id
        )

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


class RecurrentStateStorage(CacheStorage):
    """Per-layer GDN inference state indexed by active request slot."""

    is_paged = False

    def __init__(
        self,
        spec: RecurrentSpec,
        max_batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__(spec.layer_ids)
        self.spec = spec
        self.max_batch_size = max_batch_size
        self.device = device
        self.dtype = dtype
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
        return self.layer_views[self._slot(layer_id)]

    def reset_slots(self, slots: Sequence[int]) -> None:
        if not slots:
            return
        idx = torch.as_tensor(slots, dtype=torch.long, device=self.device)
        with torch.inference_mode(False):
            self.conv_buffer.index_fill_(1, idx, 0)
            self.recurrent_buffer.index_fill_(1, idx, 0.0)


@dataclass
class BaseKVCache:
    """Single-table per-layer cache facade and workspace metadata for one step."""

    layers: Tuple[Any, ...]
    page_table: Tensor
    cache_seqlens: Tensor
    req_indices: Optional[Tensor] = field(default=None, kw_only=True, repr=False)

    def layer(self, index: int) -> Any:
        handle = self.layers[index]
        if handle is None:
            raise KeyError(f"layer {index} has no cache handle attached")
        return handle


@dataclass
class PrefillKVCache(BaseKVCache):
    cu_seqlens_q: Optional[Tensor]
    q_len: Optional[int] = field(default=None, kw_only=True)
    # Direct-K/V prefill: the current batch starts at token 0 with no cached
    # history, so GQA layers still write the paged cache but attend over the
    # input K/V via varlen attention instead of reading the cache back.
    direct_prefill: bool = field(default=False, kw_only=True)
    direct_cu_seqlens: Optional[Tensor] = field(default=None, kw_only=True)
    direct_slots: Optional[Tensor] = field(default=None, kw_only=True, repr=False)


@dataclass
class DecodeKVCache(BaseKVCache):
    o_part: Tensor
    ml_part: Tensor
    output: Tensor


KVCache = Union[PrefillKVCache, DecodeKVCache]
