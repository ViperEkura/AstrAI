"""Polymorphic cache geometry specs and registry-driven CacheLayout derivation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple, Type, TypeVar

import torch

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


class CacheSpec(ABC):
    """Immutable cache geometry + factory method for one homogeneous layer group."""

    layer_ids: Tuple[int, ...]
    is_paged: bool

    @property
    def n_layers(self) -> int:
        return len(self.layer_ids)

    @abstractmethod
    def create_storage(self, ctx: CacheAllocContext) -> Any:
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

    def create_storage(self, ctx: CacheAllocContext):
        from astrai.inference.cache.storage import KVStorage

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

    def create_storage(self, ctx: CacheAllocContext):
        from astrai.inference.cache.storage import LatentStorage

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

    def create_storage(self, ctx: CacheAllocContext):
        from astrai.inference.cache.storage import RecurrentStateStorage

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


CacheGroupKeyFn = Callable[[ModelConfig, int], Tuple[Any, ...]]
CacheSpecBuilder = Callable[[ModelConfig, Tuple[int, ...], Tuple[Any, ...]], CacheSpec]

_CACHE_SPEC_REGISTRY: Dict[str, Tuple[CacheGroupKeyFn, CacheSpecBuilder]] = {}


def register_cache_spec(
    attention_type: str,
    group_key_fn: CacheGroupKeyFn,
    spec_builder: CacheSpecBuilder,
) -> None:
    """Register cache grouping and spec construction for an attention type."""
    _CACHE_SPEC_REGISTRY[attention_type] = (group_key_fn, spec_builder)


def _gqa_group_key(config: ModelConfig, layer_id: int) -> Tuple[Any, ...]:
    backbone = config.backbone
    attention = backbone.attention
    head_dim = attention.gqa.head_dim or (backbone.hidden_size // attention.num_heads)
    return ("gqa", attention.num_kv_heads, head_dim)


def _gqa_spec_builder(
    config: ModelConfig, layer_ids: Tuple[int, ...], key: Tuple[Any, ...]
) -> PagedKVSpec:
    _, n_kv_heads, head_dim = key
    return PagedKVSpec(layer_ids=layer_ids, n_kv_heads=n_kv_heads, head_dim=head_dim)


def _mla_group_key(config: ModelConfig, layer_id: int) -> Tuple[Any, ...]:
    mla = config.backbone.attention.mla
    if not mla.kv_lora_rank or not mla.qk_rope_head_dim:
        raise ValueError(
            "MLA layers require positive kv_lora_rank and qk_rope_head_dim"
        )
    return ("mla", mla.kv_lora_rank, mla.qk_rope_head_dim)


def _mla_spec_builder(
    config: ModelConfig, layer_ids: Tuple[int, ...], key: Tuple[Any, ...]
) -> LatentSpec:
    _, kv_lora_rank, qk_rope_head_dim = key
    return LatentSpec(
        layer_ids=layer_ids,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )


def _gdn_group_key(config: ModelConfig, layer_id: int) -> Tuple[Any, ...]:
    backbone = config.backbone
    attention = backbone.attention
    n_heads = attention.num_heads
    gdn_cfg = attention.gdn
    n_key_heads = gdn_cfg.num_key_heads or n_heads
    n_value_heads = gdn_cfg.num_value_heads or n_heads
    key_dim = gdn_cfg.key_head_dim or (backbone.hidden_size // n_heads)
    value_dim = gdn_cfg.value_head_dim or key_dim
    conv_width = max(gdn_cfg.conv_kernel_size - 1, 0)
    conv_channels = 2 * n_key_heads * key_dim + n_value_heads * value_dim
    return ("gdn", conv_width, conv_channels, n_value_heads, key_dim, value_dim)


def _gdn_spec_builder(
    config: ModelConfig, layer_ids: Tuple[int, ...], key: Tuple[Any, ...]
) -> RecurrentSpec:
    _, conv_width, conv_channels, n_value_heads, key_dim, value_dim = key
    return RecurrentSpec(
        layer_ids=layer_ids,
        conv_width=conv_width,
        conv_channels=conv_channels,
        n_value_heads=n_value_heads,
        key_dim=key_dim,
        value_dim=value_dim,
    )


register_cache_spec("gqa", _gqa_group_key, _gqa_spec_builder)
register_cache_spec("mla", _mla_group_key, _mla_spec_builder)
register_cache_spec("gdn", _gdn_group_key, _gdn_spec_builder)


def cache_layout_from_config(config: ModelConfig) -> CacheLayout:
    """Derive polymorphic cache specs grouped by homogeneous geometry key."""
    if not isinstance(config, ModelConfig):
        raise TypeError(
            f"cache_layout_from_config requires ModelConfig, got {type(config).__name__}"
        )
    backbone = config.backbone
    attention = backbone.attention
    layer_types = tuple(
        attention.type_for_layer(i) for i in range(backbone.num_hidden_layers)
    )

    groups: Dict[Tuple[Any, ...], Tuple[CacheSpecBuilder, List[int]]] = {}
    for layer_id, kind in enumerate(layer_types):
        entry = _CACHE_SPEC_REGISTRY.get(kind)
        if entry is None:
            raise ValueError(
                f"Unsupported attention type {kind!r} for cache layout; "
                f"registered types: {sorted(_CACHE_SPEC_REGISTRY)}"
            )
        key_fn, builder = entry
        group_key = key_fn(config, layer_id)
        if group_key not in groups:
            groups[group_key] = (builder, [])
        groups[group_key][1].append(layer_id)

    specs: List[CacheSpec] = [
        builder(config, tuple(layer_ids), key)
        for key, (builder, layer_ids) in groups.items()
    ]
    return CacheLayout(layer_types=layer_types, specs=tuple(specs))


__all__ = [
    "CacheAllocContext",
    "CacheGroupKeyFn",
    "CacheLayout",
    "CacheSpec",
    "CacheSpecBuilder",
    "LatentSpec",
    "PagedKVSpec",
    "RecurrentSpec",
    "cache_layout_from_config",
    "register_cache_spec",
]
