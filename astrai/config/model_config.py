"""Composable model configuration: TransformerConfig backbone + task head configs."""

from dataclasses import asdict, field, fields
from typing import Any, Dict, List, Optional

from pydantic import ConfigDict, field_validator, model_validator
from pydantic.dataclasses import dataclass
from pydantic_core import ArgsKwargs

from astrai.config.base import BaseConfig

ATTENTION_TYPES = frozenset({"gqa", "mla", "gdn"})
FFN_TYPES = frozenset({"mlp", "moe"})
VISION_ACTIVATIONS = frozenset({"gelu", "quick_gelu", "silu", "gelu_pytorch_tanh"})


@dataclass(config=ConfigDict(extra="forbid"))
class GQAConfig:
    head_dim: Optional[int] = None
    rotary_dim: Optional[int] = None

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "GQAConfig":
        if self.head_dim is not None and self.head_dim < 1:
            raise ValueError("gqa.head_dim must be positive")
        if self.rotary_dim is not None:
            if self.rotary_dim < 1 or self.rotary_dim % 2:
                raise ValueError("gqa.rotary_dim must be a positive even number")
            if self.head_dim is not None and self.rotary_dim > self.head_dim:
                raise ValueError("gqa.rotary_dim cannot exceed gqa.head_dim")
        return self


@dataclass(config=ConfigDict(extra="forbid"))
class GDNConfig:
    num_key_heads: Optional[int] = None
    num_value_heads: Optional[int] = None
    key_head_dim: Optional[int] = None
    value_head_dim: Optional[int] = None
    conv_kernel_size: int = 4

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "GDNConfig":
        for name in (
            "num_key_heads",
            "num_value_heads",
            "key_head_dim",
            "value_head_dim",
        ):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(
                    f"gated deltanet dimensions must be positive, got {value}"
                )
        if self.conv_kernel_size < 1:
            raise ValueError("gdn.conv_kernel_size must be at least 1")
        return self


@dataclass(config=ConfigDict(extra="forbid"))
class MLAConfig:
    """Latent-attention shapes (DeepSeek-V2/V3 style MLA)."""

    kv_lora_rank: Optional[int] = None
    qk_nope_head_dim: Optional[int] = None
    qk_rope_head_dim: Optional[int] = None
    v_head_dim: Optional[int] = None
    q_lora_rank: Optional[int] = None

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "MLAConfig":
        for name in (
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "q_lora_rank",
        ):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"mla.{name} must be positive, got {value}")
        if self.qk_rope_head_dim is not None and self.qk_rope_head_dim % 2:
            raise ValueError("mla.qk_rope_head_dim must be even for RoPE")
        return self


@dataclass(config=ConfigDict(extra="forbid"))
class VisionConfig:
    """Vision tower shapes for multimodal checkpoints."""

    patch_size: int = 14
    temporal_patch_size: int = 2
    hidden_size: int = 1152
    num_hidden_layers: int = 27
    num_heads: int = 16
    intermediate_size: int = 4304
    norm_eps: float = 1e-6
    activation: str = "gelu"
    spatial_merge_size: int = 2
    window_size: Optional[int] = None
    fullatt_layers: Optional[List[int]] = None
    deepstack_layers: Optional[List[int]] = None

    @field_validator("activation")
    def _validate_activation(cls, value: str) -> str:
        if value not in VISION_ACTIVATIONS:
            raise ValueError(
                f"vision activation must be one of {sorted(VISION_ACTIVATIONS)}, "
                f"got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "VisionConfig":
        for name in (
            "patch_size",
            "temporal_patch_size",
            "hidden_size",
            "num_hidden_layers",
            "num_heads",
            "intermediate_size",
            "spatial_merge_size",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"vision.{name} must be positive, got {value!r}")
        if self.hidden_size % self.num_heads:
            raise ValueError("vision.hidden_size must divide by vision.num_heads")
        if (self.hidden_size // self.num_heads) % 4:
            raise ValueError("vision head dim must be a multiple of four for RoPE")
        if self.window_size is not None and self.window_size < 1:
            raise ValueError(
                f"vision.window_size must be positive, got {self.window_size!r}"
            )
        for field_name, indices in (
            ("fullatt_layers", self.fullatt_layers),
            ("deepstack_layers", self.deepstack_layers),
        ):
            if indices is None:
                continue
            if any(
                not isinstance(idx, int) or idx < 0 or idx >= self.num_hidden_layers
                for idx in indices
            ):
                raise ValueError(
                    f"vision.{field_name} indices must be in "
                    f"[0, {self.num_hidden_layers}), got {indices!r}"
                )
        if self.deepstack_layers is not None and len(set(self.deepstack_layers)) != len(
            self.deepstack_layers
        ):
            raise ValueError("vision.deepstack_layers must not contain duplicates")
        return self


@dataclass(config=ConfigDict(extra="forbid"))
class AttentionConfig:
    default_type: str = "gqa"
    layers: Optional[List[str]] = None
    num_heads: Optional[int] = None
    num_kv_heads: Optional[int] = None
    qk_norm: Optional[bool] = None
    output_gate: Optional[bool] = None
    sliding_window: Optional[int] = None
    gqa: GQAConfig = field(default_factory=GQAConfig)
    gdn: GDNConfig = field(default_factory=GDNConfig)
    mla: MLAConfig = field(default_factory=MLAConfig)

    @field_validator("default_type")
    def _validate_default_type(cls, value: str) -> str:
        if value not in ATTENTION_TYPES:
            raise ValueError(f"unsupported attention type: {value!r}")
        return value

    @field_validator("layers")
    def _validate_layers(cls, values: Optional[List[str]]) -> Optional[List[str]]:
        if values is not None and any(value not in ATTENTION_TYPES for value in values):
            raise ValueError("attention.layers contains an unsupported type")
        return values

    @model_validator(mode="after")
    def _validate_heads(self) -> "AttentionConfig":
        if self.num_heads is not None and self.num_heads < 1:
            raise ValueError("attention.num_heads must be positive")
        if self.num_kv_heads is not None and self.num_kv_heads < 1:
            raise ValueError("attention.num_kv_heads must be positive")
        if (
            self.num_heads is not None
            and self.num_kv_heads is not None
            and self.num_heads % self.num_kv_heads
        ):
            raise ValueError("attention.num_heads must divide by num_kv_heads")
        if self.sliding_window is not None and self.sliding_window < 1:
            raise ValueError("attention.sliding_window must be positive")
        return self

    def type_for_layer(self, layer_id: int) -> str:
        return self.default_type if self.layers is None else self.layers[layer_id]

    def module_kwargs(self) -> Dict:
        return {
            "n_heads": self.num_heads,
            "n_kv_heads": self.num_kv_heads,
            "use_qk_norm": self.qk_norm,
            "use_gated_attention": self.output_gate,
            "sliding_window": self.sliding_window,
            "head_dim": self.gqa.head_dim,
            "rotary_dim": self.gqa.rotary_dim,
            "gdn_num_key_heads": self.gdn.num_key_heads,
            "gdn_num_value_heads": self.gdn.num_value_heads,
            "gdn_key_head_dim": self.gdn.key_head_dim,
            "gdn_value_head_dim": self.gdn.value_head_dim,
            "gdn_conv_kernel_size": self.gdn.conv_kernel_size,
            "kv_lora_rank": self.mla.kv_lora_rank,
            "qk_nope_head_dim": self.mla.qk_nope_head_dim,
            "qk_rope_head_dim": self.mla.qk_rope_head_dim,
            "v_head_dim": self.mla.v_head_dim,
            "q_lora_rank": self.mla.q_lora_rank,
        }


_LEGACY_ATTENTION_PATHS = {
    "attn_type": ("default_type",),
    "layer_types": ("layers",),
    "num_attention_heads": ("num_heads",),
    "num_key_value_heads": ("num_kv_heads",),
    "use_qk_norm": ("qk_norm",),
    "use_gated_attention": ("output_gate",),
    "head_dim": ("gqa", "head_dim"),
    "rotary_dim": ("gqa", "rotary_dim"),
    "gdn_num_key_heads": ("gdn", "num_key_heads"),
    "gdn_num_value_heads": ("gdn", "num_value_heads"),
    "gdn_key_head_dim": ("gdn", "key_head_dim"),
    "gdn_value_head_dim": ("gdn", "value_head_dim"),
    "gdn_conv_kernel_size": ("gdn", "conv_kernel_size"),
    "kv_lora_rank": ("mla", "kv_lora_rank"),
    "qk_nope_head_dim": ("mla", "qk_nope_head_dim"),
    "qk_rope_head_dim": ("mla", "qk_rope_head_dim"),
    "mla_v_head_dim": ("mla", "v_head_dim"),
    "mla_q_lora_rank": ("mla", "q_lora_rank"),
}

_MOE_FIELDS = (
    "n_routed_experts",
    "n_shared_experts",
    "n_activated_experts",
    "topk_method",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "norm_topk_prob",
    "decoder_sparse_step",
    "mlp_only_layers",
    "moe_aux_loss_coef",
)


@dataclass(config=ConfigDict(extra="forbid"))
class TransformerConfig(BaseConfig):
    """Shared Transformer backbone configuration (attention, FFN/MoE, RoPE, vision)."""

    vocab_size: Optional[int] = None
    hidden_size: Optional[int] = None
    num_hidden_layers: Optional[int] = None
    rms_norm_eps: Optional[float] = None
    intermediate_size: Optional[int] = None
    max_position_embeddings: Optional[int] = None
    rope_theta: Optional[float] = None
    rope_scaling: Optional[Dict] = None
    neftune_alpha: float = 0.0
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    mrope_section: Optional[List[int]] = None
    mrope_interleaved: bool = False
    vision: Optional[VisionConfig] = None
    image_token_id: Optional[int] = None
    ffn_type: str = "mlp"
    n_routed_experts: Optional[int] = None
    n_shared_experts: Optional[int] = None
    n_activated_experts: Optional[int] = None
    topk_method: Optional[str] = None
    moe_intermediate_size: Optional[int] = None
    shared_expert_intermediate_size: Optional[int] = None
    norm_topk_prob: bool = True
    decoder_sparse_step: int = 1
    mlp_only_layers: Optional[List[int]] = None
    moe_aux_loss_coef: float = 0.01

    def to_dict(self) -> Dict[str, Any]:
        """Serialize active backbone settings, omitting unset fields."""
        result = asdict(
            self,
            dict_factory=lambda items: {k: v for k, v in items if v is not None},
        )
        if self.neftune_alpha == 0:
            result.pop("neftune_alpha", None)
        active = set(
            self.attention.layers
            if self.attention.layers is not None
            else [self.attention.default_type]
        )
        for name in ATTENTION_TYPES:
            if name not in active or not result["attention"].get(name):
                result["attention"].pop(name, None)
        if self.ffn_type != "moe":
            for name in _MOE_FIELDS:
                result.pop(name, None)
        return result

    @model_validator(mode="before")
    @classmethod
    def _migrate_flat_attention(cls, data):
        if isinstance(data, ArgsKwargs):
            values = dict(data.kwargs or {})
            args = data.args
        elif isinstance(data, dict):
            values = dict(data)
            args = None
        else:
            return data

        attention = values.get("attention")
        if isinstance(attention, AttentionConfig):
            attention = asdict(attention)
        elif isinstance(attention, dict):
            attention = dict(attention)
        elif attention is None:
            attention = {}
        else:
            return data

        migrated = False
        for legacy_name, path in _LEGACY_ATTENTION_PATHS.items():
            if legacy_name not in values:
                continue
            value = values.pop(legacy_name)
            migrated = True
            if value is None:
                continue
            if legacy_name == "layer_types":
                names = {"full_attention": "gqa", "linear_attention": "gdn"}
                value = [names.get(name, name) for name in value]
            target = attention
            for part in path[:-1]:
                target = target.setdefault(part, {})
            existing = target.get(path[-1])
            if existing is not None and existing != value:
                raise ValueError(
                    f"attention.{'.'.join(path)} conflicts with {legacy_name}"
                )
            target[path[-1]] = value

        if migrated or "attention" in values:
            values["attention"] = attention
        if args is not None:
            return ArgsKwargs(args, values)
        return values

    @field_validator("ffn_type")
    def _validate_ffn_type(cls, v: str) -> str:
        if v not in FFN_TYPES:
            raise ValueError(f"ffn_type must be one of {sorted(FFN_TYPES)}, got {v!r}")
        return v

    @field_validator("decoder_sparse_step")
    def _validate_decoder_sparse_step(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"decoder_sparse_step must be at least 1, got {v}")
        return v

    @model_validator(mode="after")
    def _validate_layer_topology(self) -> "TransformerConfig":
        attention = self.attention
        layers = attention.layers
        if layers is not None and self.num_hidden_layers is not None:
            if len(layers) != self.num_hidden_layers:
                raise ValueError("attention.layers length must match num_hidden_layers")
        if self.hidden_size is not None and attention.num_heads is not None:
            head_dim = attention.gqa.head_dim
            if head_dim is None and self.hidden_size % attention.num_heads:
                raise ValueError("hidden_size must be divisible by attention.num_heads")
            head_dim = head_dim or self.hidden_size // attention.num_heads
            if (
                attention.gqa.rotary_dim is not None
                and attention.gqa.rotary_dim > head_dim
            ):
                raise ValueError("attention.gqa.rotary_dim cannot exceed head_dim")
        if self.mrope_section is not None:
            if len(self.mrope_section) != 3 or any(
                not isinstance(width, int) or width < 0 for width in self.mrope_section
            ):
                raise ValueError("mrope_section must carry three non-negative widths")
            rotary = attention.gqa.rotary_dim or (
                attention.gqa.head_dim
                or (
                    self.hidden_size // attention.num_heads
                    if self.hidden_size and attention.num_heads
                    else None
                )
            )
            rotary_dims = [
                dim for dim in (rotary, attention.mla.qk_rope_head_dim) if dim
            ]
            if any(sum(self.mrope_section) > dim // 2 for dim in rotary_dims):
                raise ValueError(
                    "mrope_section widths must sum to at most half the rotary dim"
                )
        return self

    @model_validator(mode="after")
    def _validate_moe_topology(self) -> "TransformerConfig":
        if self.ffn_type != "moe":
            return self
        if self.n_routed_experts is None or self.n_routed_experts <= 0:
            raise ValueError("n_routed_experts must be positive for MoE")
        if self.n_shared_experts is None or self.n_shared_experts < 0:
            raise ValueError("n_shared_experts must be non-negative for MoE")
        if self.n_activated_experts is None or self.n_activated_experts <= 0:
            raise ValueError("n_activated_experts must be positive for MoE")
        if self.n_activated_experts > self.n_routed_experts:
            raise ValueError("n_activated_experts cannot exceed n_routed_experts")
        if self.topk_method not in (None, "greedy"):
            raise ValueError(f"unsupported topk_method: {self.topk_method!r}")
        return self

    # Read-only aliases for callers expecting the previous flat attention schema.
    @property
    def attn_type(self):
        return self.attention.default_type

    @property
    def layer_types(self):
        return self.attention.layers

    @property
    def num_attention_heads(self):
        return self.attention.num_heads

    @property
    def num_key_value_heads(self):
        return self.attention.num_kv_heads

    @property
    def use_qk_norm(self):
        return self.attention.qk_norm

    @property
    def use_gated_attention(self):
        return self.attention.output_gate

    @property
    def head_dim(self):
        return self.attention.gqa.head_dim

    @property
    def rotary_dim(self):
        return self.attention.gqa.rotary_dim

    @property
    def gdn_num_key_heads(self):
        return self.attention.gdn.num_key_heads

    @property
    def gdn_num_value_heads(self):
        return self.attention.gdn.num_value_heads

    @property
    def gdn_key_head_dim(self):
        return self.attention.gdn.key_head_dim

    @property
    def gdn_value_head_dim(self):
        return self.attention.gdn.value_head_dim

    @property
    def gdn_conv_kernel_size(self):
        return self.attention.gdn.conv_kernel_size

    @property
    def kv_lora_rank(self):
        return self.attention.mla.kv_lora_rank

    @property
    def qk_nope_head_dim(self):
        return self.attention.mla.qk_nope_head_dim

    @property
    def qk_rope_head_dim(self):
        return self.attention.mla.qk_rope_head_dim


@dataclass(config=ConfigDict(extra="forbid"))
class LMHeadConfig:
    """Head settings for autoregressive language modeling."""

    tie_word_embeddings: Optional[bool] = None


@dataclass(config=ConfigDict(extra="forbid"))
class EmbeddingHeadConfig:
    """Head settings for pooled embedding encoders."""

    pooling_type: Optional[str] = None
    normalize_embeddings: Optional[bool] = None


_BACKBONE_INPUT_KEYS = frozenset(f.name for f in fields(TransformerConfig)) | frozenset(
    _LEGACY_ATTENTION_PATHS
)
_LM_INPUT_KEYS = frozenset(f.name for f in fields(LMHeadConfig))
_EMBEDDING_INPUT_KEYS = frozenset(f.name for f in fields(EmbeddingHeadConfig))


def _merge_nested_section(
    values: Dict[str, Any],
    section_name: str,
    section_cls,
    flat_keys: frozenset,
    *,
    always_create: bool = False,
) -> None:
    present = [key for key in flat_keys if key in values]
    if not present:
        return
    section = values.get(section_name)
    if isinstance(section, section_cls):
        section = asdict(section)
    elif isinstance(section, dict):
        section = dict(section)
    elif section is None:
        section = {}
    else:
        return

    has_non_none = False
    for key in present:
        val = values.pop(key)
        existing = section.get(key)
        if val is not None and existing is not None and existing != val:
            raise ValueError(f"{section_name}.{key} conflicts with {key}")
        if val is not None or key not in section:
            section[key] = val
        if val is not None:
            has_non_none = True

    if always_create or section_name in values or has_non_none:
        values[section_name] = section


@dataclass(config=ConfigDict(extra="forbid"))
class ModelConfig(BaseConfig):
    """Unified composable model config: Transformer backbone + optional task head.

    Supports both explicit nested construction::

        ModelConfig(
            model_type="autoregressive_lm",
            backbone=TransformerConfig(vocab_size=32000, hidden_size=512, ...),
            lm=LMHeadConfig(tie_word_embeddings=True),
        )
        ModelConfig(
            model_type="value_model",
            backbone=TransformerConfig(...),
        )
        ModelConfig(
            model_type="embedding",
            backbone=TransformerConfig(...),
            embedding=EmbeddingHeadConfig(pooling_type="cls"),
        )

    and flat kwargs / legacy flat ``config.json`` files (automatically folded
    into ``backbone``, ``lm``, and ``embedding``).
    """

    model_type: Optional[str] = None
    backbone: TransformerConfig = field(default_factory=TransformerConfig)
    lm: Optional[LMHeadConfig] = None
    embedding: Optional[EmbeddingHeadConfig] = None
    source_model_type: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _compose_flat_inputs(cls, data):
        if isinstance(data, ArgsKwargs):
            values = dict(data.kwargs or {})
            args = data.args
        elif isinstance(data, dict):
            values = dict(data)
            args = None
        else:
            return data

        _merge_nested_section(
            values,
            "backbone",
            TransformerConfig,
            _BACKBONE_INPUT_KEYS,
            always_create=True,
        )
        _merge_nested_section(values, "lm", LMHeadConfig, _LM_INPUT_KEYS)
        _merge_nested_section(
            values, "embedding", EmbeddingHeadConfig, _EMBEDDING_INPUT_KEYS
        )
        if args is not None:
            return ArgsKwargs(args, values)
        return values

    def to_dict(self) -> Dict[str, Any]:
        """Serialize active model settings in composable backbone + head layout."""
        result: Dict[str, Any] = {}
        if self.model_type is not None:
            result["model_type"] = self.model_type
        result["backbone"] = self.backbone.to_dict()
        if self.lm is not None:
            lm = {k: v for k, v in asdict(self.lm).items() if v is not None}
            if lm:
                result["lm"] = lm
        if self.embedding is not None:
            emb = {k: v for k, v in asdict(self.embedding).items() if v is not None}
            if emb:
                result["embedding"] = emb
        if self.source_model_type is not None:
            result["source_model_type"] = self.source_model_type
        return result

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name == "tie_word_embeddings":
            lm = self.__dict__.get("lm")
            return lm.tie_word_embeddings if lm is not None else None
        if name in ("pooling_type", "normalize_embeddings"):
            emb = self.__dict__.get("embedding")
            return getattr(emb, name) if emb is not None else None
        backbone = self.__dict__.get("backbone")
        if backbone is not None and hasattr(backbone, name):
            return getattr(backbone, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )


__all__ = [
    "ATTENTION_TYPES",
    "AttentionConfig",
    "EmbeddingHeadConfig",
    "FFN_TYPES",
    "GDNConfig",
    "GQAConfig",
    "LMHeadConfig",
    "MLAConfig",
    "ModelConfig",
    "TransformerConfig",
    "VISION_ACTIVATIONS",
    "VisionConfig",
]
