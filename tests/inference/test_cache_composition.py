"""Contract tests for ContextVar forward_context and composed inference cache."""

import ast
import inspect
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
import torch

from astrai.config.model_config import ModelConfig
from astrai.inference.cache import (
    BlockPool,
    LatentSpec,
    PagedKVSpec,
    RecurrentSpec,
    cache_layout_from_config,
    register_cache_spec,
)
from astrai.inference.cache.specs import _CACHE_SPEC_REGISTRY
from astrai.inference.core.cache_manager import CacheManager
from astrai.model.architectures import AutoRegressiveLM, DecoderBlock, TransformerModel
from astrai.model.forward_context import get_forward_cache, use_forward_cache
from astrai.model.layers.attention import GDN, GQA, MLA


def _make_config(**overrides: Any) -> ModelConfig:
    backbone: Dict[str, Any] = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        max_position_embeddings=32,
        rms_norm_eps=1e-5,
        attention=dict(default_type="gqa", num_heads=4, num_kv_heads=2),
    )
    backbone.update(overrides)
    return ModelConfig.from_dict(backbone)


def test_model_has_no_kv_cache_parameter_or_inference_imports():
    for cls in (AutoRegressiveLM, TransformerModel, DecoderBlock, GQA, MLA, GDN):
        sig = inspect.signature(cls.forward)
        assert "kv_cache" not in sig.parameters, (
            f"{cls.__name__}.forward should not expose kv_cache parameter"
        )

    model_dir = Path("astrai/model")
    assert not (model_dir / "kv_cache.py").exists()
    for path in model_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("astrai.inference"), (
                    f"{path} imports upward from {node.module}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("astrai.inference"), (
                        f"{path} imports upward from {alias.name}"
                    )


def test_use_forward_cache_nesting_and_exception_reset():
    assert get_forward_cache() is None
    outer = object()
    inner = object()
    with use_forward_cache(outer):
        assert get_forward_cache() is outer
        with pytest.raises(RuntimeError, match="boom"):
            with use_forward_cache(inner):
                assert get_forward_cache() is inner
                raise RuntimeError("boom")
        assert get_forward_cache() is outer
    assert get_forward_cache() is None


def test_cache_layout_groups_hybrid_attention_types():
    cfg = _make_config(
        attention=dict(
            default_type="gqa",
            layers=["gqa", "mla", "gdn", "gqa"],
            num_heads=4,
            num_kv_heads=2,
            mla=dict(
                kv_lora_rank=8,
                q_lora_rank=8,
                qk_nope_head_dim=8,
                qk_rope_head_dim=4,
                v_head_dim=8,
            ),
            gdn=dict(
                num_key_heads=2,
                num_value_heads=4,
                key_head_dim=8,
                value_head_dim=8,
                conv_kernel_size=4,
            ),
        )
    )
    layout = cache_layout_from_config(cfg)
    assert layout.layer_types == ("gqa", "mla", "gdn", "gqa")
    assert layout.specs_of(PagedKVSpec)[0].layer_ids == (0, 3)
    assert layout.specs_of(LatentSpec)[0].layer_ids == (1,)
    assert layout.specs_of(RecurrentSpec)[0].layer_ids == (2,)


def test_cache_layout_custom_group_key_splits_heterogeneous_layers():
    saved = dict(_CACHE_SPEC_REGISTRY)
    try:

        def key_fn(config: ModelConfig, layer_id: int) -> Tuple[Any, ...]:
            return ("gqa_split", layer_id % 2)

        def builder(
            config: ModelConfig, layer_ids: Tuple[int, ...], key: Tuple[Any, ...]
        ) -> PagedKVSpec:
            return PagedKVSpec(layer_ids=layer_ids, n_kv_heads=2, head_dim=8)

        register_cache_spec("gqa", key_fn, builder)
        layout = cache_layout_from_config(_make_config())
        kv_specs = layout.specs_of(PagedKVSpec)
        assert [s.layer_ids for s in kv_specs] == [(0, 2), (1, 3)]
    finally:
        _CACHE_SPEC_REGISTRY.clear()
        _CACHE_SPEC_REGISTRY.update(saved)


def test_cache_layout_rejects_unknown_attention_type():
    cfg = _make_config(attention=dict(default_type="gqa", num_heads=4, num_kv_heads=2))
    saved = dict(_CACHE_SPEC_REGISTRY)
    try:
        _CACHE_SPEC_REGISTRY.pop("gqa")
        with pytest.raises(ValueError, match="Unsupported attention type"):
            cache_layout_from_config(cfg)
    finally:
        _CACHE_SPEC_REGISTRY.clear()
        _CACHE_SPEC_REGISTRY.update(saved)


def test_cache_manager_composes_controllers():
    cfg = _make_config(
        attention=dict(
            default_type="gqa",
            layers=["gqa", "gdn", "gqa", "gdn"],
            num_heads=4,
            num_kv_heads=2,
            gdn=dict(
                num_key_heads=2,
                num_value_heads=4,
                key_head_dim=8,
                value_head_dim=8,
                conv_kernel_size=4,
            ),
        )
    )
    layout = cache_layout_from_config(cfg)
    pool = BlockPool(
        layout,
        max_batch_size=2,
        max_seq_len=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        page_size=4,
        n_tokens=32,
        enable_prefix_cache=True,
    )
    manager = CacheManager(pool)
    assert len(manager._controllers) == 2
    for ctrl in manager._controllers:
        assert callable(ctrl.on_evict)
        assert callable(ctrl.clamp_lookup_end)
        assert callable(ctrl.constrain_prefill)
