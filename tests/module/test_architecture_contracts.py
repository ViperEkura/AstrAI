"""Contract tests for the refactored model/architectures and model/layers layout."""

import ast
from pathlib import Path
from typing import Dict

import pytest
import torch

from astrai.config.model_config import ModelConfig
from astrai.model.architectures import (
    AutoRegressiveLM,
    EmbeddingEncoder,
    ValueModel,
)
from astrai.model.layers.attention import GDN, GQA, MLA, AttnFactory, BaseAttention
from astrai.model.layers.ffn import BaseFFN, FFNFactory
from astrai.model.layers.vision import VisionMLP


def _make_config(**backbone_overrides) -> ModelConfig:
    backbone: Dict = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        max_position_embeddings=32,
        rms_norm_eps=1e-5,
        attention=dict(default_type="gqa", num_heads=4, num_kv_heads=2),
    )
    backbone.update(backbone_overrides)
    return ModelConfig.from_dict(backbone)


def test_ffn_type_for_layer_rules():
    dense = _make_config(ffn_type="mlp").backbone
    assert [dense.ffn_type_for_layer(i) for i in range(4)] == ["mlp"] * 4

    moe = _make_config(
        ffn_type="moe",
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        mlp_only_layers=[0],
        decoder_sparse_step=2,
    ).backbone
    assert [moe.ffn_type_for_layer(i) for i in range(4)] == [
        "mlp",
        "moe",
        "mlp",
        "moe",
    ]


def test_attention_and_ffn_factory_contracts():
    assert issubclass(GQA, BaseAttention)
    assert issubclass(MLA, BaseAttention)
    assert issubclass(GDN, BaseAttention)
    assert AttnFactory.get_component_class("gqa") is GQA
    assert AttnFactory.get_component_class("mla") is MLA
    assert AttnFactory.get_component_class("gdn") is GDN

    for name in ("mlp", "moe"):
        assert issubclass(FFNFactory.get_component_class(name), BaseFFN)

    assert VisionMLP is not FFNFactory.get_component_class("mlp")


def test_attention_rotary_dim_polymorphism():
    gqa_cfg = _make_config(
        attention=dict(
            default_type="gqa", num_heads=4, num_kv_heads=2, gqa=dict(rotary_dim=6)
        )
    ).backbone
    assert GQA.rotary_dim(gqa_cfg) == 6

    gqa_default_cfg = _make_config(
        attention=dict(default_type="gqa", num_heads=4, num_kv_heads=2)
    ).backbone
    assert GQA.rotary_dim(gqa_default_cfg) == 8

    mla_cfg = _make_config(
        attention=dict(
            default_type="mla",
            num_heads=4,
            mla=dict(
                kv_lora_rank=8,
                q_lora_rank=8,
                qk_nope_head_dim=8,
                qk_rope_head_dim=4,
                v_head_dim=8,
            ),
        )
    ).backbone
    assert MLA.rotary_dim(mla_cfg) == 4
    assert GDN.rotary_dim(gqa_default_cfg) is None


@pytest.mark.parametrize("model_cls", [ValueModel, EmbeddingEncoder])
def test_automodel_ignored_checkpoint_prefixes(model_cls):
    cfg = _make_config(tie_word_embeddings=False)
    policy = AutoRegressiveLM(cfg)
    wrapper = model_cls(cfg)
    assert wrapper.ignored_checkpoint_prefixes == ("lm_head.",)

    policy_sd = dict(policy.state_dict())
    # lm_head.* keys are dropped by AutoModel.load_state_dict; strict=False
    # only needs to tolerate the new wrapper head (e.g. value_head.*).
    wrapper.load_state_dict(policy_sd, strict=False)

    bad_sd = dict(wrapper.state_dict())
    bad_sd["unexpected.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        wrapper.load_state_dict(bad_sd, strict=True)


def test_embedding_encoder_pooling_validation():
    for pooling in ("mean", "cls", "last"):
        cfg = _make_config()
        cfg.embedding = type(
            "EmbCfg", (), {"pooling_type": pooling, "normalize_embeddings": False}
        )()
        encoder = EmbeddingEncoder(cfg)
        assert encoder.pooling_type == pooling

    bad_cfg = _make_config()
    bad_cfg.embedding = type(
        "EmbCfg", (), {"pooling_type": "invalid", "normalize_embeddings": False}
    )()
    with pytest.raises(ValueError, match="Unsupported pooling_type"):
        EmbeddingEncoder(bad_cfg)


def test_layers_have_no_upward_architecture_imports():
    layers_dir = Path("astrai/model/layers")
    for path in layers_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("astrai.model.architectures"), (
                    f"{path} imports upward from {node.module}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("astrai.model.architectures"), (
                        f"{path} imports upward from {alias.name}"
                    )
