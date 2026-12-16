"""Numerical contracts for the MLA, GDN, RoPE and vision operators.

Each test states one property the operator layer has to keep, not one
implementation detail: absorption must be algebraically exact, a packed batch
must equal the same documents run alone, a window must equal an explicit band
mask, and an unknown RoPE scaling must fail instead of silently rotating
unscaled.
"""

import pytest
import torch

from astrai.config.model_config import ModelConfig
from astrai.extension.attention import native as torch_backend
from astrai.extension.gated_deltanet import gdn_chunk as chunk_gated_delta_rule
from astrai.extension.gated_deltanet import (
    gdn_chunk_varlen as chunk_gated_delta_rule_varlen,
)
from astrai.extension.gated_deltanet import recurrent_gated_delta_rule
from astrai.model.components.attention import GDN, MLA, GDNState
from astrai.model.components.rope import RotaryEmbedding
from astrai.model.components.vision import (
    PatchEmbed,
    Projector,
    SpatialMerge,
    VisionRotaryEmbedding,
    scatter_visual_embeddings,
)
from astrai.serialization.hf_adapter import _half_to_interleaved, convert_hf_weights


def test_unknown_rope_scaling_type_raises():
    with pytest.raises(ValueError, match="unsupported rope_scaling type"):
        RotaryEmbedding(8, 16, rope_scaling={"type": "mystery", "factor": 2.0})


def test_rope_scaling_requires_an_explicit_type():
    with pytest.raises(ValueError, match="explicit 'type'"):
        RotaryEmbedding(8, 16, rope_scaling={"factor": 2.0})


def test_linear_scaling_halves_the_frequency():
    plain = RotaryEmbedding(8, 16, base=1000.0)
    linear = RotaryEmbedding(
        8, 16, base=1000.0, rope_scaling={"type": "linear", "factor": 2.0}
    )
    positions = torch.arange(16)
    probe = positions.new_zeros(1, 16)
    # `linear` divides every frequency by the factor, so position p through the
    # scaled table is the same angle as position p / 2 through the plain one.
    assert torch.allclose(
        plain(probe, positions[None])[:, 1],
        linear(probe, positions[None])[:, 2],
        atol=1e-5,
    )


def test_table_grows_past_max_len():
    rope = RotaryEmbedding(8, 4)
    table = rope(torch.zeros(1, 9, 2), torch.arange(9)[None])
    assert table.shape == (1, 9, 4, 2)
    assert torch.isfinite(table).all()


def test_mrope_text_positions_match_one_dimensional_table():
    dim = 8
    rope = RotaryEmbedding(dim, 32, mrope_section=[1, 1, 2])
    positions = torch.arange(6)
    plain = rope(torch.zeros(1, 6, 2), positions[None])
    # A text token repeats its position on every axis.
    stacked = positions[None, None].expand(3, 1, 6)
    multimodal = rope(torch.zeros(1, 6, 2), stacked)
    assert multimodal.shape == plain.shape
    assert torch.allclose(multimodal, plain, atol=1e-6)


def test_mrope_requires_a_section_and_three_axes():
    rope = RotaryEmbedding(8, 32)
    with pytest.raises(ValueError, match="mrope_section"):
        rope(torch.zeros(1, 2, 2), torch.zeros(3, 1, 2, dtype=torch.long))
    rope = RotaryEmbedding(8, 32, mrope_section=[1, 1, 2])
    with pytest.raises(ValueError, match="three axes"):
        rope(torch.zeros(1, 2, 2), torch.zeros(2, 1, 2, dtype=torch.long))


def _tiny_mla(**overrides) -> MLA:
    torch.manual_seed(17)
    kwargs = dict(
        dim=16,
        n_heads=2,
        n_kv_heads=2,
        kv_lora_rank=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=3,
        norm_eps=1e-6,
        layer_id=0,
        n_layers=1,
    )
    kwargs.update(overrides)
    return MLA(**kwargs).eval()


def _decode_all(attn: MLA, x: torch.Tensor) -> torch.Tensor:
    """Run the absorbed decode path once per token and collect its outputs."""
    rotary = RotaryEmbedding(attn.qk_rope_head_dim, 32)
    state = None
    outputs = []
    for index in range(x.size(1)):
        step = x[:, index : index + 1]
        cos_sin = rotary(step, torch.tensor([[index]]))
        out, state = attn.decode_step(step, cos_sin, state)
        outputs.append(out)
    return torch.cat(outputs, dim=1)


def test_mla_absorbed_decode_reproduces_the_materialized_prefix():
    """Absorption folds W_UK into Q and W_UV into o_proj; the result must match."""
    attn = _tiny_mla()
    x = torch.randn(1, 5, 16)
    rotary = RotaryEmbedding(attn.qk_rope_head_dim, 32)
    materialized = attn(x, rotary(x, torch.arange(5)[None]), is_causal=True)
    decoded = _decode_all(attn, x)
    assert torch.allclose(decoded, materialized, atol=1e-4)


def test_mla_absorbed_decode_matches_with_a_query_gate():
    """The gate scales value channels, so gated layers un-absorb instead."""
    attn = _tiny_mla(use_gated_attention=True)
    x = torch.randn(1, 4, 16)
    rotary = RotaryEmbedding(attn.qk_rope_head_dim, 32)
    materialized = attn(x, rotary(x, torch.arange(4)[None]), is_causal=True)
    decoded = _decode_all(attn, x)
    assert torch.allclose(decoded, materialized, atol=1e-4)


def test_mla_low_rank_query_path_emits_a_full_width_query():
    """q_lora_rank only changes the parameterization, not the output width."""
    low_rank = _tiny_mla(q_lora_rank=6)
    x = torch.randn(1, 3, 16)
    rotary = RotaryEmbedding(low_rank.qk_rope_head_dim, 32)
    cos_sin = rotary(x, torch.arange(3)[None])
    assert low_rank.q_proj is None
    assert low_rank(x, cos_sin, is_causal=True).shape == (1, 3, 16)


def test_mla_rejects_a_value_width_the_paged_cache_cannot_hold():
    attn = _tiny_mla()  # v_head_dim=3 against head_dim=4
    x = torch.randn(1, 2, 16)
    rotary = RotaryEmbedding(attn.qk_rope_head_dim, 32)
    with pytest.raises(NotImplementedError, match="LatentStorage"):
        attn(x, rotary(x, torch.arange(2)[None]), kv_cache=object())


def test_mla_prefill_returns_the_latent_it_caches():
    attn = _tiny_mla()
    x = torch.randn(1, 3, 16)
    rotary = RotaryEmbedding(attn.qk_rope_head_dim, 32)
    out, latent = attn.prefill(x, rotary(x, torch.arange(3)[None]))
    assert out.shape == (1, 3, 16)
    assert latent.shape == (1, 3, 1, attn.kv_lora_rank + attn.qk_rope_head_dim)


def test_mla_absorbed_decode_rejects_qk_norm():
    x = torch.randn(1, 5, 16)
    qkn = _tiny_mla(use_qk_norm=True)
    rotary = RotaryEmbedding(qkn.qk_rope_head_dim, 32)
    with pytest.raises(NotImplementedError, match="use_qk_norm"):
        qkn.decode_step(x[:, :1], rotary(x[:, :1], torch.tensor([[0]])))


def test_mla_absorption_cache_invalidates_on_same_version_assign():
    attn = _tiny_mla()
    x = torch.randn(1, 1, 16)
    rotary = RotaryEmbedding(attn.qk_rope_head_dim, 32)
    # Load two distinct zero-version tensors via assign=True consecutively.
    sd1 = {k: torch.ones_like(v) * 0.1 for k, v in attn.state_dict().items()}
    attn.load_state_dict(sd1, assign=True)
    out1, _ = attn.decode_step(x, rotary(x, torch.tensor([[0]])))
    sd2 = dict(attn.state_dict())
    sd2["o_proj.weight"] = torch.zeros_like(sd2["o_proj.weight"])
    attn.load_state_dict(sd2, assign=True)
    out2, _ = attn.decode_step(x, rotary(x, torch.tensor([[0]])))
    assert out1.abs().max().item() > 0
    assert out2.abs().max().item() == 0.0


def _mla_hf_config(**overrides):
    kwargs = dict(
        attn_type="mla",
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        kv_lora_rank=6,
        mla_v_head_dim=4,
        num_hidden_layers=1,
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


def test_mla_conversion_renames_and_permutes_only_the_rope_rows():
    torch.manual_seed(53)
    config = _mla_hf_config()
    nope, rope, lora, heads, dim = 4, 4, 6, 2, 16
    hf = {
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": torch.randn(
            lora + rope, dim
        ),
        "model.layers.0.self_attn.kv_a_layernorm.weight": torch.randn(lora),
        "model.layers.0.self_attn.kv_b_proj.weight": torch.randn(
            heads * (nope + 4), lora
        ),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(
            heads * (nope + rope), dim
        ),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(dim, heads * 4),
    }
    source = {key: value.clone() for key, value in hf.items()}
    converted = convert_hf_weights(hf, config, None, strict=True)
    perm = _half_to_interleaved(rope)

    latent = converted["model.layers.0.attention.kv_a_proj.weight"]
    original = source["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"]
    # The latent half is untouched; the shared rotary rows become interleaved.
    assert torch.equal(latent[:lora], original[:lora])
    assert torch.equal(latent[lora:], original[lora:][perm])
    assert torch.equal(
        converted["model.layers.0.attention.kv_norm.weight"],
        source["model.layers.0.self_attn.kv_a_layernorm.weight"],
    )

    query = converted["model.layers.0.attention.q_proj.weight"].reshape(
        heads, nope + rope, dim
    )
    reference = source["model.layers.0.self_attn.q_proj.weight"].reshape(
        heads, nope + rope, dim
    )
    assert torch.equal(query[:, :nope], reference[:, :nope])
    assert torch.equal(query[:, nope:], reference[:, nope:][:, perm])

    # kv_b_proj keeps its per-head [key | value] grouping and o_proj its layout.
    assert torch.equal(
        converted["model.layers.0.attention.kv_b_proj.weight"],
        source["model.layers.0.self_attn.kv_b_proj.weight"],
    )
    assert torch.equal(
        converted["model.layers.0.attention.o_proj.weight"],
        source["model.layers.0.self_attn.o_proj.weight"],
    )


def test_mla_conversion_rejects_a_kv_b_proj_of_the_wrong_width():
    config = _mla_hf_config()
    hf = {"model.layers.0.self_attn.kv_b_proj.weight": torch.randn(9, 6)}
    with pytest.raises(ValueError, match="keys \\| 4 values"):
        convert_hf_weights(hf, config, None)


def test_mla_conversion_maps_the_low_rank_query_path():
    torch.manual_seed(59)
    config = _mla_hf_config(mla_q_lora_rank=5)
    nope, rope, dim = 4, 4, 16
    hf = {
        "model.layers.0.self_attn.q_a_proj.weight": torch.randn(5, dim),
        "model.layers.0.self_attn.q_a_layernorm.weight": torch.randn(5),
        "model.layers.0.self_attn.q_b_proj.weight": torch.randn(2 * (nope + rope), 5),
    }
    source = {key: value.clone() for key, value in hf.items()}
    converted = convert_hf_weights(hf, config, None, strict=True)
    assert torch.equal(
        converted["model.layers.0.attention.q_a_proj.weight"],
        source["model.layers.0.self_attn.q_a_proj.weight"],
    )
    assert torch.equal(
        converted["model.layers.0.attention.q_a_norm.weight"],
        source["model.layers.0.self_attn.q_a_layernorm.weight"],
    )
    perm = _half_to_interleaved(rope)
    query = converted["model.layers.0.attention.q_b_proj.weight"].reshape(
        2, nope + rope, 5
    )
    reference = source["model.layers.0.self_attn.q_b_proj.weight"].reshape(
        2, nope + rope, 5
    )
    assert torch.equal(query[:, nope:], reference[:, nope:][:, perm])


def _gdn_inputs(batch=1, seq=7, heads=2, key_dim=3, value_dim=2):
    torch.manual_seed(23)
    q = torch.randn(batch, seq, heads, key_dim)
    k = torch.randn(batch, seq, heads, key_dim)
    v = torch.randn(batch, seq, heads, value_dim)
    g = -torch.rand(batch, seq, heads)
    beta = torch.rand(batch, seq, heads)
    return q, k, v, g, beta


def test_chunked_rule_matches_the_per_token_definition():
    inputs = _gdn_inputs()
    chunked, _ = chunk_gated_delta_rule(*inputs)
    stepwise, _ = recurrent_gated_delta_rule(*inputs)
    assert torch.allclose(chunked, stepwise, atol=1e-5)


def test_packed_documents_match_running_them_alone():
    inputs = _gdn_inputs()
    boundaries = [0, 3, 7]
    packed, _ = chunk_gated_delta_rule_varlen(*inputs, boundaries)
    pieces = [
        chunk_gated_delta_rule(*(tensor[:, start:end] for tensor in inputs))[0]
        for start, end in zip(boundaries, boundaries[1:])
    ]
    assert torch.allclose(packed, torch.cat(pieces, dim=1), atol=1e-5)


def test_packed_documents_reject_inconsistent_offsets():
    inputs = _gdn_inputs()
    with pytest.raises(ValueError, match="start at zero"):
        chunk_gated_delta_rule_varlen(*inputs, [1, 7])


def test_gdn_packed_documents_do_not_leak_across_boundaries():
    """A document's first tokens must not see the previous document, conv included."""
    torch.manual_seed(71)
    layer = GDN(dim=16, n_heads=2, gdn_num_key_heads=2, gdn_conv_kernel_size=4)
    layer.eval()
    x = torch.randn(1, 9, 16)
    boundaries = [0, 4, 9]
    packed = layer(x, cu_seqlens=torch.tensor(boundaries))
    pieces = [layer(x[:, start:end]) for start, end in zip(boundaries, boundaries[1:])]
    assert torch.allclose(packed, torch.cat(pieces, dim=1), atol=1e-6)


def test_gdn_packed_prefill_returns_one_state_per_document():
    torch.manual_seed(73)
    layer = GDN(dim=16, n_heads=2, gdn_num_key_heads=2, gdn_conv_kernel_size=4)
    layer.eval()
    x = torch.randn(1, 9, 16)
    boundaries = [0, 4, 9]
    packed_out, packed_state = layer.prefill(x, cu_seqlens=torch.tensor(boundaries))
    outputs, states = [], []
    for start, end in zip(boundaries, boundaries[1:]):
        out, state = layer.prefill(x[:, start:end])
        outputs.append(out)
        states.append(state)
    assert torch.allclose(packed_out, torch.cat(outputs, dim=1), atol=1e-6)
    # Documents are flattened in order, so a 1-row batch slices cleanly.
    assert packed_state.recurrent.shape[0] == len(states)
    assert packed_state.conv.shape[0] == len(states)
    for index, state in enumerate(states):
        assert torch.allclose(
            packed_state.recurrent[index], state.recurrent[0], atol=1e-6
        )
        assert torch.allclose(packed_state.conv[index], state.conv[0], atol=1e-6)


def test_gdn_decode_continues_the_packed_prefill_state():
    """A document decoded from its own state row must match the full-sequence run."""
    torch.manual_seed(79)
    layer = GDN(dim=16, n_heads=2, gdn_num_key_heads=2, gdn_conv_kernel_size=4)
    layer.eval()
    x = torch.randn(1, 8, 16)
    _, state = layer.prefill(x[:, :4], cu_seqlens=None)
    step = layer.decode_step(x[:, 4:5], state)
    full, _ = layer.prefill(x[:, :5])
    assert torch.allclose(step[0][:, 0], full[:, 4], atol=1e-5)


def test_non_causal_masks_stay_non_causal():
    """Non-causal attention with an all-True mask must stay non-causal."""
    from astrai.extension import mla_attention

    torch.manual_seed(39)
    q, k, v = (torch.randn(1, 5, 2, 8) for _ in range(3))
    all_true = torch.ones(1, 1, 5, 5, dtype=torch.bool)
    torch.testing.assert_close(
        mla_attention(q, k, v, is_causal=False, mask=all_true),
        mla_attention(q, k, v, is_causal=False),
    )
    kc = torch.zeros(2, 4, 2, 8)
    vc = torch.zeros(2, 4, 2, 8)
    past = torch.zeros(1, dtype=torch.int32)
    pages = torch.tensor([[0, 1]], dtype=torch.int32)
    torch.testing.assert_close(
        torch_backend.forward_cache(
            q, kc.clone(), vc.clone(), k, v, past, pages, None, all_true, False
        ),
        torch_backend.forward_cache(
            q, kc.clone(), vc.clone(), k, v, past, pages, None, None, False
        ),
    )


def test_yarn_scaling_matches_hf_pair_ramp_and_mscale():
    """YaRN ramp operates on pair indices 0..dim/2-1 and honours mscale/mscale_all_dim."""
    import math

    from astrai.model.components.rope import _inv_freq, _yarn_correction_range

    dim, base, factor, max_pos = 64, 10000.0, 4.0, 4096
    rope = RotaryEmbedding(
        dim,
        max_pos,
        base=base,
        rope_scaling={
            "type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": max_pos,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
        },
    )
    # Equal mscale and mscale_all_dim cancel to an attention_scaling of 1.0.
    assert rope._attention_scaling == pytest.approx(1.0)
    low, high = _yarn_correction_range(dim, base, max_pos, 32.0, 1.0)
    assert high <= dim // 2 - 1
    ramp = torch.clamp(
        (torch.arange(dim // 2, dtype=torch.float64) - low) / (high - low), 0.0, 1.0
    )
    inv_base = _inv_freq(dim, base, None)
    expected_inv = inv_base * (1.0 - ramp) + (inv_base / factor) * ramp
    angles = torch.outer(torch.arange(4, dtype=torch.float64), expected_inv).float()
    expected = torch.stack((angles.cos(), angles.sin()), dim=-1)
    torch.testing.assert_close(rope.freqs_cis[:4], expected, rtol=1e-5, atol=1e-5)

    # Single mscale scales the table by 0.1 * mscale * log(factor) + 1.0.
    scaled = RotaryEmbedding(
        dim,
        max_pos,
        base=base,
        rope_scaling={"type": "yarn", "factor": factor, "mscale": 0.5},
    )
    assert scaled._attention_scaling == pytest.approx(
        0.1 * 0.5 * math.log(factor) + 1.0
    )


def test_patch_embed_then_spatial_merge_lands_on_language_tokens():
    torch.manual_seed(41)
    embed = PatchEmbed(hidden_size=8, patch_size=14, temporal_patch_size=2)
    # Two 2x2 images, unfolded: one row per patch, two repeated frames each.
    pixels = torch.randn(8, 3, 2, 14, 14)
    tokens = embed(pixels)
    assert tokens.shape == (8, 8)
    with pytest.raises(ValueError, match="one 14x14 patch"):
        embed(torch.randn(2, 3, 1, 28, 28))
    with pytest.raises(ValueError, match="at most 2 frames"):
        embed(torch.randn(2, 3, 4, 14, 14))

    merge = SpatialMerge(merge_size=2)
    merged = merge(tokens, torch.tensor([[1, 2, 2], [1, 2, 2]]))
    assert merged.shape == (2, 32)
    assert torch.allclose(merged[0], tokens[:4].reshape(-1))

    empty = merge(torch.empty(0, 8), torch.empty(0, 3, dtype=torch.long))
    assert empty.shape == (0, 32)
    assert Projector(vision_dim=32, decoder_dim=16)(empty).shape == (0, 16)


def test_vision_rotary_covers_both_axes():
    rotary = VisionRotaryEmbedding(head_dim=8)
    table = rotary(torch.tensor([[1, 2, 3]]))
    assert table.shape == (6, 4, 2)
    # The first token sits at (0, 0): every angle is zero, so cos/sin is (1, 0).
    assert torch.allclose(table[0, :, 0], torch.ones(4))
    assert torch.allclose(table[0, :, 1], torch.zeros(4))


def test_projector_maps_vision_width_to_decoder_width():
    projector = Projector(vision_dim=8, decoder_dim=16)
    assert projector(torch.randn(5, 8)).shape == (5, 16)


def test_scatter_places_visual_rows_in_placeholder_order():
    embeddings = torch.zeros(1, 4, 3)
    mask = torch.tensor([[False, True, False, True]])
    visual = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = scatter_visual_embeddings(embeddings, mask, visual)
    assert torch.allclose(out[0, 1], visual[0])
    assert torch.allclose(out[0, 3], visual[1])
    assert torch.count_nonzero(out) == 6
    with pytest.raises(ValueError, match="placeholder"):
        scatter_visual_embeddings(embeddings, mask, visual[:1])


def _tiny_multimodal_config(**overrides):
    """A decoder small enough to run on CPU, with a vision block attached."""
    kwargs = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        mrope_section=[1, 1, 2],
        image_token_id=63,
        vision={
            "patch_size": 2,
            "temporal_patch_size": 1,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_heads": 4,
            "intermediate_size": 32,
            "spatial_merge_size": 2,
            "deepstack_layers": [0],
        },
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


def test_multimodal_forward_reaches_the_decoder_through_the_placeholders():
    """The pixels must reach the token stream, and only where causality allows."""
    from astrai.model.autoregressive_lm import AutoRegressiveLM

    torch.manual_seed(101)
    model = AutoRegressiveLM(_tiny_multimodal_config()).eval()
    # One 4x4-patch image, merged by 2 into 4 language tokens.
    grid = torch.tensor([[1, 4, 4]])
    input_ids = torch.tensor([[5, 63, 63, 63, 63, 7, 8]])
    logits = []
    for seed in (7, 8):
        pixels = torch.randn(
            16, 3, 1, 2, 2, generator=torch.Generator().manual_seed(seed)
        )
        with torch.no_grad():
            logits.append(
                model(input_ids=input_ids, pixel_values=pixels, grid_thw=grid)
            )

    assert logits[0]["logits"].shape == (1, 7, 64)
    first, second = (item["logits"] for item in logits)
    # The leading text token is causal and sits before the image, so the pixels
    # cannot reach it; the placeholder positions must move with them.
    assert torch.equal(first[0, 0], second[0, 0])
    assert not torch.allclose(first[0, 1:5], second[0, 1:5])


def test_mrope_and_vision_rotary_survive_bfloat16():
    from astrai.model.autoregressive_lm import AutoRegressiveLM

    torch.manual_seed(103)
    model = AutoRegressiveLM(_tiny_multimodal_config()).eval()
    expected_inv_freq = model.vision_tower.rotary.inv_freq.clone()
    expected_freqs = {
        name: emb.freqs_cis.clone()
        for name, emb in model.model.rotary_embeddings.items()
    }
    assert expected_inv_freq.dtype == torch.float64
    for table in expected_freqs.values():
        assert table.dtype == torch.float32

    model.bfloat16()
    assert model.vision_tower.rotary.inv_freq.dtype == torch.float64
    assert torch.equal(model.vision_tower.rotary.inv_freq, expected_inv_freq)
    for name, emb in model.model.rotary_embeddings.items():
        assert emb.freqs_cis.dtype == torch.float32
        assert torch.equal(emb.freqs_cis, expected_freqs[name])

    # model.to(dtype=...) must also keep rotary buffers at full precision.
    model.to(dtype=torch.float16)
    assert model.vision_tower.rotary.inv_freq.dtype == torch.float64
    assert torch.equal(model.vision_tower.rotary.inv_freq, expected_inv_freq)
    for name, emb in model.model.rotary_embeddings.items():
        assert emb.freqs_cis.dtype == torch.float32
        assert torch.equal(emb.freqs_cis, expected_freqs[name])

    model.to(dtype=torch.bfloat16)
    grid = torch.tensor([[1, 4, 4]])
    input_ids = torch.tensor([[5, 63, 63, 63, 63, 7, 8]])
    pixels = torch.randn(16, 3, 1, 2, 2, dtype=torch.bfloat16)
    with torch.no_grad():
        out = model(input_ids=input_ids, pixel_values=pixels, grid_thw=grid)
    assert out["logits"].shape == (1, 7, 64)
    assert out["logits"].dtype == torch.bfloat16

    if torch.cuda.is_available():
        model.to(device="cuda", dtype=torch.bfloat16)
        assert model.vision_tower.rotary.inv_freq.device.type == "cuda"
        assert model.vision_tower.rotary.inv_freq.dtype == torch.float64
        assert torch.equal(model.vision_tower.rotary.inv_freq.cpu(), expected_inv_freq)
        for name, emb in model.model.rotary_embeddings.items():
            assert emb.freqs_cis.device.type == "cuda"
            assert emb.freqs_cis.dtype == torch.float32
            assert torch.equal(emb.freqs_cis.cpu(), expected_freqs[name])

    # Materializing off meta via to_empty must rebuild exact rotary tables.
    meta_model = AutoRegressiveLM(_tiny_multimodal_config()).to("meta")
    meta_model.to_empty(device="cpu")
    assert meta_model.vision_tower.rotary.inv_freq.dtype == torch.float64
    assert torch.equal(meta_model.vision_tower.rotary.inv_freq, expected_inv_freq)
    for name, emb in meta_model.model.rotary_embeddings.items():
        assert emb.freqs_cis.dtype == torch.float32
        assert torch.equal(emb.freqs_cis, expected_freqs[name])


def test_dynamic_ntk_rope_reverts_after_long_sequence():
    rope = RotaryEmbedding(
        dim=8,
        max_len=16,
        base=10000.0,
        rope_scaling={"type": "dynamic", "factor": 2.0},
    )
    short = torch.empty(1, 8, 8)
    long = torch.empty(1, 32, 8)

    baseline = rope(short).clone()
    scaled = rope(long)
    assert not torch.allclose(scaled[:, :8], baseline)

    reverted = rope(short)
    assert rope.freqs_cis.shape[0] == 16
    torch.testing.assert_close(reverted, baseline)


def test_mla_cached_prefill_honors_attn_mask_with_past_tokens():
    from astrai.model.kv_cache import LatentSpec, LatentStorage, PrefillKVCache

    torch.manual_seed(107)
    attn = _tiny_mla().eval()
    rope = RotaryEmbedding(dim=attn.qk_rope_head_dim, max_len=32)

    prefix = torch.randn(1, 4, attn.dim)
    suffix = torch.randn(1, 3, attn.dim)
    full = torch.cat([prefix, suffix], dim=1)
    rot_prefix = rope(prefix, torch.arange(4))
    rot_suffix = rope(suffix, torch.arange(4, 7))
    rot_full = rope(full, torch.arange(7))

    spec = LatentSpec(
        n_layers=1,
        kv_lora_rank=attn.kv_lora_rank,
        qk_rope_head_dim=attn.qk_rope_head_dim,
    )
    storage = LatentStorage(
        size=16,
        spec=spec,
        page_size=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    page_table = torch.tensor([[0, 1]], dtype=torch.int32)
    cache_prefix = PrefillKVCache(
        k_buffer=None,
        v_buffer=None,
        page_table=page_table,
        cache_seqlens=torch.tensor([0], dtype=torch.int32),
        cu_seqlens_q=None,
        latent=storage,
    )
    with torch.no_grad():
        attn(prefix, rot_prefix, kv_cache=cache_prefix, is_causal=True)

        # Mask out past key positions 0 and 1 during continuation prefill.
        key_mask = torch.tensor([[False, False, True, True, True, True, True]])
        cache_suffix = PrefillKVCache(
            k_buffer=None,
            v_buffer=None,
            page_table=page_table,
            cache_seqlens=torch.tensor([4], dtype=torch.int32),
            cu_seqlens_q=None,
            latent=storage,
        )
        masked_cached = attn(
            suffix,
            rot_suffix,
            kv_cache=cache_suffix,
            attn_mask=key_mask,
            is_causal=True,
        )
        # Re-run on fresh cache without mask to verify the mask actually took effect.
        storage_unmasked = LatentStorage(
            size=16,
            spec=spec,
            page_size=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        attn(
            prefix,
            rot_prefix,
            kv_cache=PrefillKVCache(
                k_buffer=None,
                v_buffer=None,
                page_table=page_table,
                cache_seqlens=torch.tensor([0], dtype=torch.int32),
                cu_seqlens_q=None,
                latent=storage_unmasked,
            ),
            is_causal=True,
        )
        unmasked_cached = attn(
            suffix,
            rot_suffix,
            kv_cache=PrefillKVCache(
                k_buffer=None,
                v_buffer=None,
                page_table=page_table,
                cache_seqlens=torch.tensor([4], dtype=torch.int32),
                cu_seqlens_q=None,
                latent=storage_unmasked,
            ),
            is_causal=True,
        )
        ref_full = attn(full, rot_full, attn_mask=key_mask, is_causal=True)

    torch.testing.assert_close(masked_cached, ref_full[:, 4:], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(masked_cached, unmasked_cached)


def test_gdn_packed_prefill_carries_per_document_state():
    """Packed prompt continuation must carry each document's own conv/recurrent state."""
    torch.manual_seed(83)
    layer = GDN(dim=16, n_heads=2, gdn_num_key_heads=2, gdn_conv_kernel_size=4)
    layer.eval()
    x = torch.randn(1, 14, 16)
    first_boundaries = [0, 3, 8, 14]
    second_boundaries = [0, 2, 6, 12]
    # Build per-document initial states from the first document prompts.
    conv, rec = [], []
    for start, end in zip(first_boundaries, first_boundaries[1:]):
        _, state = layer.prefill(x[:, start:end])
        conv.append(state.conv[0])
        rec.append(state.recurrent[0])
    state = GDNState(conv=torch.stack(conv, dim=0), recurrent=torch.stack(rec, dim=0))
    x2 = torch.randn(1, 12, 16)
    packed_out, packed_state = layer.prefill(
        x2, state=state, cu_seqlens=torch.tensor(second_boundaries)
    )
    outs, convs, recs = [], [], []
    for index, (start, end) in enumerate(zip(second_boundaries, second_boundaries[1:])):
        out, next_state = layer.prefill(
            x2[:, start:end],
            state=GDNState(
                conv=state.conv[index : index + 1],
                recurrent=state.recurrent[index : index + 1],
            ),
        )
        outs.append(out)
        convs.append(next_state.conv[0])
        recs.append(next_state.recurrent[0])
    assert torch.allclose(packed_out, torch.cat(outs, dim=1), atol=1e-6)
    assert torch.allclose(packed_state.conv, torch.stack(convs), atol=1e-6)
    assert torch.allclose(packed_state.recurrent, torch.stack(recs), atol=1e-6)
