import pytest
import torch

from astrai.config import ConfigFactory
from astrai.inference.worker.model_runner import (
    fuse_inference_projections,
    refresh_fused_projections,
)
from astrai.model import AutoRegressiveLM


def _make_small_model(device: str, dtype: torch.dtype) -> AutoRegressiveLM:
    cfg = ConfigFactory.load(
        {
            "vocab_size": 256,
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
        }
    )
    return AutoRegressiveLM(cfg).to(device=device, dtype=dtype).eval()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
@torch.inference_mode()
def test_projection_fusion_matches_unfused_and_preserves_state_dict(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(0)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = _make_small_model(device, dtype)
    keys_before = set(model.state_dict().keys())

    input_ids = torch.randint(0, 256, (2, 4), device=device)
    ref = model(input_ids)["logits"]

    fused_count = fuse_inference_projections(model)
    assert fused_count == 4  # 2 GQA + 2 MLP layers
    assert set(model.state_dict().keys()) == keys_before

    actual = model(input_ids)["logits"]
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)


@pytest.mark.cuda
@torch.inference_mode()
def test_refresh_fused_projections_updates_in_place_for_cuda_graph():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(1)
    model = _make_small_model("cuda", torch.bfloat16)
    fuse_inference_projections(model)

    layer0 = model.model.layers[0]
    qkv_ptr = layer0.attention._fused_qkv_weight.data_ptr()
    mlp_ptr = layer0.mlp._fused_up_gate_weight.data_ptr()

    input_ids = torch.randint(0, 256, (2, 3), device="cuda")
    before = model(input_ids)["logits"].clone()

    # Mutate underlying weights in-place (simulating RL policy weight sync).
    layer0.attention.q_proj.weight.mul_(2.0)
    layer0.mlp.up.weight.mul_(2.0)
    refresh_fused_projections(model)

    # Fused weight addresses stay stable for captured CUDA Graphs.
    assert layer0.attention._fused_qkv_weight.data_ptr() == qkv_ptr
    assert layer0.mlp._fused_up_gate_weight.data_ptr() == mlp_ptr

    after = model(input_ids)["logits"]
    assert not torch.allclose(before, after)

    for mod in model.modules():
        fn = getattr(mod, "unfuse_inference_projections", None)
        if callable(fn):
            fn()
    ref_after = model(input_ids)["logits"]
    torch.testing.assert_close(after, ref_after, atol=3e-2, rtol=3e-2)
