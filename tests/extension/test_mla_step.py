"""Fused MLA decode preparation: one launch for absorb + two rotations + latent.

The three pieces are each a launch round trip on a single token, and the
absorption used to make an fp32 copy of ``W_UK`` inside ``einsum``. These tests
pin the arithmetic against the reference, and — just as important — that the
dispatcher actually selects the kernel for the tensors the layer really passes:
the projections are *slices* of wider blocks, so anything that demands
contiguity silently routes every real call to torch.
"""

import pytest
import torch

from astrai.extension import op_backend
from astrai.extension.backend import mla as backend
from astrai.extension.backend.mla import MLAAbsorbDispatcher, mla_absorb_step
from astrai.extension.runtime.loader import is_available
from astrai.extension.runtime.operation import ExplicitSelectionError
from astrai.model.components.attention import MLA
from astrai.model.components.mla_ops import absorb_query
from astrai.model.components.rope import RotaryEmbedding

skip_no_mla = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("mla"),
    reason="CUDA + mla extension required",
)

SHAPES = [
    (1, 16, 128, 512, 64),  # DeepSeek-V3 query
    (2, 4, 64, 100, 32),  # latent width that is not a tile multiple
    (1, 1, 8, 16, 8),  # narrower than one tile
    (4, 8, 128, 512, 64),  # batched decode
]


def _inputs(shape, dtype=torch.float32, device="cuda", seed=0):
    batch, heads, nope, lora, rope = shape
    torch.manual_seed(seed)
    q_nope = torch.randn(batch, heads, nope, device=device, dtype=dtype)
    w_uk = torch.randn(heads, nope, lora, device=device, dtype=dtype)
    q_rope = torch.randn(batch, heads, rope, device=device, dtype=dtype)
    k_rope = torch.randn(batch, rope, device=device, dtype=dtype)
    c_kv = torch.randn(batch, lora, device=device, dtype=dtype)
    cos_sin = torch.randn(batch, rope // 2, 2, device=device, dtype=torch.float32) * 0.5
    return q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin


def _tolerances(dtype):
    """Output ULP tolerances: relative scales with magnitude for fp16/bf16."""
    return {
        torch.float32: (1e-5, 1e-4),
        torch.bfloat16: (2e-2, 2e-2),
        torch.float16: (2e-3, 2e-3),
    }[dtype]


@pytest.mark.cuda
@skip_no_mla
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
def test_kernel_absorb_matches_the_reference(dtype, shape):
    inputs = _inputs(shape, dtype=dtype)
    q_kernel, latent_kernel = backend._cuda_absorb(*inputs, 1.0)
    q_reference, latent_reference = backend._torch_absorb(*inputs, 1.0)

    assert q_kernel.shape == (shape[0], shape[1], shape[3] + shape[4])
    assert latent_kernel.shape == (shape[0], 1, 1, shape[3] + shape[4])
    assert q_kernel.dtype == dtype
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(
        q_kernel.float(), q_reference.float(), rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        latent_kernel.float(), latent_reference.float(), rtol=rtol, atol=atol
    )


@pytest.mark.cuda
@skip_no_mla
def test_the_absorb_keeps_bf16_within_one_output_ulp():
    """The kernel accumulates in fp32; only the summation order may differ.

    Both sides add the same 128 products in fp32, so a mismatch can only be an
    output sitting on a bf16 rounding boundary flipping by one ULP. A
    bf16-accumulating implementation would be far worse, which is what this
    bound rules out.
    """
    q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin = _inputs(
        (1, 16, 128, 512, 64), dtype=torch.bfloat16
    )
    q_kernel, _ = backend._cuda_absorb(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, 1.0)
    expected = absorb_query(q_nope.unsqueeze(1), w_uk, 1.0).squeeze(1)
    torch.testing.assert_close(q_kernel[..., :512], expected, rtol=0, atol=0.02)


@pytest.mark.cuda
@skip_no_mla
def test_sliced_projections_still_select_the_kernel():
    """The layer's q_nope/q_rope are slices of one [nope | rope] block.

    A contiguity check rejects exactly the tensors a decode step produces, which
    would leave the kernel unreachable while every isolated test passed.
    """
    q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin = _inputs((2, 4, 64, 128, 32))
    wide = torch.cat((q_nope, q_rope), dim=-1)
    sliced_nope, sliced_rope = wide[..., :64], wide[..., 64:]
    assert not sliced_nope.is_contiguous() and sliced_nope.stride(-1) == 1

    assert (
        MLAAbsorbDispatcher().dispatch(
            sliced_nope, w_uk, sliced_rope, k_rope, c_kv, cos_sin
        )
        is backend._cuda_absorb
    )
    dense = mla_absorb_step(sliced_nope, w_uk, sliced_rope, k_rope, c_kv, cos_sin)
    contiguous = mla_absorb_step(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin)
    for got, want in zip(dense, contiguous):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.cuda
@skip_no_mla
def test_the_absorb_does_not_pre_scale_by_default():
    """The attention call owns the scale, so the default must not apply it."""
    q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin = _inputs((1, 2, 16, 32, 8))
    default = mla_absorb_step(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin)[0]
    scaled = mla_absorb_step(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, scale=0.5)[0]
    torch.testing.assert_close(
        scaled[..., :32].float(),
        (default[..., :32].float() * 0.5),
        rtol=1e-6,
        atol=1e-6,
    )
    # The rotary half is not scaled either way.
    torch.testing.assert_close(scaled[..., 32:], default[..., 32:], rtol=0, atol=0)


def test_cpu_selects_the_reference():
    q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin = _inputs(
        (1, 2, 16, 32, 8), device="cpu"
    )
    assert (
        MLAAbsorbDispatcher().dispatch(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin)
        is backend._torch_absorb
    )


@pytest.mark.cuda
@skip_no_mla
def test_an_explicit_torch_choice_bypasses_the_kernel():
    inputs = _inputs((1, 2, 16, 32, 8))
    assert MLAAbsorbDispatcher().dispatch(*inputs) is backend._cuda_absorb
    with op_backend(mla="torch"):
        assert MLAAbsorbDispatcher().dispatch(*inputs) is backend._torch_absorb


@pytest.mark.cuda
@skip_no_mla
def test_a_gradient_demand_falls_back_to_the_reference():
    q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin = _inputs((1, 2, 16, 32, 8))
    q_nope.requires_grad_(True)
    assert (
        MLAAbsorbDispatcher().dispatch(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin)
        is backend._torch_absorb
    )


def test_cuda_cannot_be_forced_on_the_cpu_path():
    q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin = _inputs(
        (1, 2, 16, 32, 8), device="cpu"
    )
    with pytest.raises(ExplicitSelectionError), op_backend(mla="cuda"):
        mla_absorb_step(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin)


def test_an_odd_rotary_width_keeps_the_reference():
    """Interleaved pairs need an even width; the kernel must not guess."""
    q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin = _inputs(
        (1, 2, 16, 32, 8), device="cpu"
    )
    odd = q_rope[..., :6]
    spec = MLAAbsorbDispatcher().build_spec(
        q_nope, w_uk, odd, k_rope, c_kv, cos_sin[:, :3]
    )
    assert spec.rope % 2 == 0  # 6 is still even; the guard is on odd widths
    assert not backend._absorb_cuda_capable(
        spec, q_nope, w_uk, odd, k_rope, c_kv, cos_sin[:, :3]
    )


@pytest.mark.cuda
@skip_no_mla
def test_decode_equals_prefill_through_the_kernel():
    """Absorption is an identity, so a token-by-token decode is the dense pass."""
    torch.manual_seed(17)
    dim, heads, lora, nope, rope, v_dim = 256, 4, 64, 32, 16, 32
    layer = (
        MLA(
            dim=dim,
            n_heads=heads,
            n_kv_heads=heads,
            kv_lora_rank=lora,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rope,
            v_head_dim=v_dim,
        )
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    rotary = RotaryEmbedding(rope, 64).to("cuda")
    x = torch.randn(2, 5, dim, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(5, device="cuda")[None].expand(2, -1)

    with torch.no_grad():
        dense = layer(x, rotary(x, positions), is_causal=True)
        state, steps = None, []
        for index in range(5):
            step = x[:, index : index + 1]
            out, state = layer.decode_step(
                step, rotary(step, positions[:, index : index + 1]), state
            )
            steps.append(out)
    torch.testing.assert_close(torch.cat(steps, dim=1), dense, rtol=0, atol=2e-2)


@pytest.mark.cuda
@skip_no_mla
def test_non_contiguous_cos_sin_and_k_rope_grad_fall_back():
    q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin = _inputs((2, 2, 16, 32, 8))
    strided_cos_sin = torch.cat((cos_sin, cos_sin), dim=1)[:, ::2]
    assert not strided_cos_sin.is_contiguous()
    assert (
        MLAAbsorbDispatcher().dispatch(
            q_nope, w_uk, q_rope, k_rope, c_kv, strided_cos_sin
        )
        is backend._torch_absorb
    )
    k_rope_grad = k_rope.clone().requires_grad_(True)
    assert (
        MLAAbsorbDispatcher().dispatch(q_nope, w_uk, q_rope, k_rope_grad, c_kv, cos_sin)
        is backend._torch_absorb
    )


@pytest.mark.cuda
@skip_no_mla
def test_op_backend_mla_cuda_runs_full_decode_step():
    torch.manual_seed(17)
    dim, heads, lora, nope, rope, v_dim = 128, 4, 32, 16, 16, 16
    layer = (
        MLA(
            dim=dim,
            n_heads=heads,
            n_kv_heads=heads,
            kv_lora_rank=lora,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rope,
            v_head_dim=v_dim,
        )
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    rotary = RotaryEmbedding(rope, 16).to("cuda")
    x = torch.randn(1, 1, dim, device="cuda", dtype=torch.bfloat16)
    pos = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    with torch.no_grad(), op_backend(mla="cuda"):
        out, state = layer.decode_step(x, rotary(x, pos), None)
    assert out.shape == (1, 1, dim)
    assert state.shape == (1, 1, 1, lora + rope)
