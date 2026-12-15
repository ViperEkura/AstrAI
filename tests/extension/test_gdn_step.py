"""Fused GDN decode step: the kernel must reproduce the reference exactly.

The step is the one GDN operator that runs once per generated token, which is
also what makes it worth fusing: torch needs four passes and materializes two
``[B, H, K, V]`` temporaries per step, while the kernel does one launch and moves
the state through HBM once each way. These tests pin the two properties that
make the substitution safe — the same arithmetic, and a state the caller keeps
owning — plus the selection rules that decide when it happens at all.
"""

import pytest
import torch

from astrai.extension import op_backend
from astrai.extension.gated_deltanet import gdn_chunk as chunk_gated_delta_rule
from astrai.extension.gated_deltanet import gdn_step, gdn_step_dispatcher
from astrai.extension.gated_deltanet import gdn_step as recurrent_gated_delta_rule_step
from astrai.extension.gated_deltanet import step as backend
from astrai.extension.runtime import ExplicitSelectionError, is_available

skip_no_step = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)

SHAPES = [
    (1, 2, 4, 3),  # narrower than one column tile
    (2, 4, 64, 128),  # the Qwen3.5 linear-attention head
    (1, 16, 128, 128),  # full width, one sequence
    (3, 2, 128, 33),  # a value width that is not a tile multiple
    (1, 2, 32, 64),  # exactly one key row block
]


def _inputs(shape, dtype=torch.float32, device="cuda", seed=0):
    batch, heads, key_dim, value_dim = shape
    torch.manual_seed(seed)
    q = torch.randn(batch, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn(batch, heads, key_dim, device=device, dtype=dtype)
    v = torch.randn(batch, heads, value_dim, device=device, dtype=dtype)
    g = -torch.rand(batch, heads, device=device)
    beta = torch.rand(batch, heads, device=device)
    state = torch.randn(batch, heads, key_dim, value_dim, device=device)
    return q, k, v, g, beta, state


def _tolerances(dtype):
    """Output ULP tolerances: relative scales with magnitude for fp16/bf16."""
    return {
        torch.float32: (1e-5, 1e-6),
        torch.bfloat16: (2e-2, 2e-2),
        torch.float16: (2e-3, 2e-3),
    }[dtype]


@pytest.mark.cuda
@skip_no_step
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
def test_kernel_step_matches_the_reference(dtype, shape):
    inputs = _inputs(shape, dtype=dtype)
    # The reference is fp32 and returns fp32; the kernel owns the same state.
    out_kernel, state_kernel = backend._cuda_step(*inputs)
    out_reference, state_reference = backend._torch_step(*inputs)

    assert state_kernel.dtype == torch.float32
    assert out_kernel.dtype == dtype
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(state_kernel, state_reference, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        out_kernel.float(), out_reference.float(), rtol=rtol, atol=atol
    )


@pytest.mark.cuda
@skip_no_step
def test_the_step_returns_a_new_state_and_leaves_the_input_alone():
    inputs = _inputs((2, 4, 64, 32))
    state = inputs[-1]
    snapshot = state.clone()

    _, new_state = gdn_step(*inputs)

    assert new_state.data_ptr() != state.data_ptr()
    torch.testing.assert_close(state, snapshot, rtol=0, atol=0)


@pytest.mark.cuda
@skip_no_step
def test_an_extreme_gate_and_a_zero_write_gate_stay_exact():
    """``g = 0`` means no decay and ``beta = 0`` means no write at all."""
    q, k, v, _, _, state = _inputs((1, 2, 8, 8))
    g = torch.tensor([[0.0, -40.0]], device="cuda")
    beta = torch.tensor([[0.0, 1.0]], device="cuda")

    out_kernel, state_kernel = backend._cuda_step(q, k, v, g, beta, state)
    out_reference, state_reference = backend._torch_step(q, k, v, g, beta, state)
    torch.testing.assert_close(state_kernel, state_reference, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_kernel, out_reference, rtol=1e-5, atol=1e-5)


@pytest.mark.cuda
@skip_no_step
def test_chained_kernel_steps_reproduce_a_single_chunked_pass():
    """Decode really does continue the prefill: step T times equals one call."""
    batch, heads, seq, dim = 1, 2, 9, 16
    torch.manual_seed(23)
    q = torch.randn(batch, seq, heads, dim, device="cuda")
    k = torch.randn(batch, seq, heads, dim, device="cuda")
    v = torch.randn(batch, seq, heads, dim, device="cuda")
    g = -torch.rand(batch, seq, heads, device="cuda")
    beta = torch.rand(batch, seq, heads, device="cuda")

    chunked, _ = chunk_gated_delta_rule(q, k, v, g, beta)

    state = torch.zeros(batch, heads, dim, dim, device="cuda")
    steps = []
    for index in range(seq):
        out, state = recurrent_gated_delta_rule_step(
            q[:, index], k[:, index], v[:, index], g[:, index], beta[:, index], state
        )
        steps.append(out)
    steady = torch.stack(steps, dim=1)

    torch.testing.assert_close(steady, chunked, rtol=0, atol=1e-5)


def test_cpu_selects_the_reference():
    q, k, v, g, beta, state = _inputs((1, 2, 8, 8), device="cpu")
    selected = gdn_step_dispatcher.select(q, k, v, g, beta, state)
    assert selected is backend._torch_step


@pytest.mark.cuda
@skip_no_step
def test_cuda_selects_the_kernel_and_an_explicit_choice_wins():
    inputs = _inputs((1, 2, 8, 8))
    assert gdn_step_dispatcher.select(*inputs) is backend._cuda_step
    with op_backend(gdn="torch"):
        assert gdn_step_dispatcher.select(*inputs) is backend._torch_step


@pytest.mark.cuda
@skip_no_step
def test_a_gradient_demand_falls_back_to_the_reference():
    """The kernel returns plain tensors, so it cannot serve an autograd call."""
    q, k, v, g, beta, state = _inputs((1, 2, 8, 8))
    q.requires_grad_(True)
    assert gdn_step_dispatcher.select(q, k, v, g, beta, state) is backend._torch_step


def test_cuda_cannot_be_forced_on_the_cpu_path():
    q, k, v, g, beta, state = _inputs((1, 2, 8, 8), device="cpu")
    with pytest.raises(ExplicitSelectionError), op_backend(gdn="cuda"):
        gdn_step(q, k, v, g, beta, state)


def test_the_state_must_be_float32():
    q, k, v, g, beta, state = _inputs((1, 2, 8, 8), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="float32"):
        gdn_step(q, k, v, g, beta, state.bfloat16())


def test_the_step_takes_single_tokens():
    q, k, v, g, beta, state = _inputs((1, 2, 8, 8), device="cpu")
    with pytest.raises(ValueError, match=r"\[B, H, D\]"):
        gdn_step(q[:, :, None], k[:, :, None], v[:, :, None], g, beta, state)


@pytest.mark.cuda
@skip_no_step
def test_gate_grad_and_dtype_mismatch_fall_back():
    q, k, v, g, beta, state = _inputs((1, 2, 16, 16), dtype=torch.bfloat16)
    g_grad = g.clone().requires_grad_(True)
    assert (
        gdn_step_dispatcher.select(q, k, v, g_grad, beta, state) is backend._torch_step
    )
    beta_grad = beta.clone().requires_grad_(True)
    assert (
        gdn_step_dispatcher.select(q, k, v, g, beta_grad, state) is backend._torch_step
    )
    assert (
        gdn_step_dispatcher.select(q, k, v, g.bfloat16(), beta, state)
        is backend._torch_step
    )


@pytest.mark.cuda
@skip_no_step
def test_single_token_prefill_routes_through_the_decode_step():
    from astrai.model.components.attention import GDN

    torch.manual_seed(0)
    layer = (
        GDN(
            dim=1024,
            n_heads=8,
            gdn_num_key_heads=8,
            gdn_num_value_heads=8,
            gdn_key_head_dim=128,
            gdn_value_head_dim=128,
            n_layers=1,
        )
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    x = torch.randn(1, 1, 1024, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        prefill_out, prefill_state = layer.prefill(x)
        decode_out, decode_state = layer.decode_step(x, None)
    torch.testing.assert_close(prefill_out, decode_out, atol=0, rtol=0)
    torch.testing.assert_close(prefill_state.recurrent, decode_state.recurrent)
    torch.testing.assert_close(prefill_state.conv, decode_state.conv)
