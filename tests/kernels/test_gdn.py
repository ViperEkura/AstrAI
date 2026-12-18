"""CUDA Gated DeltaNet verification: chunked kernels and fused decode step."""

from functools import partial

import pytest
import torch

from astrai.extension import op_backend
from astrai.extension.gated_deltanet import gdn_chunk as chunk_gated_delta_rule
from astrai.extension.gated_deltanet import gdn_step, gdn_step_dispatcher
from astrai.extension.gated_deltanet import gdn_step as recurrent_gated_delta_rule_step
from astrai.extension.gated_deltanet import step as backend
from astrai.extension.gated_deltanet.chunk import _to_heads_fp32, gdn_fwd, l2norm
from astrai.model.components.attention import GDN
from tests.support.capabilities import requires_kernel, skip_no_cuda
from tests.support.models import chunk_local_cumsum_ref

pytestmark = skip_no_cuda

CHUNK = 64
chunk_local_cumsum = partial(chunk_local_cumsum_ref, chunk_size=CHUNK)
skip_no_gdn = requires_kernel("gated_deltanet")


def make_prep_layer(device):
    """Head dim 128: the shape the CUDA preparation kernel is written for."""
    return (
        GDN(
            dim=256,
            n_heads=2,
            gdn_num_key_heads=2,
            gdn_num_value_heads=2,
            gdn_key_head_dim=128,
            gdn_value_head_dim=128,
            gdn_conv_kernel_size=4,
        )
        .to(device)
        .to(torch.bfloat16)
    )


@pytest.mark.cuda
@skip_no_gdn
@pytest.mark.parametrize("chunk", [64, 128, 256])
def test_prep_kernel_matches_the_torch_preparation(cuda_device, chunk):
    """Normalization and the gate scan, checked against the torch steps directly."""
    layer = make_prep_layer(cuda_device)
    x = torch.randn(1, 256, 256, device=cuda_device, dtype=torch.bfloat16)
    with torch.no_grad():
        q, k, v = (t.detach() for t in layer._project_qkv(x))
        g, beta = (t.detach() for t in layer._gates(x))
        q_hat, k_hat, v_hat, g_hat, beta_hat = gdn_fwd(q, k, v, g, beta, 1e-6, chunk)
        q_ref = l2norm(_to_heads_fp32(q)).to(torch.bfloat16)
        k_ref = l2norm(_to_heads_fp32(k)).to(torch.bfloat16)
        v_ref = _to_heads_fp32(v).to(torch.bfloat16)
        g_ref = chunk_local_cumsum(_to_heads_fp32(g), chunk)
        beta_ref = _to_heads_fp32(beta)
    assert v_hat.shape == v_ref.shape and torch.equal(v_hat, v_ref)
    assert torch.equal(beta_hat, beta_ref)
    torch.testing.assert_close(g_hat, g_ref, atol=1e-5, rtol=1e-4)
    # bf16 output, so the tolerance is one output ULP: the norm's summation order
    # differs between the reduction tree and torch's, which flips the last bit.
    torch.testing.assert_close(q_hat, q_ref, atol=4e-3, rtol=4e-2)
    torch.testing.assert_close(k_hat, k_ref, atol=4e-3, rtol=4e-2)


@pytest.mark.cuda
@skip_no_gdn
def test_prep_rejects_tensors_that_do_not_carry_the_projection_layout(cuda_device):
    """A contiguous [B, T, H, D] tensor would be read as the wrong elements."""
    layer = make_prep_layer(cuda_device)
    x = torch.randn(1, 64, 256, device=cuda_device, dtype=torch.bfloat16)
    with torch.no_grad():
        q, k, v = layer._project_qkv(x)
        g, beta = layer._gates(x)
        with pytest.raises(ValueError, match="projection layout"):
            gdn_fwd(q.contiguous(), k.contiguous(), v.contiguous(), g, beta, 1e-6, 64)


@pytest.mark.cuda
@skip_no_gdn
def test_gated_deltanet_bwd_matches_autograd(cuda_device):
    """The output-stage backward against autograd of the same stage.

    Every gradient is checked, and the case is chosen with a dense state so the
    two axes of h are distinguishable: a symmetric state hides an axis mix-up in
    the d_qe product, which is exactly the bug this test caught.
    """
    torch.manual_seed(0)
    batch, heads, seq_len, dim = 2, 2, 128, 128
    chunk = 64
    chunks = seq_len // chunk
    gen = torch.Generator().manual_seed(0)
    rnd = lambda *d: torch.randn(*d, generator=gen, dtype=torch.float32)

    q = rnd(batch, seq_len, heads, dim).to(cuda_device, torch.bfloat16)
    k = rnd(batch, seq_len, heads, dim).to(cuda_device, torch.bfloat16)
    g = (-0.5 * torch.rand(batch, seq_len, heads, generator=gen)).to(cuda_device)
    qh, kh = (_to_heads_fp32(t) for t in (q, k))
    gh = chunk_local_cumsum(_to_heads_fp32(g), chunk)
    qh, kh = l2norm(qh), l2norm(kh)
    scale = dim**-0.5
    h = (rnd(batch, heads, chunks, dim, dim) * 0.1).to(cuda_device, torch.bfloat16)
    v_new = (rnd(batch, heads, seq_len, dim) * 0.1).to(cuda_device, torch.bfloat16)
    do = (rnd(batch, heads, seq_len, dim) * 0.1).to(cuda_device, torch.bfloat16)

    qr = qh.to(torch.bfloat16).float().requires_grad_(True)
    kr = kh.to(torch.bfloat16).float().requires_grad_(True)
    vr = v_new.float().clone().requires_grad_(True)
    hr = h.float().clone().requires_grad_(True)
    gr = gh.clone().requires_grad_(True)
    gbr = gr.reshape(batch, heads, chunks, chunk)
    dec = (gbr.unsqueeze(-1) - gbr.unsqueeze(-2)).tril().exp().tril()
    out = torch.zeros(batch, heads, seq_len, dim, device=cuda_device)
    for i in range(chunks):
        rows = slice(i * chunk, (i + 1) * chunk)
        attn = qr[:, :, rows] @ kr[:, :, rows].transpose(-1, -2) * dec[:, :, i]
        out[:, :, rows] = (
            (qr[:, :, rows] * gbr[:, :, i].exp()[..., None]) @ hr[:, :, i]
            + attn @ vr[:, :, rows]
        ) * scale
    torch.autograd.backward(out, do.float())

    dq, dk, dv, dh, dgh = torch.ops.astrai.gated_deltanet_bwd(
        qh.to(torch.bfloat16),
        kh.to(torch.bfloat16),
        v_new,
        h,
        gh.contiguous(),
        do,
        scale,
    )
    torch.cuda.synchronize()
    for name, got, want in (
        ("dq", dq, qr.grad),
        ("dk", dk, kr.grad),
        ("dv_new", dv, vr.grad),
        ("dh", dh, hr.grad.sum(2)),
        ("dgh", dgh, gr.grad),
    ):
        torch.testing.assert_close(
            got.float(),
            want.float(),
            atol=4e-3,
            rtol=4e-2,
            msg=lambda m, n=name: f"{n}: {m}",
        )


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


skip_no_step = skip_no_gdn


SHAPES = [
    (1, 2, 4, 3),  # narrower than one column tile
    (2, 4, 64, 128),  # the Qwen3.5 linear-attention head
    (1, 16, 128, 128),  # full width, one sequence
    (3, 2, 128, 33),  # a value width that is not a tile multiple
    (1, 2, 32, 64),  # exactly one key row block
]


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
