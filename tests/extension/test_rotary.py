"""Numerical, autograd, and dispatch checks for the CUDA rotary embedding operator."""

import pytest
import torch

from astrai.extension.rotary import apply_rotary_emb, rotary_dispatcher, rotary_emb
from astrai.extension.runtime import is_available, op_backend

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        not is_available("rotary_emb"), reason="RoPE CUDA kernel not built"
    ),
]


def _make_freqs(leading_shape, head_dim):
    angles = torch.randn((*leading_shape, head_dim // 2), device="cuda")
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "shape",
    [(0, 4, 64), (17, 6, 64), (2, 33, 8, 128)],
)
def test_rotary_forward_and_backward_match_torch_reference(shape):
    torch.manual_seed(41)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    freqs = _make_freqs(shape[:-2], shape[-1])
    grad = torch.randn_like(x)

    with op_backend(rotary="cuda"):
        out = apply_rotary_emb(x, freqs)
    out.backward(grad)

    ref_x = x.detach().clone().requires_grad_()
    with op_backend(rotary="torch"):
        ref_out = apply_rotary_emb(ref_x, freqs)
    ref_out.backward(grad)

    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.cuda
def test_rotary_strided_heads_and_noncontiguous_grad():
    torch.manual_seed(42)
    base = torch.randn(2, 16, 12, 64, device="cuda", dtype=torch.bfloat16)
    x = base[:, :, ::2, :].detach().requires_grad_()
    freqs = _make_freqs((2, 16), 64)
    grad = torch.randn(2, 6, 16, 64, device="cuda", dtype=torch.bfloat16).transpose(
        1, 2
    )
    assert rotary_dispatcher.select(x, freqs) is rotary_emb

    with op_backend(rotary="cuda"):
        out = apply_rotary_emb(x, freqs)
    (grad_x,) = torch.autograd.grad(out, (x,), grad)

    ref_x = x.detach().clone().requires_grad_()
    with op_backend(rotary="torch"):
        ref_out = apply_rotary_emb(ref_x, freqs)
    (ref_grad_x,) = torch.autograd.grad(ref_out, (ref_x,), grad)

    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(grad_x, ref_grad_x, rtol=2e-2, atol=2e-2)


@pytest.mark.cuda
def test_rotary_no_grad_and_freqs_grad_rejection():
    x = torch.randn(8, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    freqs = _make_freqs((8,), 64)
    with torch.no_grad():
        out = rotary_emb(x, freqs)
    assert not out.requires_grad and out.grad_fn is None

    freqs_grad = freqs.clone().requires_grad_()
    with pytest.raises(RuntimeError, match="freqs_cis gradients"):
        rotary_emb(x, freqs_grad)


@pytest.mark.cuda
def test_rotary_cuda_graph_forward_and_backward():
    torch.manual_seed(43)
    x = torch.randn(
        2, 32, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    freqs = _make_freqs((2, 32), 64)
    grad = torch.randn_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            x.grad = None
            rotary_emb(x, freqs).backward(grad)
        x.grad = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = rotary_emb(x, freqs)
            out.backward(grad)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)

    ref_x = x.detach().clone().requires_grad_()
    with op_backend(rotary="torch"):
        ref_out = apply_rotary_emb(ref_x, freqs)
    ref_out.backward(grad)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=2e-2, atol=2e-2)
