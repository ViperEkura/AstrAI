"""GDN operator selection, and the prepared-input body the kernel shares.

The CUDA path differs from the reference only in *where the inputs are
prepared*, so replaying that preparation in torch exercises the whole body the
kernel path runs — everything except the launch itself.
"""

import pytest
import torch
import torch.nn.functional as F

from astrai.extension import gdn_chunk, op_backend
from astrai.extension.gated_deltanet import chunk as backend
from astrai.extension.gated_deltanet import (
    chunk_from_prepared,
    gdn_dispatcher,
    l2norm,
    recurrent_gated_delta_rule,
)
from astrai.extension.gated_deltanet import gdn_chunk as chunk_gated_delta_rule
from astrai.extension.gated_deltanet import (
    gdn_chunk_varlen as chunk_gated_delta_rule_varlen,
)
from astrai.extension.gated_deltanet.chunk import _to_heads_fp32
from astrai.extension.runtime import ExplicitSelectionError


def _inputs(batch=2, seq=70, heads=2, key_dim=4, value_dim=3):
    torch.manual_seed(29)
    q = torch.randn(batch, seq, heads, key_dim)
    k = torch.randn(batch, seq, heads, key_dim)
    v = torch.randn(batch, seq, heads, value_dim)
    g = -torch.rand(batch, seq, heads)
    beta = torch.rand(batch, seq, heads)
    return q, k, v, g, beta


def _chunk_local_cumsum(g, chunk_size):
    """The gate scan the preparation kernel performs, on the ``[B, H, T]`` layout.

    Kept here rather than imported: this is the definition the kernel is checked
    against, and a shared helper would let a bug in it hide on both sides.
    """
    total = g.shape[-1]
    padded = -(-total // chunk_size) * chunk_size
    if padded != total:
        g = F.pad(g, (0, padded - total))
    shaped = g.reshape(*g.shape[:-1], padded // chunk_size, chunk_size)
    return shaped.cumsum(dim=-1).reshape(*g.shape[:-1], padded)


def test_prepared_body_matches_the_reference_operator():
    """The kernel's own preparation, fed to the shared body, reproduces the op."""
    chunk_size = 32
    q, k, v, g, beta = _inputs(seq=70)
    expected, _ = gdn_chunk(q, k, v, g, beta, chunk_size=chunk_size)

    q_hat, k_hat, v_hat = (_to_heads_fp32(x) for x in (q, k, v))
    g_hat, beta_hat = (_to_heads_fp32(x) for x in (g, beta))
    # The kernel pads the gate scan out to whole chunks; the body takes the
    # real-length prefix and pads with inert rows itself.
    seq_len = q.shape[1]
    prepared, _ = chunk_from_prepared(
        l2norm(q_hat),
        l2norm(k_hat),
        v_hat,
        _chunk_local_cumsum(g_hat, chunk_size)[..., :seq_len],
        beta_hat,
        chunk_size=chunk_size,
        out_dtype=q.dtype,
        g_scanned=True,
    )
    torch.testing.assert_close(prepared, expected, rtol=1e-5, atol=1e-5)


def test_the_body_applies_the_query_scale_exactly_once():
    """The kernel normalizes but does not scale, so the body owns the 1/sqrt(K)."""
    q, k, v, g, beta = _inputs(batch=1, seq=8, heads=1, key_dim=4, value_dim=2)
    q_hat, k_hat, v_hat = (_to_heads_fp32(x) for x in (q, k, v))
    g_hat, beta_hat = (_to_heads_fp32(x) for x in (g, beta))

    def run(pre_scale):
        return chunk_from_prepared(
            l2norm(q_hat) * pre_scale,
            l2norm(k_hat),
            v_hat,
            g_hat,
            beta_hat,
            out_dtype=q.dtype,
        )[0]

    # Attention is linear in the query, so pre-scaling by sqrt(K) cancels the
    # body's own 1/sqrt(K) and the output grows by exactly that factor.
    torch.testing.assert_close(
        run(k.shape[-1] ** 0.5),
        run(1.0) * k.shape[-1] ** 0.5,
        rtol=1e-5,
        atol=1e-5,
    )


def test_the_reference_is_selected_and_cuda_needs_the_kernel():
    q, k, v, g, beta = _inputs()
    assert gdn_dispatcher.select(q, k, v, g, beta) is backend._torch_chunked
    with pytest.raises(ExplicitSelectionError), op_backend(gdn="cuda"):
        gdn_chunk(q, k, v, g, beta)


def test_packed_documents_go_through_the_dispatched_operator():
    q, k, v, g, beta = _inputs(batch=1, seq=9)
    offsets = [0, 4, 9]
    with op_backend(gdn="torch"):
        packed, _ = chunk_gated_delta_rule_varlen(q, k, v, g, beta, offsets)
    pieces = [
        chunk_gated_delta_rule(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            g[:, start:end],
            beta[:, start:end],
        )[0]
        for start, end in zip(offsets, offsets[1:])
    ]
    torch.testing.assert_close(packed, torch.cat(pieces, dim=1), rtol=1e-5, atol=1e-5)


def test_state_threads_through_the_dispatched_path():
    q, k, v, g, beta = _inputs(batch=1, seq=9, heads=2, key_dim=4, value_dim=3)
    _, state = gdn_chunk(q, k, v, g, beta, output_final_state=True)
    assert state.shape == (1, 2, 4, 3)

    q2, k2, v2, g2, beta2 = _inputs(batch=1, seq=5, heads=2, key_dim=4, value_dim=3)
    continued, _ = gdn_chunk(q2, k2, v2, g2, beta2, initial_state=state)
    whole, _ = gdn_chunk(
        torch.cat((q, q2), 1),
        torch.cat((k, k2), 1),
        torch.cat((v, v2), 1),
        torch.cat((g, g2), 1),
        torch.cat((beta, beta2), 1),
    )
    torch.testing.assert_close(continued, whole[:, 9:], rtol=1e-4, atol=1e-4)


def test_dispatcher_routes_family_and_operation_choices():
    q, k, v, g, beta = _inputs()
    assert gdn_dispatcher.operation == "gdn_chunk"
    assert gdn_dispatcher.family == "gdn"
    assert gdn_dispatcher.available_names() == ("cuda", "torch")
    with op_backend(gdn="torch"):
        assert (
            gdn_dispatcher.select(q, k, v, g, beta, chunk_size=32)
            is backend._torch_chunked
        )
    with op_backend(gdn_chunk="torch"):
        assert (
            gdn_dispatcher.select(q, k, v, g, beta, chunk_size=32)
            is backend._torch_chunked
        )


def test_zero_chunk_is_rejected():
    q, k, v, g, beta = _inputs(batch=1, seq=4)
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        gdn_chunk(q, k, v, g, beta, chunk_size=0)


@pytest.mark.parametrize("chunk_size", [32, 64, 128, 256])
def test_multi_chunk_body_matches_the_per_token_reference(chunk_size):
    q, k, v, g, beta = _inputs(batch=1, seq=130, heads=2, key_dim=8, value_dim=6)
    output, state = gdn_chunk(
        q, k, v, g, beta, chunk_size=chunk_size, output_final_state=True
    )
    reference, reference_state = recurrent_gated_delta_rule(
        q, k, v, g, beta, output_final_state=True
    )
    torch.testing.assert_close(output, reference, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state, reference_state, rtol=1e-4, atol=1e-4)


def test_chunk_body_gradients_match_the_per_token_reference():
    inputs = _inputs(batch=1, seq=70, heads=2, key_dim=4, value_dim=3)
    outputs = []
    for fn in (
        lambda leaves: gdn_chunk(*leaves, chunk_size=32, output_final_state=True),
        lambda leaves: recurrent_gated_delta_rule(*leaves, output_final_state=True),
    ):
        leaves = [tensor.clone().requires_grad_(True) for tensor in inputs]
        output, state = fn(leaves)
        (output.square().mean() + state.square().mean()).backward()
        outputs.append((output.detach(), state.detach(), [x.grad for x in leaves]))
    for actual, expected in zip(outputs[0][:2], outputs[1][:2]):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    for actual, expected in zip(outputs[0][2], outputs[1][2]):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_prepared_body_returns_the_same_state_on_a_partial_last_chunk():
    """A pre-scanned gate must not lose the last chunk's decay in the padding.

    ``g_scanned`` means the kernel already summed each chunk, so the body pads
    with the last live value; a zero pad would carry ``exp(0)`` into the next
    chunk and scale the returned state by ``exp(-G)``, which the output hides
    but every decode that continues from it does not.
    """
    chunk_size, seq_len = 32, 70
    q, k, v, g, beta = _inputs(batch=1, seq=seq_len)
    _, expected = gdn_chunk(
        q, k, v, g, beta, chunk_size=chunk_size, output_final_state=True
    )
    q_hat, k_hat, v_hat = (_to_heads_fp32(x) for x in (q, k, v))
    g_hat, beta_hat = (_to_heads_fp32(x) for x in (g, beta))
    _, state = chunk_from_prepared(
        l2norm(q_hat),
        l2norm(k_hat),
        v_hat,
        _chunk_local_cumsum(g_hat, chunk_size)[..., :seq_len],
        beta_hat,
        chunk_size=chunk_size,
        output_final_state=True,
        g_scanned=True,
    )
    torch.testing.assert_close(state, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_capable_falls_back_cleanly_for_unsupported_kernel_shapes():
    """Shapes rejected by gated_deltanet_fwd.cu must fall back to torch, not crash."""

    def proj_layout(batch, seq, heads, dim):
        return torch.randn(
            batch, heads, dim, seq, device="cuda", dtype=torch.bfloat16
        ).permute(0, 3, 1, 2)

    cases = [
        dict(seq=64, k_dim=64, v_dim=64, chunk=64, g_dtype=torch.float32),
        dict(seq=64, k_dim=128, v_dim=128, chunk=32, g_dtype=torch.float32),
        dict(seq=70, k_dim=128, v_dim=128, chunk=64, g_dtype=torch.float32),
        dict(seq=64, k_dim=128, v_dim=64, chunk=64, g_dtype=torch.float32),
        dict(seq=64, k_dim=128, v_dim=128, chunk=64, g_dtype=torch.bfloat16),
    ]
    with torch.no_grad():
        for case in cases:
            q = proj_layout(1, case["seq"], 2, case["k_dim"])
            k = proj_layout(1, case["seq"], 2, case["k_dim"])
            v = proj_layout(1, case["seq"], 2, case["v_dim"])
            g = -torch.rand(1, case["seq"], 2, device="cuda", dtype=case["g_dtype"])
            beta = torch.rand(1, case["seq"], 2, device="cuda", dtype=case["g_dtype"])
            out, _ = gdn_chunk(q, k, v, g, beta, chunk_size=case["chunk"])
            assert out.shape == (1, case["seq"], 2, case["v_dim"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cuda_prep_falls_back_for_non_bf16_inputs(dtype):
    def proj_layout(batch, seq, heads, dim):
        return torch.randn(batch, heads, dim, seq, device="cuda", dtype=dtype).permute(
            0, 3, 1, 2
        )

    q = proj_layout(1, 64, 2, 128)
    k = proj_layout(1, 64, 2, 128)
    v = proj_layout(1, 64, 2, 128)
    g = -torch.rand(1, 64, 2, device="cuda", dtype=torch.float32)
    beta = torch.rand(1, 64, 2, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        assert gdn_dispatcher.select(q, k, v, g, beta) is backend._torch_chunked
        out, _ = gdn_chunk(q, k, v, g, beta)
    assert out.dtype == dtype and out.shape == (1, 64, 2, 128)
