"""GDN operator selection, and the prepared-input body the kernel shares.

The CUDA path differs from the reference only in *where the inputs are
prepared*, so replaying that preparation in torch exercises the whole body the
kernel path runs — everything except the launch itself.
"""

import pytest
import torch
import torch.nn.functional as F

from astrai.extension import gdn, gdn_chunk, gdn_step, op_backend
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


def _cuda_projection(batch, seq, heads, dim=128, dtype=torch.bfloat16):
    """Projection layout the layer hands the chunk operator: token axis inner."""
    return torch.randn(batch, heads, dim, seq, device="cuda", dtype=dtype).permute(
        0, 3, 1, 2
    )


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not backend.is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)
def test_fused_cuda_chunk_forward_and_state_match_the_reference():
    torch.manual_seed(0)
    batch, seq, heads = 2, 128, 2
    q = _cuda_projection(batch, seq, heads)
    k = _cuda_projection(batch, seq, heads)
    v = _cuda_projection(batch, seq, heads)
    g = (-0.5 * torch.rand(batch, seq, heads, device="cuda")).contiguous()
    beta = torch.rand(batch, seq, heads, device="cuda").contiguous()

    assert gdn_dispatcher.select(q, k, v, g, beta) is backend._cuda_chunked
    with torch.no_grad():
        output, state = chunk_gated_delta_rule(
            q, k, v, g, beta, output_final_state=True
        )
        reference, reference_state = chunk_gated_delta_rule(
            q.float(), k.float(), v.float(), g, beta, output_final_state=True
        )
    assert output.dtype == torch.bfloat16
    assert state.dtype == torch.float32
    torch.testing.assert_close(output.float(), reference, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, reference_state, atol=1e-2, rtol=1e-2)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not backend.is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)
def test_fused_cuda_chunk_gradients_match_the_reference():
    torch.manual_seed(1)
    batch, seq, heads = 2, 128, 2
    q = _cuda_projection(batch, seq, heads)
    k = _cuda_projection(batch, seq, heads)
    v = _cuda_projection(batch, seq, heads)
    g = (-0.5 * torch.rand(batch, seq, heads, device="cuda")).contiguous()
    beta = torch.rand(batch, seq, heads, device="cuda").contiguous()
    weights = torch.randn(batch, seq, heads, 128, device="cuda", dtype=torch.bfloat16)
    weight_h = torch.randn(batch, heads, 128, 128, device="cuda")

    actual = [x.clone().requires_grad_(True) for x in (q, k, v, g, beta)]
    output, state = chunk_gated_delta_rule(*actual, output_final_state=True)
    ((output.float() * weights.float()).sum() + (state * weight_h).sum()).backward()

    expected_inputs = [x.float().clone().requires_grad_(True) for x in (q, k, v)]
    expected_g = g.clone().requires_grad_(True)
    expected_beta = beta.clone().requires_grad_(True)
    expected_output, expected_state = chunk_gated_delta_rule(
        *expected_inputs, expected_g, expected_beta, output_final_state=True
    )
    (
        (expected_output * weights.float()).sum() + (expected_state * weight_h).sum()
    ).backward()
    expected = [
        *(x.grad for x in expected_inputs),
        expected_g.grad,
        expected_beta.grad,
    ]
    for got, want in zip(actual, expected):
        got = got.grad.float()
        want = want.float()
        relative = (got - want).abs().sum() / (want.abs().sum() + 1e-9)
        assert relative < 1e-2
        cosine = torch.nn.functional.cosine_similarity(
            got.flatten(), want.flatten(), dim=0
        )
        assert cosine > 0.999


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not backend.is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)
@pytest.mark.parametrize("seq", [64, 70])
def test_fused_cuda_chunk_continues_an_initial_state(seq):
    torch.manual_seed(2)
    batch, heads = 1, 2
    q = _cuda_projection(batch, seq, heads)
    k = _cuda_projection(batch, seq, heads)
    v = _cuda_projection(batch, seq, heads)
    g = (-0.5 * torch.rand(batch, seq, heads, device="cuda")).contiguous()
    beta = torch.rand(batch, seq, heads, device="cuda").contiguous()
    state = (0.1 * torch.randn(batch, heads, 128, 128, device="cuda")).contiguous()
    with torch.no_grad():
        output, final = chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=state, output_final_state=True
        )
        reference, reference_final = chunk_gated_delta_rule(
            q.float(),
            k.float(),
            v.float(),
            g,
            beta,
            initial_state=state,
            output_final_state=True,
        )
    torch.testing.assert_close(output.float(), reference, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(final, reference_final, atol=1e-2, rtol=1e-2)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not backend.is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)
def test_fused_cuda_chunk_handles_unaligned_sequence_lengths():
    torch.manual_seed(3)
    batch, seq, heads = 1, 70, 2
    q = _cuda_projection(batch, seq, heads)
    k = _cuda_projection(batch, seq, heads)
    v = _cuda_projection(batch, seq, heads)
    g = (-0.5 * torch.rand(batch, seq, heads, device="cuda")).contiguous()
    beta = torch.rand(batch, seq, heads, device="cuda").contiguous()
    weights = torch.randn(batch, seq, heads, 128, device="cuda", dtype=torch.bfloat16)

    actual = [x.clone().requires_grad_(True) for x in (q, k, v, g, beta)]
    output, state = chunk_gated_delta_rule(*actual, output_final_state=True)
    (output.float() * weights.float()).sum().backward()

    expected_inputs = [x.float().clone().requires_grad_(True) for x in (q, k, v)]
    expected_g = g.clone().requires_grad_(True)
    expected_beta = beta.clone().requires_grad_(True)
    expected_output, expected_state = chunk_gated_delta_rule(
        *expected_inputs, expected_g, expected_beta, output_final_state=True
    )
    (expected_output * weights.float()).sum().backward()
    assert output.shape == (batch, seq, heads, 128)
    torch.testing.assert_close(output.float(), expected_output, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, expected_state, atol=1e-2, rtol=1e-2)
    expected = [
        *(x.grad for x in expected_inputs),
        expected_g.grad,
        expected_beta.grad,
    ]
    for got, want in zip(actual, expected):
        relative = (got.grad.float() - want.float()).abs().sum() / (
            want.float().abs().sum() + 1e-9
        )
        assert relative < 1e-2


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not backend.is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)
def test_fused_cuda_chunk_expands_shared_key_heads_like_the_layer():
    from astrai.extension import op_backend
    from astrai.model.components.attention import GDN

    torch.manual_seed(4)
    layer = (
        GDN(
            dim=4 * 128,
            n_heads=4,
            gdn_num_key_heads=2,
            gdn_num_value_heads=4,
            gdn_key_head_dim=128,
            gdn_value_head_dim=128,
            n_layers=1,
        )
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    x = torch.randn(1, 70, 4 * 128, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        fused = layer(x)
        with op_backend(gdn="torch"):
            reference = layer(x)
    torch.testing.assert_close(fused.float(), reference.float(), atol=2e-2, rtol=2e-2)


def test_unified_gdn_entry_covers_chunk_varlen_and_step():
    q, k, v, g, beta = _inputs(batch=2, seq=8, heads=2, key_dim=4, value_dim=3)
    chunk_out, chunk_state = gdn(q, k, v, g, beta, output_final_state=True)
    want_out, want_state = gdn_chunk(q, k, v, g, beta, output_final_state=True)
    torch.testing.assert_close(chunk_out, want_out)
    torch.testing.assert_close(chunk_state, want_state)

    cu_seqlens = [0, 3, 8]
    var_out, var_state = gdn(
        q, k, v, g, beta, cu_seqlens=cu_seqlens, output_final_state=True
    )
    want_var_out, want_var_state = chunk_gated_delta_rule_varlen(
        q, k, v, g, beta, cu_seqlens, output_final_state=True
    )
    torch.testing.assert_close(var_out, want_var_out)
    torch.testing.assert_close(var_state, want_var_state)

    packed_state = torch.randn(2, 2, 2, 4, 3)
    carried_out, carried_state = gdn(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens=cu_seqlens,
        initial_state=packed_state,
        output_final_state=True,
    )
    want_carried_out, want_carried_state = chunk_gated_delta_rule_varlen(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        initial_state=packed_state,
        output_final_state=True,
    )
    torch.testing.assert_close(carried_out, want_carried_out)
    torch.testing.assert_close(carried_state, want_carried_state)

    state0 = torch.zeros(2, 2, 4, 3)
    step_out, step_state = gdn(
        q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0], initial_state=state0
    )
    want_step_out, want_step_state = gdn_step(
        q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0], state0
    )
    torch.testing.assert_close(step_out, want_step_out)
    torch.testing.assert_close(step_state, want_step_state)

    with pytest.raises(ValueError, match="initial_state"):
        gdn(q, k, v, g, beta, cu_seqlens=cu_seqlens, initial_state=state0)
    with pytest.raises(ValueError, match="initial_state"):
        gdn(q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0])


def _packed_inputs(lens, heads=2, batch=1, requires_grad=False):
    torch.manual_seed(47)
    total = sum(lens)
    q_tm = torch.randn(batch, total, heads, 128, device="cuda", dtype=torch.bfloat16)
    k_tm = torch.randn_like(q_tm)
    v_tm = torch.randn_like(q_tm)
    g = (-0.5 * torch.rand(batch, total, heads, device="cuda")).contiguous()
    beta = torch.rand(batch, total, heads, device="cuda").contiguous()
    cu = torch.tensor(
        [0, *torch.tensor(lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    if requires_grad:
        for t in (q_tm, k_tm, v_tm, g, beta):
            t.requires_grad_(True)
    q = q_tm.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    k = k_tm.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    v = v_tm.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    return q_tm, k_tm, v_tm, q, k, v, g, beta, cu


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not backend.is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)
def test_fused_cuda_packed_varlen_matches_per_document_dense():
    lens = [1, 0, 17, 64, 65, 3]
    q_tm, k_tm, v_tm, q, k, v, g, beta, cu = _packed_inputs(lens)
    initial = torch.randn(1, len(lens), 2, 128, 128, device="cuda")
    out, state = gdn(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens=cu,
        initial_state=initial,
        output_final_state=True,
    )
    expected_out, expected_state = [], []
    start = 0
    for index, length in enumerate(lens):
        if length == 0:
            expected_state.append(initial[:, index])
            continue
        end = start + length
        qi = q_tm[:, start:end].permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        ki = k_tm[:, start:end].permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        vi = v_tm[:, start:end].permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        oi, si = gdn_chunk(
            qi,
            ki,
            vi,
            g[:, start:end],
            beta[:, start:end],
            initial_state=initial[:, index],
            output_final_state=True,
        )
        expected_out.append(oi)
        expected_state.append(si)
        start = end
    ref_out = torch.cat(expected_out, dim=1)
    ref_state = torch.stack(expected_state, dim=1)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not backend.is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)
def test_fused_cuda_packed_varlen_gradients_match_per_document_dense():
    lens = [1, 0, 17, 64, 65, 3]
    _, _, _, q, k, v, g, beta, cu = _packed_inputs(lens, requires_grad=True)
    for tensor in (q, k, v):
        tensor.retain_grad()
    initial = torch.randn(1, len(lens), 2, 128, 128, device="cuda", requires_grad=True)
    out, state = gdn(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens=cu,
        initial_state=initial,
        output_final_state=True,
    )
    torch.manual_seed(91)
    do = torch.randn_like(out)
    dht = torch.randn_like(state)
    (out.float().mul(do.float()).sum() + state.mul(dht).sum()).backward()

    torch.manual_seed(47)
    total = sum(lens)
    q_tm = torch.randn(1, total, 2, 128, device="cuda", dtype=torch.bfloat16)
    k_tm = torch.randn_like(q_tm)
    v_tm = torch.randn_like(q_tm)
    g_ref = (
        (-0.5 * torch.rand(1, total, 2, device="cuda"))
        .contiguous()
        .detach()
        .requires_grad_(True)
    )
    beta_ref = (
        torch.rand(1, total, 2, device="cuda")
        .contiguous()
        .detach()
        .requires_grad_(True)
    )
    initial_ref = initial.detach().clone().requires_grad_(True)
    outputs, states = [], []
    q_grads, k_grads, v_grads = [], [], []
    start = 0
    for index, length in enumerate(lens):
        if length == 0:
            states.append(initial_ref[:, index])
            continue
        end = start + length
        qi = (
            q_tm[:, start:end]
            .permute(0, 2, 3, 1)
            .contiguous()
            .permute(0, 3, 1, 2)
            .requires_grad_(True)
        )
        ki = (
            k_tm[:, start:end]
            .permute(0, 2, 3, 1)
            .contiguous()
            .permute(0, 3, 1, 2)
            .requires_grad_(True)
        )
        vi = (
            v_tm[:, start:end]
            .permute(0, 2, 3, 1)
            .contiguous()
            .permute(0, 3, 1, 2)
            .requires_grad_(True)
        )
        oi, si = gdn(
            qi,
            ki,
            vi,
            g_ref[:, start:end],
            beta_ref[:, start:end],
            initial_state=initial_ref[:, index],
            output_final_state=True,
        )
        outputs.append(oi)
        states.append(si)
        q_grads.append(qi)
        k_grads.append(ki)
        v_grads.append(vi)
        start = end
    ref_out = torch.cat(outputs, dim=1)
    ref_state = torch.stack(states, dim=1)
    (ref_out.float().mul(do.float()).sum() + ref_state.mul(dht).sum()).backward()
    # The per-document recurrence is the arithmetic definition; compare all
    # gradients through the packed layout.
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert g.grad is not None and beta.grad is not None
    for actual, ref, name in (
        (q.grad, torch.cat([x.grad for x in q_grads], dim=1), "q"),
        (k.grad, torch.cat([x.grad for x in k_grads], dim=1), "k"),
        (v.grad, torch.cat([x.grad for x in v_grads], dim=1), "v"),
    ):
        torch.testing.assert_close(
            actual.float(), ref.float(), atol=2e-2, rtol=2e-2, msg=name
        )
    assert torch.isfinite(initial.grad).all()
    assert (initial.grad - initial_ref.grad).abs().max() < 2e-2
    assert (g.grad - g_ref.grad).abs().max() < 2e-1
    assert (beta.grad - beta_ref.grad).abs().max() < 2e-1


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not backend.is_available("gated_deltanet"),
    reason="CUDA + gated_deltanet extension required",
)
def test_model_packed_forward_uses_fused_cuda_entry():
    from astrai.extension import op_backend
    from astrai.model.components.attention import GDN

    torch.manual_seed(53)
    layer = (
        GDN(
            dim=2 * 128,
            n_heads=2,
            gdn_num_key_heads=2,
            gdn_num_value_heads=2,
            gdn_key_head_dim=128,
            gdn_value_head_dim=128,
            gdn_conv_kernel_size=4,
            n_layers=1,
        )
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    x = torch.randn(1, 23, 2 * 128, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 7, 23], device="cuda", dtype=torch.int32)
    with torch.no_grad():
        fused = layer(x, cu_seqlens=cu)
        with op_backend(gdn="torch"):
            reference = layer(x, cu_seqlens=cu)
    torch.testing.assert_close(fused.float(), reference.float(), atol=2e-2, rtol=2e-2)
