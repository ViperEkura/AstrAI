"""MLA operator selection and BSHD / ragged contract (family "mla")."""

import pytest
import torch
import torch.nn.functional as F

from astrai.extension import mla_attention, op_backend
from astrai.extension.attention import mla as backend
from astrai.extension.attention import mla_dispatcher
from astrai.extension.runtime import ExplicitSelectionError, is_available

skip_no_cuda_attn = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("attention"),
    reason="CUDA + attention extension required",
)


def _inputs(
    batch=2,
    seq=6,
    heads=2,
    kv_heads=1,
    qk_dim=8,
    v_dim=5,
    *,
    device="cpu",
    dtype=torch.float32,
):
    torch.manual_seed(19)
    q = torch.randn(batch, seq, heads, qk_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seq, kv_heads, qk_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seq, kv_heads, v_dim, device=device, dtype=dtype)
    return q, k, v


def _expand_kv(tensor, n_rep):
    return tensor.repeat_interleave(n_rep, dim=2)


def test_value_width_may_differ_from_the_key_width():
    q, k, v = _inputs()
    out = mla_attention(q, k, v, is_causal=True)
    assert out.shape == (2, 6, 2, 5)
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        _expand_kv(k, 2).transpose(1, 2),
        _expand_kv(v, 2).transpose(1, 2),
        is_causal=True,
    ).transpose(1, 2)
    torch.testing.assert_close(out, expected)


def test_ragged_segments_match_running_them_alone():
    q, k, v = _inputs(batch=1, seq=7)
    offsets = [0, 3, 7]
    packed = mla_attention(q, k, v, cu_seqlens=offsets, is_causal=True)
    pieces = [
        mla_attention(q[:, start:end], k[:, start:end], v[:, start:end], is_causal=True)
        for start, end in zip(offsets, offsets[1:])
    ]
    torch.testing.assert_close(packed, torch.cat(pieces, dim=1))


def test_ragged_rejects_a_mask_and_inconsistent_offsets():
    q, k, v = _inputs(batch=1, seq=7)
    with pytest.raises(ValueError, match="explicit mask"):
        mla_attention(
            q, k, v, cu_seqlens=[0, 7], mask=torch.ones(1, 7, dtype=torch.bool)
        )
    with pytest.raises(ValueError, match="start at zero"):
        mla_attention(q, k, v, cu_seqlens=[1, 7])
    with pytest.raises(ValueError, match="non-decreasing"):
        mla_attention(q, k, v, cu_seqlens=[0, 5, 4, 7])


def test_torch_choice_selects_the_reference():
    q, k, v = _inputs()
    with op_backend(mla="torch"):
        assert mla_dispatcher.select(q, k, v) is backend._torch_mla


def test_cpu_selects_the_reference():
    q, k, v = _inputs()
    assert mla_dispatcher.select(q, k, v) is backend._torch_mla


def test_registered_backends_are_cuda_and_torch():
    assert mla_dispatcher.available_names() == ("cuda", "torch")


def test_an_unknown_choice_names_what_is_available():
    q, k, v = _inputs()
    with (
        pytest.raises(ValueError, match="available: cuda, torch"),
        op_backend(mla="unknown"),
    ):
        mla_attention(q, k, v)
    with (
        pytest.raises(ExplicitSelectionError),
        op_backend(mla_attention="cuda"),
    ):
        mla_attention(q, k, v)


@pytest.mark.cuda
@skip_no_cuda_attn
def test_cuda_bf16_asymmetric_selects_native_kernel_and_matches_torch():
    q, k, v = _inputs(
        batch=2,
        seq=37,
        heads=8,
        kv_heads=8,
        qk_dim=192,
        v_dim=128,
        device="cuda",
        dtype=torch.bfloat16,
    )
    assert mla_dispatcher.select(q, k, v, is_causal=True) is backend._cuda_mla
    with op_backend(mla="torch"):
        assert mla_dispatcher.select(q, k, v, is_causal=True) is backend._torch_mla

    q_c, k_c, v_c = [t.clone().requires_grad_(True) for t in (q, k, v)]
    q_r, k_r, v_r = [t.clone().requires_grad_(True) for t in (q, k, v)]
    out_c = mla_attention(q_c, k_c, v_c, is_causal=True)
    with op_backend(mla="torch"):
        out_r = mla_attention(q_r, k_r, v_r, is_causal=True)
    torch.testing.assert_close(out_c, out_r, rtol=2e-2, atol=2e-2)

    grad = torch.randn_like(out_c)
    out_c.backward(grad)
    out_r.backward(grad)
    torch.testing.assert_close(q_c.grad, q_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(k_c.grad, k_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(v_c.grad, v_r.grad, rtol=3e-2, atol=3e-2)


def test_causal_q_shorter_than_k_uses_bottom_right_alignment():
    """Regression for #162: chunked prefill / prefix-cache causal alignment."""
    torch.manual_seed(21)
    q_len, kv_len = 3, 7
    q = torch.randn(2, q_len, 4, 8)
    k = torch.randn(2, kv_len, 2, 8)
    v = torch.randn(2, kv_len, 2, 5)
    actual = mla_attention(q, k, v, is_causal=True)
    causal = torch.arange(q_len)[:, None] + kv_len - q_len >= torch.arange(kv_len)[None]
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        _expand_kv(k, 2).transpose(1, 2),
        _expand_kv(v, 2).transpose(1, 2),
        attn_mask=causal,
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected)
