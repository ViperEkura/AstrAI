"""MLA operator selection: a value width the generic attention op cannot express.

The operator exists because Q/K and V are measured on independent axes; these
tests pin that contract, the packed-segment semantics and the fact that torch is
the only registered implementation. A fused absorbed-decode kernel was measured
slower than SDPA and removed, so the "nothing else to select" assertions here are
the guard against re-adding one without a measurement.
"""

import pytest
import torch
import torch.nn.functional as F

from astrai.extension import mla_attention, op_backend
from astrai.extension.backend import mla as backend
from astrai.extension.backend.mla import MLADispatcher


def _inputs(batch=2, seq=6, heads=2, kv_heads=1, qk_dim=8, v_dim=5):
    torch.manual_seed(19)
    q = torch.randn(batch, seq, heads, qk_dim)
    k = torch.randn(batch, seq, kv_heads, qk_dim)
    v = torch.randn(batch, seq, kv_heads, v_dim)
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


def test_ragged_rejects_a_window_and_inconsistent_offsets():
    q, k, v = _inputs(batch=1, seq=7)
    with pytest.raises(ValueError, match="neither window nor mask"):
        mla_attention(q, k, v, cu_seqlens=[0, 7], window=(2, 0))
    with pytest.raises(ValueError, match="start at zero"):
        mla_attention(q, k, v, cu_seqlens=[1, 7])
    with pytest.raises(ValueError, match="non-decreasing"):
        mla_attention(q, k, v, cu_seqlens=[0, 5, 4, 7])


def test_torch_choice_selects_the_reference():
    q, k, v = _inputs()
    with op_backend(mla="torch"):
        assert MLADispatcher().dispatch(q, k, v) is backend._torch_mla


def test_unset_choice_selects_the_reference():
    q, k, v = _inputs()
    assert MLADispatcher().dispatch(q, k, v) is backend._torch_mla


def test_torch_is_the_only_registered_implementation():
    """The fused kernel lost to SDPA and is gone; nothing else may be selectable."""
    assert backend._IMPLEMENTATIONS == ("torch",)


def test_an_unknown_choice_names_what_is_available():
    q, k, v = _inputs()
    with (
        pytest.raises(ValueError, match="available: torch"),
        op_backend(mla_attention="cuda"),
    ):
        mla_attention(q, k, v)
    with (
        pytest.raises(ValueError, match="available: torch"),
        op_backend(mla="unknown"),
    ):
        mla_attention(q, k, v)


def test_family_cuda_choice_allows_mla_attention_fallback():
    """Family-level mla='cuda' selects CUDA for absorb without breaking mla_attention."""
    q, k, v = _inputs()
    with op_backend(mla="cuda"):
        assert MLADispatcher().dispatch(q, k, v) is backend._torch_mla


def test_spec_records_the_widths_and_the_mode():
    q, k, v = _inputs()
    spec = MLADispatcher().build_spec(q, k, v, cu_seqlens=[0, 6])
    assert spec.operation == "mla_attention"
    assert (spec.qk_head_dim, spec.v_head_dim) == (8, 5)
    assert spec.q_len == 6
    assert spec.mode == "ragged" and not spec.masked and not spec.windowed
    dense = MLADispatcher().build_spec(q, k, v, mask=torch.ones(2, 6, dtype=torch.bool))
    assert dense.mode == "dense" and dense.masked
