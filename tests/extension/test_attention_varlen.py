import pytest
import torch

from astrai.extension import attention, op_backend
from astrai.extension.runtime.loader import is_available


def compare_segments(device, dtype, dim, causal):
    torch.manual_seed(37)
    qs = torch.tensor([0, 2, 7, 24, 24], dtype=torch.int32, device=device)
    ks = torch.tensor([0, 5, 7, 7, 11], dtype=torch.int32, device=device)
    q, k, v = [
        torch.randn(n, h, dim, device=device, dtype=dtype)
        for n, h in ((24, 4), (11, 2), (11, 2))
    ]
    out = attention(q, k, v, cu_seqlens_q=qs, cu_seqlens_k=ks, is_causal=causal)
    ref_inputs = [t.float() for t in (q, k, v)]
    with op_backend(attention="torch"):
        reference = attention(
            *ref_inputs, cu_seqlens_q=qs, cu_seqlens_k=ks, is_causal=causal
        )
    torch.testing.assert_close(out.float(), reference, rtol=0.035, atol=0.045)
    assert not out[7:].count_nonzero()
    if causal:
        assert not out[2:5].count_nonzero()
    k[:5].zero_()
    v[:5].zero_()
    changed = attention(q, k, v, cu_seqlens_q=qs, cu_seqlens_k=ks, is_causal=causal)
    torch.testing.assert_close(out[2:], changed[2:], rtol=0, atol=0)


@pytest.mark.parametrize("causal", [False, True])
def test_varlen_cpu(causal):
    compare_segments("cpu", torch.float32, 32, causal)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("attention"),
    reason="native CUDA required",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [32, 64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_varlen_native(dtype, dim, causal):
    with op_backend(attention="cuda"):
        compare_segments("cuda", dtype, dim, causal)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("attention"),
    reason="native CUDA required",
)
def test_varlen_shared_offsets_across_tiles():
    torch.manual_seed(5)
    ptr = torch.tensor([0, 75, 209, 311], device="cuda", dtype=torch.int32)
    x = [
        torch.randn(311, h, 64, device="cuda", dtype=torch.bfloat16) for h in (12, 2, 2)
    ]
    out = attention(*x, cu_seqlens_q=ptr, is_causal=True, scale=0.17)
    ref = [t.float() for t in x]
    with op_backend(attention="torch"):
        expected = attention(*ref, cu_seqlens_q=ptr, is_causal=True, scale=0.17)
    torch.testing.assert_close(out.float(), expected, rtol=0.04, atol=0.065)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_varlen_backward_matches_dense_cuda():
    torch.manual_seed(11)
    offsets = torch.tensor([0, 17, 45, 64], device="cuda", dtype=torch.int32)
    q0 = torch.randn(64, 8, 64, device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn(64, 2, 64, device="cuda", dtype=torch.bfloat16)
    v0 = torch.randn(64, 2, 64, device="cuda", dtype=torch.bfloat16)
    grad_out = torch.randn_like(q0)

    q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    out = attention(q, k, v, cu_seqlens_q=offsets, is_causal=True)
    out.backward(grad_out)

    q_ref, k_ref, v_ref = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    parts = []
    for a, b in ((0, 17), (17, 45), (45, 64)):
        parts.append(
            attention(
                q_ref[None, a:b],
                k_ref[None, a:b],
                v_ref[None, a:b],
                is_causal=True,
            )[0]
        )
    ref = torch.cat(parts, dim=0)
    ref.backward(grad_out)

    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(q.grad, q_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(k.grad, k_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=3e-2, atol=3e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_sft_cu_seqlens_matches_doc_mask():
    from astrai.model import AutoRegressiveLM
    from astrai.trainer.strategy.ops import make_cu_seqlens, make_doc_boundary_mask
    from tests.support.models import make_tiny_config

    torch.manual_seed(23)
    cfg = make_tiny_config(vocab_size=256, hidden_size=128)
    model = AutoRegressiveLM(cfg).to(device="cuda", dtype=torch.bfloat16)
    input_ids = torch.randint(0, 256, (2, 24), device="cuda")
    position_ids = torch.tensor(
        [
            list(range(10)) + list(range(14)),
            list(range(7)) + list(range(9)) + list(range(8)),
        ],
        device="cuda",
    )

    cu = make_cu_seqlens(position_ids)
    assert cu.tolist() == [0, 10, 24, 31, 40, 48]

    out_varlen = model(input_ids, position_ids=position_ids, cu_seqlens=cu)["logits"]
    loss_v = out_varlen.float().square().mean()
    loss_v.backward()
    grads_v = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    mask = make_doc_boundary_mask(position_ids)
    out_mask = model(input_ids, position_ids=position_ids, input_mask=mask)["logits"]
    loss_m = out_mask.float().square().mean()
    loss_m.backward()

    torch.testing.assert_close(out_varlen, out_mask, rtol=2e-2, atol=2e-2)
    for name, gv in grads_v.items():
        gm = dict(model.named_parameters())[name].grad
        torch.testing.assert_close(gv, gm, rtol=3e-2, atol=3e-2)


def test_varlen_invalid_endpoints():
    q = torch.ones(3, 1, 8)
    with pytest.raises(ValueError, match="invalid segment"):
        attention(q, q, q, cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32))
