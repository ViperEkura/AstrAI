"""FlashMLA-aligned training (varlen fwd/bwd) and inference (paged kvcache) tests."""

import pytest
import torch

from astrai.extension import (
    FlashMLASchedMeta,
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
    flash_mla_with_kvcache,
    get_mla_metadata,
    op_backend,
)
from astrai.extension.attention import mla as mla_backend
from astrai.extension.attention import mla_kvcache_dispatcher, mla_varlen_dispatcher
from astrai.extension.runtime import is_available
from astrai.model.components.attention import MLA
from astrai.model.components.rope import RotaryEmbedding
from astrai.model.kv_cache import (
    DecodeKVCache,
    LatentSpec,
    LatentStorage,
    PrefillKVCache,
)

skip_no_cuda_attn = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_available("attention"),
    reason="CUDA + attention extension required",
)


def _tolerances(dtype):
    return {
        torch.bfloat16: (2.5e-2, 2.5e-2),
        torch.float16: (5e-3, 5e-3),
    }[dtype]


def _grad_tolerances(dtype):
    return {
        torch.bfloat16: (4e-2, 4e-2),
        torch.float16: (1e-2, 1e-2),
    }[dtype]


# ---------------------------------------------------------------------------
# 1. Training & Dense Varlen Prefill (flash_attn_varlen_func / qkvpacked / kvpacked)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@skip_no_cuda_attn
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "dims", [(64, 64), (96, 64), (128, 64), (128, 128), (192, 128)]
)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("gqa", [False, True])
def test_flash_attn_varlen_fwd_bwd_matches_reference(dtype, dims, causal, gqa):
    torch.manual_seed(42)
    d_qk, d_vo = dims
    h_q = 8
    h_kv = 2 if gqa else 8
    seqlens_q = [17, 65, 33]
    seqlens_k = [29, 65, 48] if not causal else [29, 65, 33]
    cu_q = torch.tensor(
        [0, *torch.tensor(seqlens_q).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    cu_k = torch.tensor(
        [0, *torch.tensor(seqlens_k).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    total_q, total_k = sum(seqlens_q), sum(seqlens_k)
    q0 = torch.randn(total_q, h_q, d_qk, device="cuda", dtype=dtype) * 0.5
    k0 = torch.randn(total_k, h_kv, d_qk, device="cuda", dtype=dtype) * 0.5
    v0 = torch.randn(total_k, h_kv, d_vo, device="cuda", dtype=dtype) * 0.5

    assert (
        mla_varlen_dispatcher.select(
            q0, k0, v0, cu_q, cu_k, max(seqlens_q), max(seqlens_k), causal=causal
        )
        is mla_backend._cuda_varlen_func
    )

    q_c, k_c, v_c = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    q_r, k_r, v_r = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]

    out_c, lse_c = flash_attn_varlen_func(
        q_c, k_c, v_c, cu_q, cu_k, max(seqlens_q), max(seqlens_k), causal=causal
    )
    with op_backend(mla="torch"):
        out_r, lse_r = flash_attn_varlen_func(
            q_r, k_r, v_r, cu_q, cu_k, max(seqlens_q), max(seqlens_k), causal=causal
        )

    assert out_c.shape == (total_q, h_q, d_vo)
    assert lse_c.shape == (total_q, h_q)
    assert lse_c.dtype == torch.float32
    assert lse_c.stride(0) == 1

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(out_c.float(), out_r.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(lse_c, lse_r, rtol=2e-3, atol=5e-3)

    do = torch.randn_like(out_c)
    out_c.backward(do)
    out_r.backward(do)
    grtol, gatol = _grad_tolerances(dtype)
    torch.testing.assert_close(
        q_c.grad.float(), q_r.grad.float(), rtol=grtol, atol=gatol
    )
    torch.testing.assert_close(
        k_c.grad.float(), k_r.grad.float(), rtol=grtol, atol=gatol
    )
    torch.testing.assert_close(
        v_c.grad.float(), v_r.grad.float(), rtol=grtol, atol=gatol
    )


@pytest.mark.cuda
@skip_no_cuda_attn
@pytest.mark.parametrize("is_varlen", [True, False])
def test_flash_attn_qkvpacked_and_kvpacked_fwd_bwd(is_varlen):
    torch.manual_seed(77)
    d_qk, d_vo, h = 192, 128, 4
    batch, seq = 3, 40
    total = batch * seq
    cu = torch.arange(0, total + 1, seq, device="cuda", dtype=torch.int32)

    qkv0 = (
        torch.randn(total, h, 2 * d_qk + d_vo, device="cuda", dtype=torch.bfloat16)
        * 0.4
    )
    qkv_c = qkv0.clone().requires_grad_(True)
    qkv_r = qkv0.clone().requires_grad_(True)

    out_c, lse_c = flash_attn_varlen_qkvpacked_func(
        qkv_c, cu, seq, d_qk, causal=True, is_varlen=is_varlen
    )
    with op_backend(mla="torch"):
        out_r, lse_r = flash_attn_varlen_qkvpacked_func(
            qkv_r, cu, seq, d_qk, causal=True, is_varlen=is_varlen
        )
    torch.testing.assert_close(out_c.float(), out_r.float(), rtol=2.5e-2, atol=2.5e-2)
    torch.testing.assert_close(lse_c, lse_r, rtol=2e-3, atol=5e-3)

    do = torch.randn_like(out_c)
    out_c.backward(do)
    out_r.backward(do)
    torch.testing.assert_close(
        qkv_c.grad.float(), qkv_r.grad.float(), rtol=4e-2, atol=4e-2
    )

    # Also check kvpacked with GQA (h_q=8, h_kv=2).
    q0 = torch.randn(total, 8, d_qk, device="cuda", dtype=torch.bfloat16) * 0.4
    kv0 = torch.randn(total, 2, d_qk + d_vo, device="cuda", dtype=torch.bfloat16) * 0.4
    q_c, kv_c = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True)
    q_r, kv_r = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True)
    out_c2, _ = flash_attn_varlen_kvpacked_func(
        q_c, kv_c, cu, cu, seq, seq, d_qk, causal=True, is_varlen=is_varlen
    )
    with op_backend(mla="torch"):
        out_r2, _ = flash_attn_varlen_kvpacked_func(
            q_r, kv_r, cu, cu, seq, seq, d_qk, causal=True, is_varlen=is_varlen
        )
    torch.testing.assert_close(out_c2.float(), out_r2.float(), rtol=2.5e-2, atol=2.5e-2)
    do2 = torch.randn_like(out_c2)
    out_c2.backward(do2)
    out_r2.backward(do2)
    torch.testing.assert_close(q_c.grad.float(), q_r.grad.float(), rtol=4e-2, atol=4e-2)
    torch.testing.assert_close(
        kv_c.grad.float(), kv_r.grad.float(), rtol=4e-2, atol=4e-2
    )


@pytest.mark.cuda
@skip_no_cuda_attn
def test_flash_attn_varlen_causal_q_longer_than_k_handles_masked_rows():
    """Rows with zero visible keys must output zeros and finite zero gradients."""
    torch.manual_seed(99)
    cu_q = torch.tensor([0, 20], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
    q = (
        torch.randn(20, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    ).requires_grad_(True)
    k = (
        torch.randn(8, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    ).requires_grad_(True)
    v = (
        torch.randn(8, 4, 64, device="cuda", dtype=torch.bfloat16) * 0.5
    ).requires_grad_(True)

    out, lse = flash_attn_varlen_func(q, k, v, cu_q, cu_k, 20, 8, causal=True)
    assert (out[:12] == 0).all()
    assert torch.isneginf(lse[:12]).all()
    out.sum().backward()
    assert torch.isfinite(q.grad).all() and (q.grad[:12] == 0).all()
    assert torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()


# ---------------------------------------------------------------------------
# 2. Inference Paged Decode (FlashMLASchedMeta + flash_mla_with_kvcache)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@skip_no_cuda_attn
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "batch,s_q,heads,v_dim,rope,page_size,max_len,causal",
    [
        (1, 1, 16, 512, 64, 16, 128, False),  # DeepSeek-V3 single-batch split-KV
        (8, 1, 16, 512, 64, 16, 96, False),  # DeepSeek-V3 multi-batch split-KV
        (16, 1, 16, 512, 64, 16, 64, False),  # Large multi-batch
        (4, 4, 16, 512, 64, 16, 80, True),  # Multi-token MTP causal decode
        (4, 12, 12, 100, 24, 8, 40, False),  # Non-multiple-of-16 heads & dims
        (4, 1, 32, 256, 64, 16, 80, False),  # Multi-head-group (2x16)
    ],
)
def test_flash_mla_with_kvcache_matches_reference(
    dtype, batch, s_q, heads, v_dim, rope, page_size, max_len, causal
):
    torch.manual_seed(202)
    qk_dim = v_dim + rope
    max_pages = (max_len + page_size - 1) // page_size
    num_pages = batch * max_pages + 4

    q = torch.randn(batch, s_q, heads, qk_dim, device="cuda", dtype=dtype) * 0.5
    cache = (
        torch.randn(num_pages, page_size, 1, qk_dim, device="cuda", dtype=dtype) * 0.5
    )
    perm = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    block_table = perm[: batch * max_pages].view(batch, max_pages).contiguous()
    cache_seqlens = torch.randint(
        max(1, s_q), max_len + 1, (batch,), device="cuda", dtype=torch.int32
    )

    meta, num_splits = get_mla_metadata()
    assert isinstance(meta, FlashMLASchedMeta) and num_splits is None

    assert (
        mla_kvcache_dispatcher.select(
            q,
            cache,
            block_table,
            cache_seqlens,
            v_dim,
            meta,
            softmax_scale=qk_dim**-0.5,
            causal=causal,
            enable_batch_invariant=False,
            new_latent=None,
        )
        is mla_backend._cuda_kvcache
    )

    with torch.no_grad():
        out_c, lse_c = flash_mla_with_kvcache(
            q,
            cache,
            block_table,
            cache_seqlens,
            v_dim,
            tile_scheduler_metadata=meta,
            causal=causal,
        )
        out_c2, lse_c2 = flash_mla_with_kvcache(
            q,
            cache,
            block_table,
            cache_seqlens,
            v_dim,
            tile_scheduler_metadata=meta,
            causal=causal,
        )
        with op_backend(mla="torch"):
            out_r, lse_r = flash_mla_with_kvcache(
                q,
                cache,
                block_table,
                cache_seqlens,
                v_dim,
                causal=causal,
            )

    assert out_c.shape == (batch, s_q, heads, v_dim)
    assert lse_c.shape == (batch, heads, s_q) and lse_c.dtype == torch.float32
    torch.testing.assert_close(out_c, out_c2, rtol=0, atol=0)
    torch.testing.assert_close(lse_c, lse_c2, rtol=0, atol=0)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(out_c.float(), out_r.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(lse_c, lse_r, rtol=2e-3, atol=5e-3)


@pytest.mark.cuda
@skip_no_cuda_attn
def test_flash_mla_sched_meta_and_batch_invariant_and_append():
    torch.manual_seed(301)
    b, s_q, h, qk_dim, v_dim = 4, 1, 16, 576, 512
    cache_c = torch.randn(32, 16, 1, qk_dim, device="cuda", dtype=torch.bfloat16) * 0.4
    cache_r = cache_c.clone()
    q = torch.randn(b, s_q, h, qk_dim, device="cuda", dtype=torch.bfloat16) * 0.4
    bt = torch.arange(32, device="cuda", dtype=torch.int32).view(b, 8)
    lens = torch.tensor([64, 48, 96, 120], device="cuda", dtype=torch.int32)
    new_lat = torch.randn(b, qk_dim, device="cuda", dtype=torch.bfloat16) * 0.4

    # In-place append + decode matches reference.
    out_c, lse_c = flash_mla_with_kvcache(
        q, cache_c, bt, lens, v_dim, new_latent=new_lat
    )
    with op_backend(mla="torch"):
        out_r, lse_r = flash_mla_with_kvcache(
            q, cache_r, bt, lens, v_dim, new_latent=new_lat
        )
    torch.testing.assert_close(cache_c, cache_r, rtol=0, atol=0)
    torch.testing.assert_close(out_c.float(), out_r.float(), rtol=2.5e-2, atol=2.5e-2)
    torch.testing.assert_close(lse_c, lse_r, rtol=2e-3, atol=5e-3)

    # Batch invariance + FlashMLASchedMeta mismatch guard.
    meta, _ = get_mla_metadata()
    out_full, lse_full = flash_mla_with_kvcache(
        q,
        cache_c,
        bt,
        lens + 1,
        v_dim,
        tile_scheduler_metadata=meta,
        enable_batch_invariant=True,
    )
    out_single, lse_single = flash_mla_with_kvcache(
        q[:1], cache_c, bt[:1], (lens + 1)[:1], v_dim, enable_batch_invariant=True
    )
    torch.testing.assert_close(out_full[:1], out_single, rtol=0, atol=0)
    torch.testing.assert_close(lse_full[:1], lse_single, rtol=0, atol=0)

    with pytest.raises(AssertionError, match="sched_meta.config.b"):
        flash_mla_with_kvcache(
            q[:2],
            cache_c,
            bt[:2],
            lens[:2],
            v_dim,
            tile_scheduler_metadata=meta,
            enable_batch_invariant=True,
        )


# ---------------------------------------------------------------------------
# 3. End-to-End MLA Model Training (Fwd + Bwd) and Multi-Batch Cached Decode + Graph
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@skip_no_cuda_attn
def test_mla_layer_training_fwd_bwd_matches_torch():
    """MLA training forward + backward routes through native FlashAttnVarlenFunc."""
    torch.manual_seed(505)
    dim, heads, lora, nope, rope, v_dim = 256, 8, 128, 128, 64, 128
    layer_c = MLA(
        dim=dim,
        n_heads=heads,
        kv_lora_rank=lora,
        qk_nope_head_dim=nope,
        qk_rope_head_dim=rope,
        v_head_dim=v_dim,
    ).to(device="cuda", dtype=torch.bfloat16)
    layer_r = MLA(
        dim=dim,
        n_heads=heads,
        kv_lora_rank=lora,
        qk_nope_head_dim=nope,
        qk_rope_head_dim=rope,
        v_head_dim=v_dim,
    ).to(device="cuda", dtype=torch.bfloat16)
    layer_r.load_state_dict(layer_c.state_dict())

    rotary = RotaryEmbedding(rope, 128).to("cuda")
    x0 = torch.randn(2, 35, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    pos = torch.arange(35, device="cuda")[None].expand(2, -1)
    freqs = rotary(x0, pos)

    x_c = x0.clone().requires_grad_(True)
    x_r = x0.clone().requires_grad_(True)
    out_c = layer_c(x_c, freqs, is_causal=True)
    with op_backend(mla="torch"):
        out_r = layer_r(x_r, freqs, is_causal=True)

    torch.testing.assert_close(out_c, out_r, rtol=2.5e-2, atol=2.5e-2)
    grad = torch.randn_like(out_c)
    out_c.backward(grad)
    out_r.backward(grad)
    torch.testing.assert_close(x_c.grad, x_r.grad, rtol=4e-2, atol=4e-2)
    for (n, p_c), (_, p_r) in zip(
        layer_c.named_parameters(), layer_r.named_parameters()
    ):
        torch.testing.assert_close(
            p_c.grad, p_r.grad, rtol=5e-2, atol=5e-2, msg=f"grad mismatch in {n}"
        )


@pytest.mark.cuda
@skip_no_cuda_attn
def test_mla_multibatch_paged_decode_and_cuda_graph_match_prefill():
    """End-to-end multi-batch MLA paged decode + CUDA Graph matches dense prefill."""
    torch.manual_seed(303)
    batch, seq_len = 8, 9
    dim, heads, lora, nope, rope, v_dim = 256, 16, 128, 64, 32, 64
    page_size = 4
    layer = (
        MLA(
            dim=dim,
            n_heads=heads,
            kv_lora_rank=lora,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rope,
            v_head_dim=v_dim,
        )
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    rotary = RotaryEmbedding(rope, 64).to("cuda")
    x = torch.randn(batch, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(seq_len, device="cuda")[None].expand(batch, -1)

    spec = LatentSpec(n_layers=1, kv_lora_rank=lora, qk_rope_head_dim=rope)
    pages_per_seq = (seq_len + page_size - 1) // page_size
    storage = LatentStorage(
        size=batch * pages_per_seq * page_size,
        spec=spec,
        page_size=page_size,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )
    page_table = torch.arange(
        batch * pages_per_seq, device="cuda", dtype=torch.int32
    ).view(batch, pages_per_seq)

    with torch.no_grad():
        dense = layer(x, rotary(x, positions), is_causal=True)

        prefix_len = 5
        prefill_cache = PrefillKVCache(
            k_buffer=None,
            v_buffer=None,
            page_table=page_table,
            cache_seqlens=torch.zeros(batch, device="cuda", dtype=torch.int32),
            cu_seqlens_q=None,
            latent=storage,
        )
        prefill_out = layer(
            x[:, :prefix_len],
            rotary(x[:, :prefix_len], positions[:, :prefix_len]),
            kv_cache=prefill_cache,
            is_causal=True,
        )
        torch.testing.assert_close(
            prefill_out, dense[:, :prefix_len], rtol=2e-2, atol=2e-2
        )

        for step in range(prefix_len, seq_len - 1):
            step_x = x[:, step : step + 1]
            step_rot = rotary(step_x, positions[:, step : step + 1])
            dec_cache = DecodeKVCache(
                k_buffer=None,
                v_buffer=None,
                page_table=page_table,
                cache_seqlens=torch.full(
                    (batch,), step, device="cuda", dtype=torch.int32
                ),
                o_part=None,
                ml_part=None,
                output=None,
                latent=storage,
            )
            step_out = layer(step_x, step_rot, kv_cache=dec_cache)
            torch.testing.assert_close(
                step_out, dense[:, step : step + 1], rtol=2e-2, atol=2e-2
            )

        last_x = x[:, seq_len - 1 : seq_len]
        last_rot = rotary(last_x, positions[:, seq_len - 1 : seq_len])
        last_cache = DecodeKVCache(
            k_buffer=None,
            v_buffer=None,
            page_table=page_table,
            cache_seqlens=torch.full(
                (batch,), seq_len - 1, device="cuda", dtype=torch.int32
            ),
            o_part=None,
            ml_part=None,
            output=None,
            latent=storage,
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _ = layer(last_x, last_rot, kv_cache=last_cache)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                graph_out = layer(last_x, last_rot, kv_cache=last_cache)
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(
            graph_out, dense[:, seq_len - 1 : seq_len], rtol=2e-2, atol=2e-2
        )
