/*
 * FlashMLA-aligned host entries (mla_varlen_fwd, mla_varlen_bwd, mla_with_kvcache).
 * Owns all CUDA tensor validation, output/scratch allocation, and dispatch into _C_attention.
 */

#include <cmath>
#include <cstdint>
#include <tuple>

#include "entry.h"
#include <api/torch/attention.h>

namespace astrai::attention {
namespace {

constexpr int64_t kIntMax = std::numeric_limits<int>::max();

template <typename Fn>
inline void visit_mla_varlen_inst(int head_dim_qk, int head_dim_vo, DType dtype, Fn&& fn) {
    visit_half_dtype(dtype, [&](auto dt_tag) {
        constexpr DType kDType = decltype(dt_tag)::value;
        switch ((head_dim_qk << 12) | head_dim_vo) {
        case (64 << 12) | 64:
            return fn(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                      std::integral_constant<DType, kDType>{});
        case (96 << 12) | 64:
            return fn(std::integral_constant<int, 96>{}, std::integral_constant<int, 64>{},
                      std::integral_constant<DType, kDType>{});
        case (128 << 12) | 64:
            return fn(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{},
                      std::integral_constant<DType, kDType>{});
        case (128 << 12) | 128:
            return fn(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{},
                      std::integral_constant<DType, kDType>{});
        case (192 << 12) | 128:
            return fn(std::integral_constant<int, 192>{}, std::integral_constant<int, 128>{},
                      std::integral_constant<DType, kDType>{});
        default:
            TORCH_CHECK(false, "mla_varlen has no instantiation for (head_dim_qk=", head_dim_qk,
                        ", head_dim_vo=", head_dim_vo,
                        "); instantiated: (64,64), (96,64), (128,64), (128,128), (192,128)");
        }
    });
}

void pack_varlen_inputs(const torch::Tensor& q,
                        const torch::Tensor& k,
                        const torch::Tensor& v,
                        const torch::Tensor& cu_seqlens_qo,
                        const torch::Tensor& cu_seqlens_kv,
                        int64_t max_seqlen_qo,
                        int64_t max_seqlen_kv,
                        bool causal,
                        c10::optional<double> softmax_scale,
                        bool is_varlen,
                        MlaVarlenParams& p,
                        DType& dtype) {
    TensorCheck(q, "q").cuda().dtypes({at::kBFloat16, at::kHalf}).dim(3).inner_contiguous();
    dtype = to_native_dtype(q.scalar_type(), "mla_varlen");
    TensorCheck(k, "k").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(v, "v").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(cu_seqlens_qo, "cu_seqlens_qo").same_device(q).dtype(at::kInt).dim(1).contiguous();
    TensorCheck(cu_seqlens_kv, "cu_seqlens_kv").same_device(q).dtype(at::kInt).dim(1).contiguous();

    const int64_t total_qo = q.size(0), q_head = q.size(1), head_dim_qk = q.size(2);
    const int64_t total_kv = k.size(0), kv_head = k.size(1), head_dim_vo = v.size(2);
    const int64_t batch = cu_seqlens_qo.numel() - 1;

    TORCH_CHECK_VALUE(batch >= 0 && cu_seqlens_kv.numel() == cu_seqlens_qo.numel(),
                      "cu_seqlens_qo and cu_seqlens_kv must share length >= 1");
    TORCH_CHECK_VALUE(k.size(2) == head_dim_qk && v.size(0) == total_kv && v.size(1) == kv_head,
                      "K/V shape mismatch with Q");
    TORCH_CHECK_VALUE(q_head > 0 && kv_head > 0 && q_head % kv_head == 0,
                      "q_head must be a positive multiple of kv_head");

    int64_t eff_max_qo = max_seqlen_qo;
    int64_t eff_max_kv = max_seqlen_kv;
    if (!is_varlen && batch > 0) {
        TORCH_CHECK_VALUE(
            total_qo % batch == 0 && total_kv % batch == 0,
            "fixed-length mode (is_varlen=False) requires token counts divisible by batch");
        eff_max_qo = total_qo / batch;
        eff_max_kv = total_kv / batch;
    }

    TORCH_CHECK(batch <= kIntMax && total_qo <= kIntMax && total_kv <= kIntMax &&
                    q_head <= kIntMax && kv_head <= kIntMax && head_dim_qk <= kIntMax &&
                    head_dim_vo <= kIntMax && eff_max_qo >= 0 && eff_max_qo <= kIntMax &&
                    eff_max_kv >= 0 && eff_max_kv <= kIntMax,
                "MLA varlen dimensions exceed int32 bounds");

    p.q_ptr = q.data_ptr();
    p.k_ptr = k.data_ptr();
    p.v_ptr = v.data_ptr();
    p.cu_seqlens_qo = cu_seqlens_qo.data_ptr<int>();
    p.cu_seqlens_kv = cu_seqlens_kv.data_ptr<int>();

    p.batch = static_cast<int>(batch);
    p.total_qo = static_cast<int>(total_qo);
    p.total_kv = static_cast<int>(total_kv);
    p.q_head = static_cast<int>(q_head);
    p.kv_head = static_cast<int>(kv_head);
    p.head_dim_qk = static_cast<int>(head_dim_qk);
    p.head_dim_vo = static_cast<int>(head_dim_vo);
    p.max_seqlen_qo = static_cast<int>(eff_max_qo);
    p.max_seqlen_kv = static_cast<int>(eff_max_kv);

    p.q_t_stride = q.stride(0);
    p.q_h_stride = q.stride(1);
    p.k_t_stride = k.stride(0);
    p.k_h_stride = k.stride(1);
    p.v_t_stride = v.stride(0);
    p.v_h_stride = v.stride(1);

    const double scale_val =
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim_qk)));
    p.scale = check_positive_scale(scale_val, "mla_varlen");
    p.is_causal = causal;
    p.is_varlen = is_varlen;
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor> mla_varlen_fwd(torch::Tensor q,
                                                        torch::Tensor k,
                                                        torch::Tensor v,
                                                        torch::Tensor cu_seqlens_qo,
                                                        torch::Tensor cu_seqlens_kv,
                                                        int64_t max_seqlen_qo,
                                                        int64_t max_seqlen_kv,
                                                        bool causal,
                                                        c10::optional<double> softmax_scale,
                                                        bool is_varlen) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    MlaVarlenParams p{};
    DType dtype = DType::kBFloat16;
    pack_varlen_inputs(q, k, v, cu_seqlens_qo, cu_seqlens_kv, max_seqlen_qo, max_seqlen_kv, causal,
                       softmax_scale, is_varlen, p, dtype);

    auto out = torch::empty({p.total_qo, p.q_head, p.head_dim_vo}, q.options());
    auto lse = torch::empty({p.q_head, p.total_qo}, q.options().dtype(at::kFloat)).t();
    if (p.batch == 0 || p.total_qo == 0) {
        return {out, lse};
    }
    if (p.total_kv == 0 || p.max_seqlen_qo == 0 || p.max_seqlen_kv == 0) {
        out.zero_();
        lse.fill_(-std::numeric_limits<float>::infinity());
        return {out, lse};
    }

    p.o_ptr = out.data_ptr();
    p.lse_ptr = lse.data_ptr<float>();
    p.o_t_stride = out.stride(0);
    p.o_h_stride = out.stride(1);

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    visit_mla_varlen_inst(p.head_dim_qk, p.head_dim_vo, dtype, [&](auto dqk, auto dvo, auto dt) {
        launch_mla_varlen_fwd_inst<decltype(dqk)::value, decltype(dvo)::value, decltype(dt)::value>(
            p, stream);
    });
    return {out, lse};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
mla_varlen_bwd(torch::Tensor do_tensor,
               torch::Tensor q,
               torch::Tensor k,
               torch::Tensor v,
               torch::Tensor out,
               torch::Tensor lse,
               torch::Tensor cu_seqlens_qo,
               torch::Tensor cu_seqlens_kv,
               int64_t max_seqlen_qo,
               int64_t max_seqlen_kv,
               bool causal,
               c10::optional<double> softmax_scale,
               bool is_varlen) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    MlaVarlenParams p{};
    DType dtype = DType::kBFloat16;
    pack_varlen_inputs(q, k, v, cu_seqlens_qo, cu_seqlens_kv, max_seqlen_qo, max_seqlen_kv, causal,
                       softmax_scale, is_varlen, p, dtype);

    if (do_tensor.stride(-1) != 1) {
        do_tensor = do_tensor.contiguous();
    }
    TensorCheck(out, "out").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(do_tensor, "do").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(lse, "lse").same_device(q).dtype(at::kFloat).dim(2);
    TORCH_CHECK(out.size(0) == p.total_qo && out.size(1) == p.q_head && out.size(2) == p.head_dim_vo,
                "out shape must be [total_qo, q_head, head_dim_vo]");
    TORCH_CHECK(do_tensor.sizes() == out.sizes(), "do shape must match out");
    TORCH_CHECK(lse.size(0) == p.total_qo && lse.size(1) == p.q_head &&
                    (p.total_qo <= 1 || lse.stride(0) == 1) &&
                    (p.q_head <= 1 || lse.stride(1) == p.total_qo),
                "lse must have layout [q_head, total_qo].T");

    auto dq = torch::empty({p.total_qo, p.q_head, p.head_dim_qk}, q.options());
    auto dk = torch::empty({p.total_kv, p.kv_head, p.head_dim_qk}, k.options());
    auto dv = torch::empty({p.total_kv, p.kv_head, p.head_dim_vo}, v.options());
    if (p.batch == 0 || p.total_qo == 0 || p.total_kv == 0 || p.max_seqlen_qo == 0 ||
        p.max_seqlen_kv == 0) {
        dq.zero_();
        dk.zero_();
        dv.zero_();
        return {dq, dk, dv};
    }

    p.o_ptr = out.data_ptr();
    p.lse_ptr = lse.data_ptr<float>();
    p.do_ptr = do_tensor.data_ptr();
    p.dq_ptr = dq.data_ptr();
    p.dk_ptr = dk.data_ptr();
    p.dv_ptr = dv.data_ptr();
    p.o_t_stride = out.stride(0);
    p.o_h_stride = out.stride(1);
    p.do_t_stride = do_tensor.stride(0);
    p.do_h_stride = do_tensor.stride(1);
    p.dq_t_stride = dq.stride(0);
    p.dq_h_stride = dq.stride(1);
    p.dk_t_stride = dk.stride(0);
    p.dk_h_stride = dk.stride(1);
    p.dv_t_stride = dv.stride(0);
    p.dv_h_stride = dv.stride(1);

    // Compact packed-token scratch: [dq_acc (16-byte aligned) | delta].
    const int64_t dq_acc_elems =
        ((static_cast<int64_t>(p.total_qo) * p.q_head * p.head_dim_qk) + 3) & ~int64_t(3);
    const int64_t delta_elems = static_cast<int64_t>(p.q_head) * p.total_qo;
    auto scratch = torch::empty({dq_acc_elems + delta_elems}, q.options().dtype(at::kFloat));
    p.dq_acc_ptr = scratch.data_ptr<float>();
    p.delta_ptr = p.dq_acc_ptr + dq_acc_elems;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    visit_mla_varlen_inst(p.head_dim_qk, p.head_dim_vo, dtype, [&](auto dqk, auto dvo, auto dt) {
        launch_mla_varlen_bwd_inst<decltype(dqk)::value, decltype(dvo)::value, decltype(dt)::value>(
            p, stream);
    });
    return {dq, dk, dv};
}

std::tuple<torch::Tensor, torch::Tensor>
mla_with_kvcache(torch::Tensor q,
                 torch::Tensor k_cache,
                 torch::Tensor block_table,
                 torch::Tensor cache_seqlens,
                 int64_t head_dim_v,
                 c10::optional<double> softmax_scale,
                 bool causal,
                 bool enable_batch_invariant,
                 c10::optional<torch::Tensor> new_latent,
                 c10::optional<torch::Tensor> o_part,
                 c10::optional<torch::Tensor> ml_part) {
    TensorCheck(q, "q").cuda().dtypes({at::kBFloat16, at::kHalf}).dim(4).inner_contiguous();
    const DType dtype = to_native_dtype(q.scalar_type(), "mla_with_kvcache");
    TensorCheck(k_cache, "k_cache").same_device(q).same_dtype(q).dim(4).contiguous();
    TensorCheck(block_table, "block_table")
        .same_device(q)
        .dtype(at::kInt)
        .dim(2)
        .inner_contiguous();
    TensorCheck(cache_seqlens, "cache_seqlens").same_device(q).dtype(at::kInt).dim(1).contiguous();

    const int64_t batch = q.size(0), s_q = q.size(1), q_head = q.size(2), head_dim_k = q.size(3);
    const int64_t num_pages = k_cache.size(0), page_size = k_cache.size(1);
    const int64_t max_pages = block_table.size(1);

    TORCH_CHECK_VALUE(s_q > 0 && q_head > 0 && head_dim_k > 0 && head_dim_v > 0 &&
                          head_dim_v <= head_dim_k,
                      "invalid MLA kvcache query/value dimensions");
    TORCH_CHECK_VALUE(page_size > 0 && k_cache.size(2) == 1 && k_cache.size(3) == head_dim_k,
                      "k_cache must be [num_pages, page_size, 1, head_dim_k]");
    TORCH_CHECK_VALUE(block_table.size(0) == batch && cache_seqlens.size(0) == batch,
                      "block_table/cache_seqlens batch mismatch");
    TORCH_CHECK(batch <= kIntMax && s_q <= kIntMax && q_head <= kIntMax && head_dim_k <= kIntMax &&
                    head_dim_v <= kIntMax && num_pages <= kIntMax && page_size <= kIntMax &&
                    max_pages <= kIntMax,
                "MLA kvcache dimensions exceed int32 bounds");

    MlaDecodeParams p{};
    p.q_ptr = q.data_ptr();
    p.k_ptr = k_cache.data_ptr();
    p.page_table = block_table.data_ptr<int>();
    p.cache_seqlens = cache_seqlens.data_ptr<int>();
    p.batch = static_cast<int>(batch);
    p.s_q = static_cast<int>(s_q);
    p.q_head = static_cast<int>(q_head);
    p.head_dim_k = static_cast<int>(head_dim_k);
    p.head_dim_v = static_cast<int>(head_dim_v);
    p.num_pages = static_cast<int>(num_pages);
    p.page_size = static_cast<int>(page_size);
    p.max_pages = static_cast<int>(max_pages);
    p.num_splits = 0; // 0 = let kernel choose up to internal split cap
    p.q_b_stride = q.stride(0);
    p.q_s_stride = q.stride(1);
    p.q_h_stride = q.stride(2);
    p.table_b_stride = block_table.stride(0);
    p.scale = check_positive_scale(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim_k))),
        "mla_with_kvcache");
    p.is_causal = causal;
    p.batch_invariant = enable_batch_invariant;

    if (new_latent.has_value() && new_latent->defined()) {
        TORCH_CHECK_VALUE(s_q == 1, "new_latent in-place append requires s_q == 1");
        const auto& nl = *new_latent;
        TensorCheck(nl, "new_latent").same_device(q).same_dtype(q).dim(2).inner_contiguous();
        TORCH_CHECK_VALUE(nl.size(0) == batch && nl.size(1) == head_dim_k,
                          "new_latent must have shape [batch, head_dim_k]");
        p.new_k_ptr = nl.data_ptr();
        p.new_k_b_stride = nl.stride(0);
    }

    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    auto out = torch::empty({batch, s_q, q_head, head_dim_v}, q.options());
    auto lse = torch::empty({batch, q_head, s_q}, q.options().dtype(at::kFloat));
    p.o_ptr = out.data_ptr();
    p.lse_ptr = lse.data_ptr<float>();
    if (batch == 0) {
        return {out, lse};
    }

    const bool has_o = validate_split_buffers(o_part, ml_part, q);
    const int64_t rows = batch * s_q * q_head;
    if (has_o) {
        const int64_t o_cap = o_part->numel() / (rows * head_dim_v);
        const int64_t ml_cap = ml_part->numel() / (rows * 2);
        const int64_t ws_cap = std::min(o_cap, ml_cap);
        if (ws_cap >= 1) {
            p.num_splits = static_cast<int>(std::min<int64_t>(ws_cap, kIntMax));
        }
    }

    SplitWorkspace workspace;
    auto allocate = [&](bool direct) {
        if (!direct) {
            const int64_t o_needed = rows * p.num_splits * head_dim_v;
            const int64_t ml_needed = rows * p.num_splits * 2;
            if (has_o && o_part->numel() >= o_needed && ml_part->numel() >= ml_needed) {
                p.o_part = o_part->data_ptr<float>();
                p.ml_part = ml_part->data_ptr<float>();
            } else {
                alloc_split_workspace(workspace, rows, p.num_splits, head_dim_v, q, p.o_part,
                                      p.ml_part);
            }
        }
    };
    auto hook = make_split_alloc_hook(allocate);

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    visit_half_dtype(dtype, [&](auto dt_tag) {
        launch_mla_kvcache_inst<decltype(dt_tag)::value>(p, stream, hook);
    });
    return {out, lse};
}

} // namespace astrai::attention
