/*
 * FlashMLA-aligned host entries (mla_varlen_fwd, mla_varlen_bwd, mla_with_kvcache).
 * Pure host C++ compiled alongside attention.cpp / varlen.cpp / cache.cpp inside _C_attention.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>

#include <api/native/attention.h>
#include <api/native/attention_launch.h>
#include <api/torch/attention.h>
#include <api/torch/check.h>

namespace astrai::attention {
namespace {

template <typename Fn>
inline void visit_mla_varlen_inst(int head_dim_qk, int head_dim_vo, DType dtype, Fn&& fn) {
    auto dispatch_pair = [&](auto dt_tag) {
        constexpr DType kDType = decltype(dt_tag)::value;
        const int key = (head_dim_qk << 12) | head_dim_vo;
        switch (key) {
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
    };
    if (dtype == DType::kBFloat16) {
        dispatch_pair(std::integral_constant<DType, DType::kBFloat16>{});
    } else {
        dispatch_pair(std::integral_constant<DType, DType::kFloat16>{});
    }
}

void check_lse_layout(const torch::Tensor& lse,
                      const torch::Tensor& q,
                      int64_t total_qo,
                      int64_t q_head) {
    TensorCheck(lse, "lse").same_device(q).dtype(at::kFloat).dim(2);
    TORCH_CHECK(lse.size(0) == total_qo && lse.size(1) == q_head, "lse must be [total_qo, q_head]");
    TORCH_CHECK(total_qo <= 1 || lse.stride(0) == 1,
                "lse must be contiguous on the sequence-length dimension (stride(0) == 1)");
    TORCH_CHECK(q_head <= 1 || lse.stride(1) == total_qo,
                "lse must have head stride == total_qo (layout [q_head, total_qo].T)");
}

void pack_varlen_common(const torch::Tensor& q,
                        const torch::Tensor& k,
                        const torch::Tensor& v,
                        const torch::Tensor& cu_seqlens_qo,
                        const torch::Tensor& cu_seqlens_kv,
                        const torch::Tensor& out,
                        const torch::Tensor& lse,
                        int64_t mask_mode_code,
                        double softmax_scale,
                        int64_t max_seqlen_qo,
                        int64_t max_seqlen_kv,
                        bool is_varlen,
                        MlaVarlenParams& p,
                        DType& dtype) {
    TensorCheck(q, "q").cuda().dtypes({at::kBFloat16, at::kHalf}).dim(3).inner_contiguous();
    dtype = to_native_dtype(q.scalar_type(), "mla_varlen");
    TensorCheck(k, "k").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(v, "v").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(out, "out").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(cu_seqlens_qo, "cu_seqlens_qo").same_device(q).dtype(at::kInt).dim(1).contiguous();
    TensorCheck(cu_seqlens_kv, "cu_seqlens_kv").same_device(q).dtype(at::kInt).dim(1).contiguous();

    const int64_t total_qo = q.size(0);
    const int64_t q_head = q.size(1);
    const int64_t head_dim_qk = q.size(2);
    const int64_t total_kv = k.size(0);
    const int64_t kv_head = k.size(1);
    const int64_t head_dim_vo = v.size(2);
    const int64_t batch = cu_seqlens_qo.numel() - 1;

    TORCH_CHECK(batch >= 0 && cu_seqlens_kv.numel() == cu_seqlens_qo.numel(),
                "cu_seqlens_qo and cu_seqlens_kv must share length >= 1");
    TORCH_CHECK(k.size(2) == head_dim_qk && v.size(0) == total_kv && v.size(1) == kv_head,
                "K/V shape mismatch with Q");
    TORCH_CHECK(out.size(0) == total_qo && out.size(1) == q_head && out.size(2) == head_dim_vo,
                "out shape must be [total_qo, q_head, head_dim_vo]");
    TORCH_CHECK(q_head > 0 && kv_head > 0 && q_head % kv_head == 0,
                "q_head must be a positive multiple of kv_head");
    check_lse_layout(lse, q, total_qo, q_head);
    TORCH_CHECK(mask_mode_code == 0 || mask_mode_code == 1,
                "mask_mode_code must be 0 (non-causal) or 1 (causal)");
    TORCH_CHECK(std::isfinite(softmax_scale) && softmax_scale > 0.0,
                "softmax_scale must be finite and positive");

    int64_t eff_max_qo = max_seqlen_qo;
    int64_t eff_max_kv = max_seqlen_kv;
    if (!is_varlen && batch > 0) {
        TORCH_CHECK(total_qo % batch == 0 && total_kv % batch == 0,
                    "fixed-length mode (is_varlen=False) requires total_tokens divisible by batch");
        eff_max_qo = total_qo / batch;
        eff_max_kv = total_kv / batch;
    }

    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    TORCH_CHECK(batch <= kIntMax && total_qo <= kIntMax && total_kv <= kIntMax &&
                    q_head <= kIntMax && kv_head <= kIntMax && head_dim_qk <= kIntMax &&
                    head_dim_vo <= kIntMax && eff_max_qo >= 0 && eff_max_qo <= kIntMax &&
                    eff_max_kv >= 0 && eff_max_kv <= kIntMax,
                "MLA varlen dimensions exceed int32 bounds");

    p.q_ptr = q.data_ptr();
    p.k_ptr = k.data_ptr();
    p.v_ptr = v.data_ptr();
    p.o_ptr = out.data_ptr();
    p.lse_ptr = lse.data_ptr<float>();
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
    p.o_t_stride = out.stride(0);
    p.o_h_stride = out.stride(1);

    p.scale = static_cast<float>(softmax_scale);
    p.is_causal = mask_mode_code == 1;
    p.is_varlen = is_varlen;
}

} // namespace

void mla_varlen_fwd(torch::Tensor /*workspace_buffer*/,
                    torch::Tensor q,
                    torch::Tensor k,
                    torch::Tensor v,
                    torch::Tensor cu_seqlens_qo,
                    torch::Tensor cu_seqlens_kv,
                    torch::Tensor out,
                    torch::Tensor lse,
                    int64_t mask_mode_code,
                    double softmax_scale,
                    int64_t max_seqlen_qo,
                    int64_t max_seqlen_kv,
                    bool is_varlen) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    MlaVarlenParams p{};
    DType dtype = DType::kBFloat16;
    pack_varlen_common(q, k, v, cu_seqlens_qo, cu_seqlens_kv, out, lse, mask_mode_code,
                       softmax_scale, max_seqlen_qo, max_seqlen_kv, is_varlen, p, dtype);
    if (p.batch == 0 || p.total_qo == 0) {
        return;
    }
    if (p.total_kv == 0 || p.max_seqlen_kv == 0) {
        out.zero_();
        lse.fill_(-std::numeric_limits<float>::infinity());
        return;
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    visit_mla_varlen_inst(p.head_dim_qk, p.head_dim_vo, dtype, [&](auto dqk, auto dvo, auto dt) {
        launch_mla_varlen_fwd_inst<decltype(dqk)::value, decltype(dvo)::value, decltype(dt)::value>(
            p, stream);
    });
}

void mla_varlen_bwd(torch::Tensor workspace_buffer,
                    torch::Tensor do_tensor,
                    torch::Tensor q,
                    torch::Tensor k,
                    torch::Tensor v,
                    torch::Tensor out,
                    torch::Tensor lse,
                    torch::Tensor cu_seqlens_qo,
                    torch::Tensor cu_seqlens_kv,
                    torch::Tensor dq,
                    torch::Tensor dk,
                    torch::Tensor dv,
                    int64_t mask_mode_code,
                    double softmax_scale,
                    int64_t max_seqlen_qo,
                    int64_t max_seqlen_kv,
                    bool is_varlen) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    MlaVarlenParams p{};
    DType dtype = DType::kBFloat16;
    pack_varlen_common(q, k, v, cu_seqlens_qo, cu_seqlens_kv, out, lse, mask_mode_code,
                       softmax_scale, max_seqlen_qo, max_seqlen_kv, is_varlen, p, dtype);

    TensorCheck(do_tensor, "do").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(dq, "dq").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(dk, "dk").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TensorCheck(dv, "dv").same_device(q).same_dtype(q).dim(3).inner_contiguous();
    TORCH_CHECK(do_tensor.sizes() == out.sizes(), "do shape must match out");
    TORCH_CHECK(dq.sizes() == q.sizes(), "dq shape must match q");
    TORCH_CHECK(dk.sizes() == k.sizes(), "dk shape must match k");
    TORCH_CHECK(dv.sizes() == v.sizes(), "dv shape must match v");

    if (p.batch == 0 || p.total_qo == 0 || p.total_kv == 0 || p.max_seqlen_qo == 0 ||
        p.max_seqlen_kv == 0) {
        dq.zero_();
        dk.zero_();
        dv.zero_();
        return;
    }

    p.do_ptr = do_tensor.data_ptr();
    p.dq_ptr = dq.data_ptr();
    p.dk_ptr = dk.data_ptr();
    p.dv_ptr = dv.data_ptr();
    p.do_t_stride = do_tensor.stride(0);
    p.do_h_stride = do_tensor.stride(1);
    p.dq_t_stride = dq.stride(0);
    p.dq_h_stride = dq.stride(1);
    p.dk_t_stride = dk.stride(0);
    p.dk_h_stride = dk.stride(1);
    p.dv_t_stride = dv.stride(0);
    p.dv_h_stride = dv.stride(1);

    const int64_t dq_acc_elems =
        ((static_cast<int64_t>(p.total_qo) * p.q_head * p.head_dim_qk) + 3) & ~int64_t(3);
    const int64_t delta_elems = static_cast<int64_t>(p.q_head) * p.total_qo;
    const int64_t total_f32 = dq_acc_elems + delta_elems;
    const int64_t needed_bytes = total_f32 * static_cast<int64_t>(sizeof(float));

    torch::Tensor scratch;
    if (workspace_buffer.defined() && workspace_buffer.is_cuda() &&
        workspace_buffer.device() == q.device() && workspace_buffer.is_contiguous() &&
        static_cast<int64_t>(workspace_buffer.nbytes()) >= needed_bytes &&
        (reinterpret_cast<uintptr_t>(workspace_buffer.data_ptr()) & 15u) == 0u) {
        auto* base = reinterpret_cast<float*>(workspace_buffer.data_ptr());
        p.dq_acc_ptr = base;
        p.delta_ptr = base + dq_acc_elems;
    } else {
        scratch = torch::empty({total_f32}, q.options().dtype(at::kFloat));
        auto* base = scratch.data_ptr<float>();
        p.dq_acc_ptr = base;
        p.delta_ptr = base + dq_acc_elems;
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    visit_mla_varlen_inst(p.head_dim_qk, p.head_dim_vo, dtype, [&](auto dqk, auto dvo, auto dt) {
        launch_mla_varlen_bwd_inst<decltype(dqk)::value, decltype(dvo)::value, decltype(dt)::value>(
            p, stream);
    });
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mla_with_kvcache(torch::Tensor q,
                 torch::Tensor k_cache,
                 torch::Tensor block_table,
                 torch::Tensor cache_seqlens,
                 int64_t head_dim_v,
                 c10::optional<torch::Tensor> tile_scheduler_metadata,
                 c10::optional<torch::Tensor> num_splits,
                 double softmax_scale,
                 bool causal,
                 bool enable_batch_invariant,
                 c10::optional<torch::Tensor> new_latent) {
    TensorCheck(q, "q").cuda().dtypes({at::kBFloat16, at::kHalf}).dim(4).inner_contiguous();
    const DType dtype = to_native_dtype(q.scalar_type(), "mla_with_kvcache");
    TensorCheck(k_cache, "k_cache").same_device(q).same_dtype(q).dim(4).contiguous();
    TensorCheck(block_table, "block_table")
        .same_device(q)
        .dtype(at::kInt)
        .dim(2)
        .inner_contiguous();
    TensorCheck(cache_seqlens, "cache_seqlens").same_device(q).dtype(at::kInt).dim(1).contiguous();

    const int64_t batch = q.size(0);
    const int64_t s_q = q.size(1);
    const int64_t q_head = q.size(2);
    const int64_t head_dim_k = q.size(3);
    const int64_t num_pages = k_cache.size(0);
    const int64_t page_size = k_cache.size(1);
    const int64_t max_pages = block_table.size(1);
    constexpr int64_t kIntMax = std::numeric_limits<int>::max();

    TORCH_CHECK(s_q > 0 && q_head > 0 && head_dim_k > 0 && head_dim_v > 0 &&
                    head_dim_v <= head_dim_k,
                "invalid MLA kvcache query/value dimensions");
    TORCH_CHECK(page_size > 0 && k_cache.size(2) == 1 && k_cache.size(3) == head_dim_k,
                "k_cache must be [num_pages, page_size, 1, head_dim_k]");
    TORCH_CHECK(block_table.size(0) == batch && cache_seqlens.size(0) == batch,
                "block_table/cache_seqlens batch mismatch");
    TORCH_CHECK(batch <= kIntMax && s_q <= kIntMax && q_head <= kIntMax && head_dim_k <= kIntMax &&
                    head_dim_v <= kIntMax && num_pages <= kIntMax && page_size <= kIntMax &&
                    max_pages <= kIntMax,
                "MLA kvcache dimensions exceed int32 bounds");
    TORCH_CHECK(std::isfinite(softmax_scale) && softmax_scale > 0.0,
                "softmax_scale must be finite and positive");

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
    p.q_b_stride = q.stride(0);
    p.q_s_stride = q.stride(1);
    p.q_h_stride = q.stride(2);
    p.table_b_stride = block_table.stride(0);
    p.scale = static_cast<float>(softmax_scale);
    p.is_causal = causal;
    p.batch_invariant = enable_batch_invariant;

    if (new_latent.has_value() && new_latent->defined()) {
        TORCH_CHECK(s_q == 1, "new_latent in-place append requires s_q == 1");
        const auto& nl = *new_latent;
        TensorCheck(nl, "new_latent").same_device(q).same_dtype(q).dim(2).inner_contiguous();
        TORCH_CHECK(nl.size(0) == batch && nl.size(1) == head_dim_k,
                    "new_latent must have shape [batch, head_dim_k]");
        p.new_k_ptr = nl.data_ptr();
        p.new_k_b_stride = nl.stride(0);
    }

    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    auto out = torch::empty({batch, s_q, q_head, head_dim_v}, q.options());
    auto lse = torch::empty({batch, q_head, s_q}, q.options().dtype(at::kFloat));
    p.o_ptr = out.data_ptr();
    p.lse_ptr = lse.data_ptr<float>();

    auto int_opts = q.options().dtype(at::kInt);
    torch::Tensor sched_meta_t =
        (tile_scheduler_metadata.has_value() && tile_scheduler_metadata->defined())
            ? *tile_scheduler_metadata
            : torch::zeros({1, 8}, int_opts);
    torch::Tensor num_splits_t = (num_splits.has_value() && num_splits->defined())
                                     ? *num_splits
                                     : torch::zeros({batch + 1}, int_opts);

    if (batch == 0) {
        return {out, lse, sched_meta_t, num_splits_t};
    }

    torch::Tensor partial_out;
    torch::Tensor partial_ml;
    auto allocate = [&](bool direct) {
        if (!direct) {
            auto f32_opts = q.options().dtype(at::kFloat);
            partial_out = torch::empty({batch, s_q, q_head, p.num_splits, head_dim_v}, f32_opts);
            partial_ml = torch::empty({batch, s_q, q_head, p.num_splits, 2}, f32_opts);
            p.o_part = partial_out.data_ptr<float>();
            p.ml_part = partial_ml.data_ptr<float>();
        }
    };
    SplitAllocHook hook{
        [](void* ctx, bool direct) { (*static_cast<decltype(&allocate)>(ctx))(direct); },
        &allocate,
    };

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (dtype == DType::kBFloat16) {
        launch_mla_kvcache_inst<DType::kBFloat16>(p, stream, hook);
    } else {
        launch_mla_kvcache_inst<DType::kFloat16>(p, stream, hook);
    }
    return {out, lse, sched_meta_t, num_splits_t};
}

} // namespace astrai::attention
