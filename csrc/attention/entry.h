#pragma once
/* Tensor checks and packing shared by the native attention entries. */
#include <cmath>
#include <float.h>
#include <limits>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <api/native/attention.h>
#include <api/native/attention_launch.h>
#include <api/torch/check.h>

namespace astrai {
namespace attention {

// Q, mask, and contiguous KV bases use int offsets inside the kernels.
inline void check_int32_offset(const torch::Tensor& tensor, const char* name, int dimensions) {
    int64_t last_offset = 0;
    for (int dim = 0; dim < dimensions; ++dim) {
        const int64_t size = tensor.size(dim);
        const int64_t stride = tensor.stride(dim);
        TORCH_CHECK(size <= std::numeric_limits<int>::max() && stride >= 0 &&
                        stride <= std::numeric_limits<int>::max(),
                    name, " shape or stride exceeds int32 range");
        const int64_t last_index = size - 1;
        if (last_index <= 0) continue;
        TORCH_CHECK(stride <= (std::numeric_limits<int>::max() - last_offset) / last_index, name,
                    " indexed offset exceeds int32 range");
        last_offset += last_index * stride;
    }
}

/* Kernels use one dtype for Q/K/V/O, dispatched from Q's scalar type. */
inline void
check_qkv_dtype(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "Q/K/V must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "Q/K/V must be on the same CUDA device");
    TORCH_CHECK(k.scalar_type() == q.scalar_type(), "K dtype must match Q (", q.scalar_type(),
                "), got ", k.scalar_type());
    TORCH_CHECK(v.scalar_type() == q.scalar_type(), "V dtype must match Q (", q.scalar_type(),
                "), got ", v.scalar_type());
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf,
                "attention has no kernel for ", q.scalar_type(), " (instantiated: BFloat16, Half)");
}

// K and V use one stride tuple in the kernel. MLA can project V as an interleaved view.
inline void match_kv_layout(torch::Tensor& k, torch::Tensor& v) {
    if (k.strides() != v.strides()) {
        k = k.contiguous();
        v = v.contiguous();
    }
}

inline float check_positive_scale(double value, const char* name) {
    TORCH_CHECK(std::isfinite(value) && value > 0.0 && std::isfinite(static_cast<float>(value)) &&
                    static_cast<float>(value) > 0.0f,
                name, " scale must be finite and positive");
    return static_cast<float>(value);
}

/* Resolve the default scale; the entry fills output pointers after packing. */
inline void finish_pack(c10::optional<double> scale, AttentionParams& p) {
    const float value = check_positive_scale(
        scale.value_or(1.0 / std::sqrt(static_cast<double>(p.head_dim))), "native attention");
    TORCH_CHECK(p.batch > 0 && p.q_head > 0 && p.kv_head > 0 && p.q_len > 0,
                "attention batch, heads, and query length must be positive");
    TORCH_CHECK(static_cast<int64_t>(p.batch) * p.q_head <= std::numeric_limits<int>::max(),
                "attention batch * q_head exceeds int32 range");
    TORCH_CHECK(p.head_dim == 32 || p.head_dim == 64 || p.head_dim == 128 || p.head_dim == 256,
                "attention head_dim ", p.head_dim,
                " has no kernel instantiation (instantiated: 32 64 128 256)");
    p.scale = value;
    p.o_ptr = nullptr;
    p.o_part = nullptr;
    p.ml_part = nullptr;
}

inline void set_kv_split_size(AttentionParams& p, int64_t size) {
    TORCH_CHECK(size >= 0 && size <= std::numeric_limits<int>::max(), "invalid KV split size");
    p.kv_split_size = static_cast<int>(size);
    TORCH_CHECK(p.kv_split_size % 16 == 0, "KV split size must be a multiple of 16");
}

/*
 * ---- Shared mask packing ----
 * Accepts 2D [batch, kv_len], 3D [batch, q_len, kv_len],
 * or 4D [batch, n_heads, q_len, kv_len].
 * Head/q dimensions with size 1 broadcast (stride set to 0).
 */

inline void pack_mask(const c10::optional<torch::Tensor>& mask,
                      AttentionParams& p,
                      const torch::Device& device,
                      bool paged = false) {
    p.mask = nullptr;
    p.mask_q_size = 1;
    p.mask_k_size = 0;
    p.mask_b_stride = p.mask_h_stride = p.mask_q_stride = 0;
    if (!mask.has_value() || !mask->defined()) return;
    const auto& m = mask.value();
    TORCH_CHECK(m.device() == device && m.dtype() == torch::kBool,
                "mask must be bool on Q's device");
    TORCH_CHECK(m.dim() >= 2 && m.dim() <= 4, "mask must be 2D, 3D, or 4D");
    TORCH_CHECK(m.size(0) == 1 || m.size(0) == p.batch, "mask batch mismatch");
    TORCH_CHECK(m.stride(-1) == 1, "mask key dimension must be contiguous");
    const int limit = p.kv_len;
    TORCH_CHECK(paged ? (m.size(-1) > 0 && m.size(-1) <= limit) : m.size(-1) == limit,
                "mask kv_len mismatch");

    check_int32_offset(m, "mask", m.dim());
    p.mask = m.data_ptr<bool>();
    p.mask_k_size = static_cast<int>(m.size(-1));
    p.mask_b_stride = m.size(0) == 1 ? 0 : static_cast<int>(m.stride(0));
    if (m.dim() == 4) {
        TORCH_CHECK(m.size(1) == 1 || m.size(1) == p.q_head, "mask head mismatch");
        p.mask_h_stride = m.size(1) == 1 ? 0 : static_cast<int>(m.stride(1));
    }
    if (m.dim() >= 3) {
        const int q_dim = (int)m.dim() - 2;
        TORCH_CHECK(m.size(q_dim) == 1 || (paged ? (m.size(q_dim) > 0 && m.size(q_dim) <= p.q_len)
                                                 : m.size(q_dim) == p.q_len),
                    "mask q_len mismatch");
        p.mask_q_size = static_cast<int>(m.size(q_dim));
        p.mask_q_stride = p.mask_q_size == 1 ? 0 : static_cast<int>(m.stride(q_dim));
    }
}

template <typename Fn> inline void visit_half_dtype(DType dtype, Fn&& fn) {
    if (dtype == DType::kBFloat16) {
        fn(std::integral_constant<DType, DType::kBFloat16>{});
    } else {
        fn(std::integral_constant<DType, DType::kFloat16>{});
    }
}

struct SplitWorkspace {
    torch::Tensor o_part;
    torch::Tensor ml_part;
};

inline bool validate_split_buffers(const c10::optional<torch::Tensor>& o_part_buf,
                                   const c10::optional<torch::Tensor>& ml_part_buf,
                                   const torch::Tensor& q) {
    const bool has_o = o_part_buf.has_value() && o_part_buf->defined();
    const bool has_ml = ml_part_buf.has_value() && ml_part_buf->defined();
    TORCH_CHECK(has_o == has_ml, "split buffers must be provided together");
    if (has_o) {
        for (const auto* buffer_ptr : {&*o_part_buf, &*ml_part_buf}) {
            const auto& buffer = *buffer_ptr;
            TORCH_CHECK(buffer.device() == q.device(), "split buffers must be on Q's device");
            TORCH_CHECK(buffer.scalar_type() == torch::kFloat32 && buffer.is_contiguous(),
                        "split buffers must be contiguous f32 tensors");
        }
    }
    return has_o;
}

inline void alloc_split_workspace(SplitWorkspace& ws,
                                  int64_t rows,
                                  int64_t num_splits,
                                  int64_t head_dim_v,
                                  const torch::Tensor& q,
                                  float*& o_part_ptr,
                                  float*& ml_part_ptr) {
    const auto options = q.options().dtype(torch::kFloat32);
    ws.o_part = torch::empty({rows, num_splits, head_dim_v}, options);
    ws.ml_part = torch::empty({rows, num_splits, 2}, options);
    o_part_ptr = ws.o_part.data_ptr<float>();
    ml_part_ptr = ws.ml_part.data_ptr<float>();
}

template <typename Fn> inline SplitAllocHook make_split_alloc_hook(Fn& allocate) {
    return SplitAllocHook{
        [](void* ctx, bool direct_output) { (*static_cast<Fn*>(ctx))(direct_output); },
        &allocate,
    };
}

template <typename Fn> inline void visit_attention_inst(int head_dim, DType dtype, Fn&& fn) {
    visit_half_dtype(dtype, [&](auto dtype_tag) {
        constexpr DType kDType = decltype(dtype_tag)::value;
        switch (head_dim) {
        case 32:
            return fn(std::integral_constant<int, 32>{}, std::integral_constant<DType, kDType>{});
        case 64:
            return fn(std::integral_constant<int, 64>{}, std::integral_constant<DType, kDType>{});
        case 128:
            return fn(std::integral_constant<int, 128>{}, std::integral_constant<DType, kDType>{});
        case 256:
            return fn(std::integral_constant<int, 256>{}, std::integral_constant<DType, kDType>{});
        default:
            TORCH_CHECK(false, "attention head_dim ", head_dim,
                        " has no kernel instantiation (instantiated: 32 64 128 256)");
        }
    });
}

inline void dispatch_attention_dense(AttentionParams& p, DType dtype, cudaStream_t stream) {
    visit_attention_inst(p.head_dim, dtype, [&](auto hdim, auto dt) {
        launch_attention_dense_inst<decltype(hdim)::value, decltype(dt)::value>(p, stream);
    });
}

inline void dispatch_attention_varlen(AttentionParams& p, DType dtype, cudaStream_t stream) {
    visit_attention_inst(p.head_dim, dtype, [&](auto hdim, auto dt) {
        launch_attention_varlen_inst<decltype(hdim)::value, decltype(dt)::value>(p, stream);
    });
}

inline void dispatch_attention_kvcache(
    AttentionParams& p, DType dtype, bool fp8_cache, cudaStream_t stream, SplitAllocHook alloc) {
    if (fp8_cache || p.cu_seqlens_q || p.q_len != 1) {
        launch_append_kv_op(p, dtype, fp8_cache, stream);
    }
    visit_attention_inst(p.head_dim, dtype, [&](auto hdim, auto dt) {
        launch_attention_kvcache_inst<decltype(hdim)::value, decltype(dt)::value>(p, fp8_cache,
                                                                                  stream, alloc);
    });
}

} // namespace attention
} // namespace astrai
