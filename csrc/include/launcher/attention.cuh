#pragma once

#include <algorithm>
#include <climits>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <api/native/attention.h>
#include <api/native/attention_launch.h>
#include <kernel/attention/epilogue.cuh>
#include <kernel/attention/kernel.cuh>
#include <kernel/attention/layout_policies.cuh>
#include <kernel/attention/mainloop.cuh>
#include <utils/device.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {

template <typename Fn> inline auto with_head_dim(int head_dim, Fn&& fn) {
    switch (head_dim) {
    case 32:
        return fn(std::integral_constant<int, 32>{});
    case 64:
        return fn(std::integral_constant<int, 64>{});
    case 128:
        return fn(std::integral_constant<int, 128>{});
    case 256:
        return fn(std::integral_constant<int, 256>{});
    }
    throw std::runtime_error("ASTRAI: attention: head_dim " + std::to_string(head_dim) +
                             " has no kernel instantiation (instantiated: 32 64 128 256)");
}

inline void configure_kv_splits(AttentionParams& p, int work_per_request) {
    const int sms = astrai::device_facts().sms;
    p.waves_per_split = float(work_per_request) / (2 * sms);
    const int block_n = p.head_dim <= 64 ? 256 : (p.head_dim <= 128 ? 128 : 64);
    p.num_splits = p.waves_per_split >= 0.8f || p.kv_len == 0
                       ? 1
                       : std::min(MAX_SPLITS, 1 + (p.kv_len - 1) / block_n);
}

#define ASTRAI_ATTN_BOOL_SWITCH(condition, name, ...)                                              \
    do {                                                                                           \
        if (condition) {                                                                           \
            constexpr bool name = true;                                                            \
            __VA_ARGS__;                                                                           \
        } else {                                                                                   \
            constexpr bool name = false;                                                           \
            __VA_ARGS__;                                                                           \
        }                                                                                          \
    } while (false)

template <typename QSchedule, typename KV, int D>
inline void launch_attention_split_q_dim(AttentionParams& p, cudaStream_t stream) {
    ASTRAI_ATTN_BOOL_SWITCH(p.is_causal, Causal, {
        ASTRAI_ATTN_BOOL_SWITCH(p.kv_split_size != 0, FixedSplits, {
            constexpr int BC = FixedSplits ? 16 : (D == 256 ? 16 : (Causal && D <= 64 ? 64 : 32));
            using Traits = KernelTraits<D, BC, 4, 2, typename KV::Elem>;
            using Output = OutputEpilogue<Traits, true>;
            auto kernel =
                p.mask
                    ? &attention_kernel<
                          PrefillMainloop<Traits, QSchedule, KV, Causal, true, FixedSplits>, Output>
                    : &attention_kernel<
                          PrefillMainloop<Traits, QSchedule, KV, Causal, false, FixedSplits>,
                          Output>;
            constexpr int rows = Traits::BR * 4;
            const int q_blocks = QSchedule::packed_grid_x(p, rows, rows);
            const int grid_batch = QSchedule::host_grid_batch(p);
            const dim3 grid =
                (Causal && q_blocks <= 65535)
                    ? dim3(static_cast<unsigned>(int64_t(grid_batch) * p.kv_head),
                           static_cast<unsigned>(q_blocks), 1u)
                    : dim3(static_cast<unsigned>(q_blocks), static_cast<unsigned>(p.kv_head),
                           static_cast<unsigned>(grid_batch));
            kernel<<<grid, Traits::NUM_THREADS, 0, stream>>>(p);
            ASTRAI_LAUNCH_CHECK();
        });
    });
}

template <typename KV, int D, typename Allocate>
inline void
launch_attention_split_kv_dim(AttentionParams& p, cudaStream_t stream, Allocate& allocate) {
    using Traits = KernelTraits<D, 16, 1, 2, typename KV::Elem>;
    using Epilogue = SplitOrDirectEpilogue<Traits, false, false>;
    ASTRAI_ATTN_BOOL_SWITCH(p.mask != nullptr, Mask, {
        ASTRAI_ATTN_BOOL_SWITCH(p.kv_split_size != 0, FixedSplits, {
            const int passes = (p.q_head / p.kv_head + Traits::BR - 1) / Traits::BR;
            const int blocks = p.kv_head * passes;
            const int length = KV::host_kv_len(p);
            if constexpr (FixedSplits) {
                p.num_splits = length > 0 ? (length - 1) / p.kv_split_size + 1 : 1;
            } else {
                configure_kv_splits(p, blocks);
            }
            const bool direct = p.num_splits == 1 && (FixedSplits || D <= 128);
            auto workspace = allocate(direct);
            (void)workspace;
            if (direct) p.o_part = nullptr;
            const bool flat_z = int64_t(p.batch) * p.kv_head <= 65535;
            const dim3 grid(flat_z ? blocks / p.kv_head : blocks, p.num_splits,
                            flat_z ? p.batch * p.kv_head : p.batch);
            attention_kernel<DecodeMainloop<Traits, KV, Mask, FixedSplits>, Epilogue>
                <<<grid, Traits::NUM_THREADS, 0, stream>>>(p);
            ASTRAI_LAUNCH_CHECK();
            if (!direct) {
                split_kv_combine<KV, D, FixedSplits><<<p.batch * p.q_head, D, 0, stream>>>(p);
                ASTRAI_LAUNCH_CHECK();
            }
        });
    });
}

template <typename T, int D, typename Allocate>
inline void launch_multiquery_kv_dim(AttentionParams& p, cudaStream_t stream, Allocate& allocate) {
    constexpr int rows = 64;
    const int q_tiles = 1 + (p.q_len - 1) / rows;
    configure_kv_splits(p, q_tiles * p.q_head);
    if (p.waves_per_split >= 0.8f)
        return launch_attention_split_q_dim<DenseQSchedule, PagedKV<T>, D>(p, stream);
    const bool direct = p.num_splits == 1;
    auto workspace = allocate(direct);
    (void)workspace;
    if (direct) p.o_part = nullptr;
    using KV = PagedKV<T>;
    const bool flat_z = int64_t(p.batch) * p.q_head <= 65535;
    const dim3 grid(flat_z ? q_tiles : q_tiles * p.q_head, p.num_splits,
                    flat_z ? p.batch * p.q_head : p.batch);
    using Traits = KernelTraits<D, D == 256 ? 16 : 32, 4, 2, T>;
    using Epilogue = SplitOrDirectEpilogue<Traits, true, true>;
    static_assert(Traits::BR * Traits::WARPS == rows);
    ASTRAI_ATTN_BOOL_SWITCH(p.is_causal, Causal, {
        ASTRAI_ATTN_BOOL_SWITCH(p.mask != nullptr, Mask, {
            using Loop = PrefillMainloop<Traits, DenseQSchedule, KV, Causal, Mask, false, true>;
            attention_kernel<Loop, Epilogue><<<grid, Traits::NUM_THREADS, 0, stream>>>(p);
        });
    });
    ASTRAI_LAUNCH_CHECK();
    if (!direct) {
        split_kv_combine<KV, D, false, true><<<p.batch * p.q_len * p.q_head, D, 0, stream>>>(p);
        ASTRAI_LAUNCH_CHECK();
    }
}

#undef ASTRAI_ATTN_BOOL_SWITCH

template <typename QSchedule, typename KV>
inline void launch_attention_split_q(AttentionParams& p, cudaStream_t stream) {
    with_head_dim(p.head_dim, [&](auto dim) {
        launch_attention_split_q_dim<QSchedule, KV, decltype(dim)::value>(p, stream);
    });
}

template <typename KV, typename Allocate>
inline void launch_attention_split_kv(AttentionParams& p, cudaStream_t stream, Allocate& allocate) {
    with_head_dim(p.head_dim, [&](auto dim) {
        launch_attention_split_kv_dim<KV, decltype(dim)::value>(p, stream, allocate);
    });
}

template <typename T, typename Allocate>
inline void launch_multiquery_kv(AttentionParams& p, cudaStream_t stream, Allocate& allocate) {
    with_head_dim(p.head_dim, [&](auto dim) {
        launch_multiquery_kv_dim<T, decltype(dim)::value>(p, stream, allocate);
    });
}

template <typename T> inline void launch_attention(AttentionParams& p, cudaStream_t stream) {
    launch_attention_split_q<DenseQSchedule, ContigKV<T>>(p, stream);
}

template <typename T> inline void launch_attention_varlen(AttentionParams& p, cudaStream_t stream) {
    launch_attention_split_q<VarlenQSchedule, VarlenKV<T>>(p, stream);
}

template <typename T, typename Allocate>
inline void
launch_attention_with_kvcache(AttentionParams& p, cudaStream_t stream, Allocate allocate) {
    if (!p.cu_seqlens_q && p.q_len == 1)
        return launch_attention_split_kv<PagedKV<T>>(p, stream, allocate);

    const dim3 append_grid(p.q_len, p.cu_seqlens_q ? 1 : p.batch);
    append_kv<T, false><<<append_grid, 128, 0, stream>>>(p);
    ASTRAI_LAUNCH_CHECK();
    if (p.cu_seqlens_q) return launch_attention_split_q<VarlenQSchedule, PagedKV<T>>(p, stream);
    if (p.kv_split_size || int64_t(p.batch) * p.q_len * p.q_head > INT_MAX)
        return launch_attention_split_q<DenseQSchedule, PagedKV<T>>(p, stream);
    launch_multiquery_kv<T>(p, stream, allocate);
}

template <typename T, typename Allocate>
inline void
launch_attention_with_kvcache_fp8(AttentionParams& p, cudaStream_t stream, Allocate allocate) {
    const dim3 append_grid(p.q_len, p.cu_seqlens_q ? 1 : p.batch);
    append_kv<T, true><<<append_grid, 128, 0, stream>>>(p);
    ASTRAI_LAUNCH_CHECK();
    if (!p.cu_seqlens_q && p.q_len == 1)
        return launch_attention_split_kv<PagedKVFp8<T>>(p, stream, allocate);
    if (p.cu_seqlens_q) return launch_attention_split_q<VarlenQSchedule, PagedKVFp8<T>>(p, stream);
    return launch_attention_split_q<DenseQSchedule, PagedKVFp8<T>>(p, stream);
}

/* Per-head_dim explicit instantiation body used by csrc/attention/instantiations/d*.cu. */
template <int D, typename T>
inline void launch_kvcache_body_dim(AttentionParams& p,
                                    bool fp8_cache,
                                    cudaStream_t stream,
                                    SplitAllocHook alloc) {
    auto allocate = [alloc](bool direct) -> int {
        alloc.allocate(alloc.ctx, direct);
        return 0;
    };
    if (fp8_cache) {
        if (!p.cu_seqlens_q && p.q_len == 1)
            return launch_attention_split_kv_dim<PagedKVFp8<T>, D>(p, stream, allocate);
        if (p.cu_seqlens_q)
            return launch_attention_split_q_dim<VarlenQSchedule, PagedKVFp8<T>, D>(p, stream);
        return launch_attention_split_q_dim<DenseQSchedule, PagedKVFp8<T>, D>(p, stream);
    }
    if (!p.cu_seqlens_q && p.q_len == 1)
        return launch_attention_split_kv_dim<PagedKV<T>, D>(p, stream, allocate);
    if (p.cu_seqlens_q)
        return launch_attention_split_q_dim<VarlenQSchedule, PagedKV<T>, D>(p, stream);
    if (p.kv_split_size || int64_t(p.batch) * p.q_len * p.q_head > INT_MAX)
        return launch_attention_split_q_dim<DenseQSchedule, PagedKV<T>, D>(p, stream);
    launch_multiquery_kv_dim<T, D>(p, stream, allocate);
}

#define ASTRAI_ATTENTION_INSTANTIATE(HDIM, DTYPE_ENUM, ELEM_T)                                     \
    template <>                                                                                    \
    void launch_attention_dense_inst<HDIM, DTYPE_ENUM>(AttentionParams & p, cudaStream_t stream) { \
        launch_attention_split_q_dim<DenseQSchedule, ContigKV<ELEM_T>, HDIM>(p, stream);           \
    }                                                                                              \
    template <>                                                                                    \
    void launch_attention_varlen_inst<HDIM, DTYPE_ENUM>(AttentionParams & p,                       \
                                                        cudaStream_t stream) {                     \
        launch_attention_split_q_dim<VarlenQSchedule, VarlenKV<ELEM_T>, HDIM>(p, stream);          \
    }                                                                                              \
    template <>                                                                                    \
    void launch_attention_kvcache_inst<HDIM, DTYPE_ENUM>(                                          \
        AttentionParams & p, bool fp8_cache, cudaStream_t stream, SplitAllocHook alloc) {          \
        launch_kvcache_body_dim<HDIM, ELEM_T>(p, fp8_cache, stream, alloc);                        \
    }

} // namespace astrai::attention
