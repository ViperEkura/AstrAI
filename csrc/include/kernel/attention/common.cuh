#pragma once
/*
 * Shared CUDA device/host primitives for GQA and MLA attention kernels (pure CUDA, zero Torch).
 *
 * Centralizes shared tile swizzling, bottom-right causal visibility, generic->shared address
 * conversion, alignment predicates, power-of-two page-size shift, cached dynamic SMEM setup,
 * swizzled cp.async tile loading, and MLA varlen sequence-bound resolution.
 */

#include <atomic>
#include <cstdint>

#include <api/native/attention.h>
#include <datatype/element.cuh>
#include <memory/pipeline.cuh>
#include <mma/ldmatrix.cuh>
#include <mma/mma.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

#define ASTRAI_BOOL_SWITCH(condition, name, ...)                                                   \
    do {                                                                                           \
        if (condition) {                                                                           \
            constexpr bool name = true;                                                            \
            __VA_ARGS__;                                                                           \
        } else {                                                                                   \
            constexpr bool name = false;                                                           \
            __VA_ARGS__;                                                                           \
        }                                                                                          \
    } while (false)

namespace astrai::attention {

/* Block-local XOR swizzle shared by GQA and MLA tile producers and MMA consumers. */
template <int LeadingDim> struct SharedTileLayout {
    static_assert(LeadingDim >= 16 && (LeadingDim % 16 == 0),
                  "shared attention tiles require a multiple-of-16 leading dimension");
    static constexpr int kMask = (LeadingDim % 64 == 0) ? 7 : ((LeadingDim % 32 == 0) ? 3 : 1);
    static DEVICE_FORCEINLINE int column(int d, int row) {
        return (((d >> 3) ^ (row & kMask)) << 3) | (d & 7);
    }
};

/* Bottom-right causality aligns the last query with the last key. */
template <bool Causal> struct VisibleKeys {
    int kv_len, q_len;
    DEVICE_FORCEINLINE int count(int token) const {
        if constexpr (Causal) {
            const int later_queries = max(0, q_len - 1 - token);
            return max(0, kv_len - later_queries);
        }
        return kv_len;
    }
};

DEVICE_FORCEINLINE unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

HOST_DEVICE_FORCEINLINE bool ptr_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline bool strided_aligned_16(const void* ptr, int64_t s0, int64_t s1) {
    return ptr_aligned_16(ptr) && ((s0 & 7) == 0) && ((s1 & 7) == 0);
}

inline int page_size_shift(int page_size) {
    if (page_size <= 0 || (page_size & (page_size - 1)) != 0) {
        return -1;
    }
    int shift = 0;
    while ((1 << shift) < page_size) {
        ++shift;
    }
    return shift;
}

template <auto KernelFn> inline void ensure_dynamic_smem(size_t smem_bytes) {
    if (smem_bytes <= 48u * 1024u) {
        return;
    }
    int dev = 0;
    ASTRAI_CUDA_CHECK(cudaGetDevice(&dev));
    constexpr int kMaxDevs = 64;
    static std::atomic<size_t> configured[kMaxDevs] = {};
    if (dev >= 0 && dev < kMaxDevs) {
        const size_t prev = configured[dev].load(std::memory_order_relaxed);
        if (prev >= smem_bytes) {
            return;
        }
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem_bytes)));
        size_t expected = prev;
        while (expected < smem_bytes &&
               !configured[dev].compare_exchange_weak(expected, smem_bytes,
                                                      std::memory_order_relaxed)) {}
    } else {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem_bytes)));
    }
}

template <typename T> DEVICE_FORCEINLINE unsigned load_pair_raw(const T* ptr) {
    const auto* u16 = reinterpret_cast<const uint16_t*>(ptr);
    return static_cast<unsigned>(u16[0]) | (static_cast<unsigned>(u16[1]) << 16);
}

template <typename T>
DEVICE_FORCEINLINE unsigned load_pair_guarded(const T* row_ptr, int col, int limit) {
    if (col + 1 < limit) {
        return load_pair_raw(row_ptr + col);
    }
    const uint16_t lo = (col < limit) ? *reinterpret_cast<const uint16_t*>(row_ptr + col) : 0u;
    return static_cast<unsigned>(lo);
}

/* Load a [Rows, D] tile into swizzled shared memory via cp.async<16> or scalar fallback. */
template <typename T, int Rows, int D, int Threads, bool Aligned16>
DEVICE_FORCEINLINE void
load_swizzled_tile(T* dst, const T* base_ptr, int64_t tok_stride, int row0, int max_rows) {
    constexpr int kVec = 8; // 16 bytes for BF16/FP16
    constexpr int kTotal = Rows * D;
    const T zero_t = ElemTrait<T>::from_float(0.0f);
#pragma unroll
    for (int i = threadIdx.x * kVec; i < kTotal; i += Threads * kVec) {
        const int r = i / D;
        const int d = i - r * D;
        const int tok = row0 + r;
        const bool valid = tok < max_rows;
        const int off = r * D + SharedTileLayout<D>::column(d, r);
        const T* src = base_ptr + static_cast<int64_t>(valid ? tok : 0) * tok_stride + d;
        if constexpr (Aligned16) {
            astrai::cp_async<16>(&dst[off], src, valid);
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                dst[off + j] = valid ? src[j] : zero_t;
            }
        }
    }
}

template <typename T, bool Aligned16>
DEVICE_FORCEINLINE void store_pair(T* dst, float x, float y) {
    if constexpr (Aligned16) {
        astrai::store2<T>(dst, x, y);
    } else {
        dst[0] = ElemTrait<T>::from_float(x);
        dst[1] = ElemTrait<T>::from_float(y);
    }
}

/* C[16, SubN8*8] += sA[a_row_base:16, K] @ sB[b_row_base:SubN8*8, K]^T (swizzled SMEM). */
template <typename T, int LD, int K16, int SubN8>
DEVICE_FORCEINLINE void smem_mma_nt(
    float (&acc)[SubN8][4], const T* sA, int a_row_base, const T* sB, int b_row_base, int lane) {
    using Atom = MmaOp<T, T, typename MmaShapeFor<T>::type>;
    const int a_row = a_row_base + (lane & 15);
    const int b_lane_row = b_row_base + (lane & 7) + ((lane >> 4) << 3);
#pragma unroll
    for (int k = 0; k < K16; ++k) {
        unsigned a[4];
        const int a_col = k * 16 + ((lane >> 4) << 3);
        astrai::ldmatrix_x4_lane<false>(
            a, smem_u32(sA + a_row * LD + SharedTileLayout<LD>::column(a_col, a_row)));
        const int b_col = k * 16 + (lane & 8);
#pragma unroll
        for (int sub = 0; sub < SubN8; sub += 2) {
            unsigned b[4];
            const int b_row = b_lane_row + sub * 8;
            astrai::ldmatrix_x4_lane<false>(
                b, smem_u32(sB + b_row * LD + SharedTileLayout<LD>::column(b_col, b_row)));
            Atom::fma(acc[sub], a, b, acc[sub]);
            Atom::fma(acc[sub + 1], a, b + 2, acc[sub + 1]);
        }
    }
}

/* C[16, HalfN8*8] += op(sA)[a_row_base:16, K] @ sB[K, b_col_n0:HalfN8*8] (swizzled SMEM). */
template <typename T, int LDA, int LDB, int K16, int HalfN8, bool TransA>
DEVICE_FORCEINLINE void smem_mma_nn(
    float (&acc)[HalfN8][4], const T* sA, int a_row_base, const T* sB, int b_col_n0, int lane) {
    using Atom = MmaOp<T, T, typename MmaShapeFor<T>::type>;
#pragma unroll
    for (int kt = 0; kt < K16; ++kt) {
        unsigned a[4];
        if constexpr (!TransA) {
            const int a_row = a_row_base + (lane & 15);
            const int a_col = kt * 16 + ((lane >> 4) << 3);
            astrai::ldmatrix_x4_lane<false>(
                a, smem_u32(sA + a_row * LDA + SharedTileLayout<LDA>::column(a_col, a_row)));
        } else {
            const int a_row = kt * 16 + ((lane >> 4) << 3) + (lane & 7);
            const int a_col = a_row_base + ((lane & 8) ? 8 : 0);
            astrai::ldmatrix_x4_lane<true>(
                a, smem_u32(sA + a_row * LDA + SharedTileLayout<LDA>::column(a_col, a_row)));
        }
        const int b_row = kt * 16 + (lane & 15);
#pragma unroll
        for (int j = 0; j < HalfN8; j += 2) {
            unsigned b[4];
            const int b_col = (b_col_n0 + j + (lane >> 4)) * 8;
            astrai::ldmatrix_x4_lane<true>(
                b, smem_u32(sB + b_row * LDB + SharedTileLayout<LDB>::column(b_col, b_row)));
            Atom::fma(acc[j], a, b, acc[j]);
            Atom::fma(acc[j + 1], a, b + 2, acc[j + 1]);
        }
    }
}

DEVICE_FORCEINLINE void resolve_mla_seq_bounds(
    const MlaVarlenParams& p, int batch, int& q_start, int& q_len, int& k_start, int& kv_len) {
    if (p.is_varlen) {
        q_start = p.cu_seqlens_qo[batch];
        q_len = p.cu_seqlens_qo[batch + 1] - q_start;
        k_start = p.cu_seqlens_kv[batch];
        kv_len = p.cu_seqlens_kv[batch + 1] - k_start;
    } else {
        q_len = p.total_qo / p.batch;
        q_start = batch * q_len;
        kv_len = p.total_kv / p.batch;
        k_start = batch * kv_len;
    }
}

} // namespace astrai::attention
