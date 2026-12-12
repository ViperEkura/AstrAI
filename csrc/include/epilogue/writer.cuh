#pragma once
/*
 * Collective epilogue: fused dequant scales + bias, swizzled smem output staging
 * in the reclaimed operand rings, coalesced 16B copy-out, and Split-K FP32 store.
 */

#include <api/native/gemm.h>
#include <datatype/element.cuh>
#include <policy/gemm.cuh>
#include <utils/define.cuh>
#include <utils/swizzle.cuh>
#include <utils/tensor.cuh>

namespace astrai {
namespace gemm {

template <typename Policy> struct GemmCollectiveEpilogue {
    using Traits = typename Policy::Traits;
    using OutT = typename Policy::OutT;
    using OE = ElemTrait<OutT>;
    using AccT = typename Traits::AccT;
    using AccTensor = typename Traits::AccTensor;
    static constexpr int kBlockM = Traits::kBlockM;
    static constexpr int kBlockN = Traits::kBlockN;
    static constexpr int kMt = Traits::kMt;
    static constexpr int kNt = Traits::kNt;
    static constexpr bool t_out = !std::is_same_v<typename Policy::LayoutTagOut, RowMajor>;

    static constexpr int kChunkElems = 16 / OE::kBytes;
    static constexpr int kChunkShift = log2_const<kChunkElems>::value;
    static constexpr int kRowElems = t_out ? kBlockM : kBlockN;
    static constexpr int kRowRows = t_out ? kBlockN : kBlockM;
    static constexpr int kRowChunks = kRowElems / kChunkElems;
    static constexpr int kRowBits = log2_const<kRowChunks>::value;
    using OutLayout =
        decltype(composition(Swizzle<kRowBits, kRowBits>{},
                             Layout<Shape<kRowRows, kRowChunks>, Stride<kRowChunks, 1>>{}));

    const Tensor<PtrEngine<OutT>, OutLayout> out_tile;
    const float output_scale;
    const float* const a_scale;
    const float* const b_scale;
    const __nv_bfloat16* const bias;
    const int64_t m, n, out_ld;
    const int warp_m, warp_n, group, thread_in_group;
    const int64_t block_m, block_n;

    __device__ GemmCollectiveEpilogue(
        char* smem, const GemmParams& p, int64_t block_m, int64_t block_n, int tid)
        : out_tile{reinterpret_cast<OutT*>(smem)},
          output_scale((p.a_scale && p.a_scale_m == 0 ? *p.a_scale : 1.0f) *
                       (p.b_scale && p.b_scale_n == 0 ? *p.b_scale : 1.0f)),
          a_scale(p.a_scale_m > 0 ? p.a_scale : nullptr),
          b_scale(p.b_scale_n > 0 ? p.b_scale : nullptr),
          bias(reinterpret_cast<const __nv_bfloat16*>(p.bias_ptr)), m(p.m), n(p.n),
          out_ld(p.out_ld), warp_m((tid >> 5) / Traits::kWarpsN),
          warp_n((tid >> 5) % Traits::kWarpsN), group((tid & 31) >> 2), thread_in_group(tid & 3),
          block_m(block_m), block_n(block_n) {}

    DEVICE_FORCEINLINE OutT* out_chunk(int r, int c) const { return out_tile(r, c << kChunkShift); }
    DEVICE_FORCEINLINE OutT* out_elem(int r, int v) const { return out_tile(r, v); }

    // Visit every (mt, nt) accumulator cell with pre-scaled FP32 values (optional bias).
    template <bool WithBias, typename Fn>
    DEVICE_FORCEINLINE void for_each_cell(AccTensor& acc, Fn&& fn) const {
        const int local_col0 = warp_n * Traits::kWarpN + thread_in_group * 2;
        const int64_t col0 = block_n * kBlockN;
        const int64_t row0 = block_m * kBlockM;
        float f_row0[kMt], f_row8[kMt];
        float b_row0[WithBias && t_out ? kMt : 1];
        float b_row8[WithBias && t_out ? kMt : 1];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            const int r0 = warp_m * Traits::kWarpM + group + mt * 16;
            const int64_t grow = row0 + r0;
            f_row0[mt] = t_out ? col_factor(grow, m) : row_factor(grow, m);
            f_row8[mt] = t_out ? col_factor(grow + 8, m) : row_factor(grow + 8, m);
            if constexpr (WithBias && t_out) {
                b_row0[mt] = bias_at(grow, m);
                b_row8[mt] = bias_at(grow + 8, m);
            }
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
            const int col = local_col0 + nt * 8;
            const int64_t gcol = col0 + col;
            const float f_col0 = output_scale * (t_out ? row_factor(gcol, n) : col_factor(gcol, n));
            const float f_col1 =
                output_scale * (t_out ? row_factor(gcol + 1, n) : col_factor(gcol + 1, n));
            const float b_col0 = (!t_out && WithBias) ? bias_at(gcol, n) : 0.0f;
            const float b_col1 = (!t_out && WithBias) ? bias_at(gcol + 1, n) : 0.0f;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                const int r0 = warp_m * Traits::kWarpM + group + mt * 16;
                const int64_t grow = row0 + r0;
                const auto& cell = *acc(mt, nt);
                float v0 = float(cell[0]) * (f_row0[mt] * f_col0);
                float v1 = float(cell[1]) * (f_row0[mt] * f_col1);
                float v2 = float(cell[2]) * (f_row8[mt] * f_col0);
                float v3 = float(cell[3]) * (f_row8[mt] * f_col1);
                if constexpr (WithBias) {
                    if constexpr (t_out) {
                        v0 += b_row0[mt];
                        v1 += b_row0[mt];
                        v2 += b_row8[mt];
                        v3 += b_row8[mt];
                    } else {
                        v0 += b_col0;
                        v1 += b_col1;
                        v2 += b_col0;
                        v3 += b_col1;
                    }
                }
                fn(r0, col, grow, gcol, v0, v1, v2, v3);
            }
        }
    }

    DEVICE_FORCEINLINE void stage(AccTensor& acc) const {
        for_each_cell<true>(
            acc, [&](int r0, int col, int64_t, int64_t, float v0, float v1, float v2, float v3) {
                if constexpr (!t_out) {
                    const int off = col & (kChunkElems - 1);
                    auto* out0 = out_chunk(r0, col >> kChunkShift) + off;
                    auto* out8 = out_chunk(r0 + 8, col >> kChunkShift) + off;
                    *reinterpret_cast<typename OE::Pair*>(out0) = OE::pack_pair(v0, v1);
                    *reinterpret_cast<typename OE::Pair*>(out8) = OE::pack_pair(v2, v3);
                } else {
                    *out_elem(col, r0) = OE::from_float(v0);
                    *out_elem(col + 1, r0) = OE::from_float(v1);
                    *out_elem(col, r0 + 8) = OE::from_float(v2);
                    *out_elem(col + 1, r0 + 8) = OE::from_float(v3);
                }
            });
    }

    DEVICE_FORCEINLINE void store(OutT* out) const {
        constexpr int kTotalChunks = kBlockM * (kBlockN / kChunkElems);
        const int64_t row0_global = block_m * kBlockM;
        const int64_t col0_global = block_n * kBlockN;
        const int64_t rows_total = t_out ? n : m;
        for (int idx = threadIdx.x; idx < kTotalChunks; idx += kCtaThreads) {
            const int r = idx / kRowChunks;
            const int c = idx % kRowChunks;
            const uint4 v = *reinterpret_cast<const uint4*>(out_chunk(r, c));
            const int64_t row = t_out ? col0_global + r : row0_global + r;
            const int64_t col = (t_out ? row0_global : col0_global) + int64_t(c) * kChunkElems;
            if (row >= rows_total) break;
            auto* dst = out + row * out_ld + col;
            if (col + kChunkElems <= out_ld && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
                *reinterpret_cast<uint4*>(dst) = v;
            } else {
                const OutT* elems = reinterpret_cast<const OutT*>(&v);
                for (int e = 0; e < kChunkElems && col + e < out_ld; ++e)
                    dst[e] = elems[e];
            }
        }
    }

    /* Direct FP32 partial store for Split-K (scales applied, bias deferred to reduce). */
    DEVICE_FORCEINLINE void write_split_k(AccTensor& acc, float* dst) const {
        for_each_cell<false>(
            acc, [&](int, int, int64_t grow, int64_t gcol, float v0, float v1, float v2, float v3) {
                if constexpr (!t_out) {
                    if (grow < m) {
                        if (gcol < n) dst[grow * n + gcol] = v0;
                        if (gcol + 1 < n) dst[grow * n + gcol + 1] = v1;
                    }
                    if (grow + 8 < m) {
                        if (gcol < n) dst[(grow + 8) * n + gcol] = v2;
                        if (gcol + 1 < n) dst[(grow + 8) * n + gcol + 1] = v3;
                    }
                } else {
                    if (grow < m) {
                        if (gcol < n) dst[gcol * m + grow] = v0;
                        if (gcol + 1 < n) dst[(gcol + 1) * m + grow] = v1;
                    }
                    if (grow + 8 < m) {
                        if (gcol < n) dst[gcol * m + grow + 8] = v2;
                        if (gcol + 1 < n) dst[(gcol + 1) * m + grow + 8] = v3;
                    }
                }
            });
    }

    DEVICE_FORCEINLINE void run(AccTensor& acc, OutT* out) {
        stage(acc);
        __syncthreads();
        store(out);
    }

  private:
    static constexpr int kCtaThreads = Traits::kCtaThreads;

    DEVICE_FORCEINLINE float bias_at(int64_t i, int64_t ext) const {
        return bias && i < ext ? __bfloat162float(bias[i]) : 0.0f;
    }
    DEVICE_FORCEINLINE float col_factor(int64_t i, int64_t ext) const {
        return b_scale && i < ext ? b_scale[i] : 1.0f;
    }
    DEVICE_FORCEINLINE float row_factor(int64_t i, int64_t ext) const {
        return a_scale && i < ext ? __ldcg(a_scale + i) : 1.0f;
    }
};

} // namespace gemm
} // namespace astrai
