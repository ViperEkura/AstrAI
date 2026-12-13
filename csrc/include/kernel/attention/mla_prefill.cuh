#pragma once
/*
 * Asymmetric-head-dim FlashMLA dense/varlen prefill forward kernel (pure CUDA, zero Torch).
 *
 * Composes AstrAI's shared attention primitives directly:
 *   - KernelTraits<HeadDimQK, kBN, kWarps, kStages, T, HeadDimVO> & AttentionMma (mma.cuh)
 *   - AttentionAccumulator<Traits>::update_softmax<SumReduction::Deferred> / finish_sum (softmax.cuh)
 *   - VisibleKeys<IsCausal>, load_swizzled_tile, store_pair, resolve_mla_seq_bounds,
 *     ASTRAI_BOOL_SWITCH (common.cuh)
 *   - PackGQA M-axis folding + wave-balanced causal grid order (heaviest Q tiles in Wave 1).
 */

#include <cfloat>
#include <cmath>
#include <cstdint>

#include <api/native/attention.h>
#include <api/native/dtype.h>
#include <arith/softmax.cuh>
#include <datatype/element.cuh>
#include <kernel/attention/common.cuh>
#include <kernel/attention/mma.cuh>
#include <memory/pipeline.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace mla_prefill_detail {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kBM = kWarps * 16; // 64 packed (tok, gqa_head) rows per CTA
constexpr int kStages = 2;

template <int HeadDimVO> constexpr int prefill_bn() { return (HeadDimVO <= 64) ? 64 : 32; }

template <typename T, int HeadDimQK, int HeadDimVO, bool IsCausal, bool Aligned16>
__global__ void mla_varlen_fwd_kernel(const MlaVarlenParams p, bool wave_y) {
    constexpr int kBN = prefill_bn<HeadDimVO>();
    using Traits = KernelTraits<HeadDimQK, kBN, kWarps, kStages, T, HeadDimVO>;
    using Mma = AttentionMma<Traits>;
    using Layout = typename Traits::FragmentLayout;

    const int batch =
        wave_y ? (static_cast<int>(blockIdx.x) / p.kv_head) : static_cast<int>(blockIdx.z);
    const int kv_head = wave_y ? (static_cast<int>(blockIdx.x) - batch * p.kv_head)
                               : static_cast<int>(blockIdx.y);
    const int raw_q = wave_y ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int q_dim = wave_y ? static_cast<int>(gridDim.y) : static_cast<int>(gridDim.x);
    const int q_tile = IsCausal ? (q_dim - 1 - raw_q) : raw_q;

    int q_start = 0, q_len = 0, k_start = 0, kv_len = 0;
    resolve_mla_seq_bounds(p, batch, q_start, q_len, k_start, kv_len);

    const int group = p.q_head / p.kv_head;
    const int total_packed = q_len * group;
    const int packed0 = q_tile * kBM;
    if (packed0 >= total_packed) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_pair = Layout::column(lane);
    const int warp_begin = packed0 + warp * Traits::BR;

    const VisibleKeys<IsCausal> keys{kv_len, q_len};
    int q_tok[2], q_h[2], row_end[2];
    bool q_valid[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int packed = warp_begin + Layout::row(lane, r);
        q_tok[r] = packed / group;
        q_h[r] = kv_head * group + (packed - q_tok[r] * group);
        q_valid[r] = q_tok[r] < q_len;
        row_end[r] = q_valid[r] ? keys.count(q_tok[r]) : 0;
    }

    const int full_tiles = keys.count(packed0 / group) / kBN;
    const int warp_kv_end =
        (warp_begin < total_packed) ? keys.count(min(q_len - 1, (warp_begin + 15) / group)) : 0;
    const int block_kv_end = keys.count(min(q_len - 1, (packed0 + kBM - 1) / group));
    const int num_tiles = (block_kv_end + kBN - 1) / kBN;

    AttentionAccumulator<Traits> accum;
    if (num_tiles > 0) {
        // 1) Load Q fragment directly into registers (held across the entire KV loop).
        typename Traits::QueryFragment q_frag;
        const T* q_base = static_cast<const T*>(p.q_ptr);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const T* row_ptr =
                q_valid[r] ? (q_base + static_cast<int64_t>(q_start + q_tok[r]) * p.q_t_stride +
                              static_cast<int64_t>(q_h[r]) * p.q_h_stride)
                           : nullptr;
#pragma unroll
            for (int k = 0; k < Traits::KD; ++k) {
                const int d = k * Traits::Atom::Shape::kK + col_pair;
                if (q_valid[r]) {
                    if constexpr (Aligned16) {
                        const auto* pair = reinterpret_cast<const unsigned*>(row_ptr + d);
                        q_frag[k][r] = pair[0];
                        q_frag[k][r + 2] = pair[4];
                    } else {
                        q_frag[k][r] = load_pair_raw(row_ptr + d);
                        q_frag[k][r + 2] = load_pair_raw(row_ptr + d + 8);
                    }
                } else {
                    q_frag[k][r] = q_frag[k][r + 2] = 0u;
                }
            }
        }

        // 2) Double-buffered swizzled KV pipeline using shared AttentionMma & AttentionAccumulator.
        __shared__ alignas(16) T sK[kStages * kBN * HeadDimQK];
        __shared__ alignas(16) T sV[kStages * kBN * HeadDimVO];

        const T* k_base = static_cast<const T*>(p.k_ptr) +
                          static_cast<int64_t>(k_start) * p.k_t_stride +
                          static_cast<int64_t>(kv_head) * p.k_h_stride;
        const T* v_base = static_cast<const T*>(p.v_ptr) +
                          static_cast<int64_t>(k_start) * p.v_t_stride +
                          static_cast<int64_t>(kv_head) * p.v_h_stride;
        const float scale_log2 = p.scale * LOG2E;

        auto issue_load = [&](int ti, int buf) {
            load_swizzled_tile<T, kBN, HeadDimQK, kThreads, Aligned16>(
                sK + buf * kBN * HeadDimQK, k_base, p.k_t_stride, ti * kBN, kv_len);
            load_swizzled_tile<T, kBN, HeadDimVO, kThreads, Aligned16>(
                sV + buf * kBN * HeadDimVO, v_base, p.v_t_stride, ti * kBN, kv_len);
            if constexpr (Aligned16) astrai::cp_async_commit_group();
        };

        issue_load(0, 0);
        for (int ti = 0; ti < num_tiles; ++ti) {
            const int buf = ti & 1;
            if constexpr (Aligned16) astrai::cp_async_wait_group<0>();
            __syncthreads();
            if (ti + 1 < num_tiles) issue_load(ti + 1, (ti + 1) & 1);

            const int kv0 = ti * kBN;
            if (!IsCausal || kv0 < warp_kv_end) {
                typename Traits::ScoreFragment scores;
                Mma::scores(q_frag, sK + buf * kBN * HeadDimQK, lane, scores);
                if (ti >= full_tiles) {
#pragma unroll
                    for (int n = 0; n < Traits::NC8; ++n) {
                        const int k0 = kv0 + n * Layout::kN + col_pair;
                        const int k1 = k0 + 1;
                        if (k0 >= row_end[0]) scores[n][0] = -FLT_MAX;
                        if (k1 >= row_end[0]) scores[n][1] = -FLT_MAX;
                        if (k0 >= row_end[1]) scores[n][2] = -FLT_MAX;
                        if (k1 >= row_end[1]) scores[n][3] = -FLT_MAX;
                    }
                }
                accum.template update_softmax<SumReduction::Deferred>(scores, scale_log2);
                Mma::values(scores, sV + buf * kBN * HeadDimVO, lane, accum.output);
            }
        }
        accum.finish_sum();
    }

    // 3) Unified vectorized O & natural-log LSE store (handles empty num_tiles == 0 automatically).
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!q_valid[r]) continue;
        const int g_tok = q_start + q_tok[r];
        T* o_row = static_cast<T*>(p.o_ptr) + static_cast<int64_t>(g_tok) * p.o_t_stride +
                   static_cast<int64_t>(q_h[r]) * p.o_h_stride;
        const float sum = accum.rows[r].l;
        const bool valid = sum > 1e-20f && accum.rows[r].m > -FLT_MAX;
        const float inv = valid ? (1.0f / sum) : 0.0f;
#pragma unroll
        for (int n = 0; n < Traits::DN8; ++n) {
            const int d = n * Layout::kN + col_pair;
            store_pair<T, Aligned16>(o_row + d, accum.output[n][2 * r] * inv,
                                     accum.output[n][2 * r + 1] * inv);
        }
        if (col_pair == 0) {
            p.lse_ptr[static_cast<int64_t>(q_h[r]) * p.total_qo + g_tok] =
                valid ? (accum.rows[r].m * p.scale + logf(sum)) : -INFINITY;
        }
    }
}

template <int HeadDimQK, int HeadDimVO, typename T>
inline void launch_fwd(const MlaVarlenParams& p, cudaStream_t stream) {
    if (p.max_seqlen_qo <= 0 || p.q_head <= 0 || p.kv_head <= 0 || p.batch <= 0) return;
    const int group = p.q_head / p.kv_head;
    const int64_t q_blocks = (static_cast<int64_t>(p.max_seqlen_qo) * group + kBM - 1) / kBM;
    if (q_blocks <= 0) return;

    const bool vec16 = strided_aligned_16(p.q_ptr, p.q_t_stride, p.q_h_stride) &&
                       strided_aligned_16(p.k_ptr, p.k_t_stride, p.k_h_stride) &&
                       strided_aligned_16(p.v_ptr, p.v_t_stride, p.v_h_stride) &&
                       strided_aligned_16(p.o_ptr, p.o_t_stride, p.o_h_stride);
    const bool wave_y = q_blocks <= 65535;
    const dim3 grid = wave_y ? dim3(static_cast<unsigned>(static_cast<int64_t>(p.batch) * p.kv_head),
                                    static_cast<unsigned>(q_blocks), 1u)
                             : dim3(static_cast<unsigned>(q_blocks), static_cast<unsigned>(p.kv_head),
                                    static_cast<unsigned>(p.batch));
    ASTRAI_BOOL_SWITCH(p.is_causal, Causal, {
        ASTRAI_BOOL_SWITCH(vec16, Aligned, {
            mla_varlen_fwd_kernel<T, HeadDimQK, HeadDimVO, Causal, Aligned>
                <<<grid, kThreads, 0, stream>>>(p, wave_y);
        });
    });
    ASTRAI_LAUNCH_CHECK();
}

} // namespace mla_prefill_detail
} // namespace astrai::attention
