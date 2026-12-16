#pragma once
/*
 * GQA/MHA varlen (THD packed) attention forward kernel (pure CUDA, zero Torch headers).
 *
 * Composes shared attention primitives in the same flat style as mla_prefill.cuh:
 *   - KernelTraits & AttentionMma (mma.cuh)
 *   - AttentionAccumulator<SumReduction::Deferred> / finish_sum (arith/softmax.cuh)
 *   - VisibleKeys, segment_for_tile, load_swizzled_tile, store_output_rows,
 *     ASTRAI_BOOL_SWITCH (common.cuh)
 *   - PackGQA M-axis folding + wave-balanced causal grid order (only 2 kernels per (D, T)).
 */

#include <cfloat>
#include <cstdint>

#include <api/native/attention.h>
#include <arith/softmax.cuh>
#include <datatype/element.cuh>
#include <kernel/attention/common.cuh>
#include <kernel/attention/mma.cuh>
#include <memory/pipeline.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace varlen_detail {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kBM = kWarps * 16; // 64 packed (tok, gqa_head) rows per CTA
constexpr int kStages = 2;

template <int HeadDim, bool IsCausal> constexpr int varlen_bc() {
    if constexpr (HeadDim == 256) return 16;
    if constexpr (IsCausal && HeadDim <= 64) return 64;
    return 32;
}

template <typename T, int HeadDim, int BC, bool IsCausal>
__global__ void varlen_fwd_kernel(const AttentionParams p) {
    using Traits = KernelTraits<HeadDim, BC, kWarps, kStages, T>;
    using Mma = AttentionMma<Traits>;
    using Layout = typename Traits::FragmentLayout;

    const int group = p.q_head / p.kv_head;
    const int q_blocks = static_cast<int>(static_cast<int64_t>(p.q_len) * group / kBM) + p.batch;
    const bool wave_y = IsCausal && q_blocks <= 65535;

    const int kv_head = wave_y ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int raw_q = wave_y ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int q_dim = wave_y ? static_cast<int>(gridDim.y) : static_cast<int>(gridDim.x);
    const int q_block = IsCausal ? (q_dim - 1 - raw_q) : raw_q;

    const int batch = segment_for_tile(p.cu_seqlens_q, p.batch, group, kBM, q_block);
    const int q_start = p.cu_seqlens_q[batch];
    const int q_len = p.cu_seqlens_q[batch + 1] - q_start;
    const int first_tile =
        static_cast<int>(static_cast<int64_t>(q_start) * group / kBM) + batch;
    const int packed0 = (q_block - first_tile) * kBM;
    if (packed0 >= group * q_len) return;

    const int k_start = p.cu_seqlens_k[batch];
    const int kv_len = p.cu_seqlens_k[batch + 1] - k_start;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_begin = packed0 + warp * Traits::BR;

    const VisibleKeys<IsCausal> keys{kv_len, q_len};
    int q_off[2], row_end[2];
    bool q_valid[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int packed = warp_begin + Layout::row(lane, r);
        const int token = packed / group;
        const int head = kv_head * group + (packed - token * group);
        q_valid[r] = token < q_len;
        q_off[r] = q_valid[r] ? ((q_start + token) * p.q_l_stride + head * p.q_h_stride) : 0;
        row_end[r] = q_valid[r] ? keys.count(token) : 0;
    }

    const int full_tiles = keys.count(packed0 / group) / BC;
    const int warp_end = keys.count((warp_begin + Traits::BR - 1) / group);
    const int block_end = keys.count((packed0 + kBM - 1) / group);
    const int tiles = (block_end + BC - 1) / BC;

    AttentionAccumulator<Traits> accum;
    if (tiles > 0) {
        typename Traits::QueryFragment query;
        Mma::load_query(p.q_ptr, q_off, q_valid, lane, query);

        __shared__ alignas(16) T sK[kStages * BC * HeadDim];
        __shared__ alignas(16) T sV[kStages * BC * HeadDim];

        const T* k_base = static_cast<const T*>(p.k_ptr) +
                          static_cast<int64_t>(k_start) * p.kv_l_stride +
                          static_cast<int64_t>(kv_head) * p.kv_h_stride;
        const T* v_base = static_cast<const T*>(p.v_ptr) +
                          static_cast<int64_t>(k_start) * p.kv_l_stride +
                          static_cast<int64_t>(kv_head) * p.kv_h_stride;
        const float scale_log2 = p.scale * LOG2E;

        auto issue_load = [&](int ti, int buf) {
            load_swizzled_tile<T, BC, HeadDim, kThreads, true>(sK + buf * BC * HeadDim, k_base,
                                                               p.kv_l_stride, ti * BC, kv_len);
            load_swizzled_tile<T, BC, HeadDim, kThreads, true>(sV + buf * BC * HeadDim, v_base,
                                                               p.kv_l_stride, ti * BC, kv_len);
            astrai::cp_async_commit_group();
        };

        issue_load(0, 0);
        for (int ti = 0; ti < tiles; ++ti) {
            const int buf = ti & 1;
            astrai::cp_async_wait_group<0>();
            __syncthreads();
            if (ti + 1 < tiles) issue_load(ti + 1, (ti + 1) & 1);

            const int kv0 = ti * BC;
            if (!IsCausal || kv0 < warp_end) {
                typename Traits::ScoreFragment scores;
                Mma::scores(query, sK + buf * BC * HeadDim, lane, scores);
                if (ti >= full_tiles) {
                    const int col_pair = Layout::column(lane);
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
                Mma::values(scores, sV + buf * BC * HeadDim, lane, accum.output);
            }
        }
        accum.finish_sum();
    }

    // Recompute output coordinates after the main loop so q_off/q_valid aren't live across K/V
    // tiles, keeping D=128 within 168 regs (3 CTAs/SM) with zero register spills.
    int out_off[2];
    bool out_valid[2];
    const int wb = packed0 + (static_cast<int>(threadIdx.x) >> 5) * Traits::BR;
    const int qs = p.cu_seqlens_q[batch];
    const int ql = p.cu_seqlens_q[batch + 1] - qs;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int packed = wb + Layout::row(lane, r);
        const int token = packed / group;
        const int head = kv_head * group + (packed - token * group);
        out_valid[r] = token < ql;
        out_off[r] = out_valid[r] ? ((qs + token) * p.q_l_stride + head * p.q_h_stride) : 0;
    }
    store_output_rows<Traits, true>(p.o_ptr, out_off, out_valid, accum, 1.0f, lane);
}

template <int HeadDim, typename T>
inline void launch_varlen(const AttentionParams& p, cudaStream_t stream) {
    const int group = p.q_head / p.kv_head;
    const int q_blocks = static_cast<int>(static_cast<int64_t>(p.q_len) * group / kBM) + p.batch;
    ASTRAI_BOOL_SWITCH(p.is_causal, Causal, {
        constexpr int kBC = varlen_bc<HeadDim, Causal>();
        const dim3 grid = (Causal && q_blocks <= 65535)
                              ? dim3(static_cast<unsigned>(p.kv_head),
                                     static_cast<unsigned>(q_blocks), 1u)
                              : dim3(static_cast<unsigned>(q_blocks),
                                     static_cast<unsigned>(p.kv_head), 1u);
        varlen_fwd_kernel<T, HeadDim, kBC, Causal><<<grid, kThreads, 0, stream>>>(p);
    });
    ASTRAI_LAUNCH_CHECK();
}

} // namespace varlen_detail
} // namespace astrai::attention
