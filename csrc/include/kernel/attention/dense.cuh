#pragma once
/*
 * GQA/MHA dense attention forward kernel (pure CUDA, zero Torch headers).
 *
 * Composes shared attention primitives in the same flat style as mla_prefill.cuh:
 *   - KernelTraits & AttentionMma (mma.cuh)
 *   - AttentionAccumulator (arith/softmax.cuh)
 *   - VisibleKeys, RowMask, load_swizzled_tile, store_output_rows, ASTRAI_BOOL_SWITCH (common.cuh)
 *   - PackGQA M-axis folding + wave-balanced causal grid order + optional FixedSplits invariance.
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
namespace dense_detail {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kBM = kWarps * 16; // 64 packed (tok, gqa_head) rows per CTA
constexpr int kStages = 2;

template <int HeadDim, bool IsCausal, bool FixedSplits> constexpr int dense_bc() {
    if constexpr (FixedSplits) return 16;
    if constexpr (HeadDim == 256) return 16;
    if constexpr (IsCausal && HeadDim <= 64) return 64;
    return 32;
}

template <typename T, int HeadDim, int BC, bool IsCausal, bool HasMask, bool FixedSplits>
__global__ void dense_fwd_kernel(const AttentionParams p) {
    using Traits = KernelTraits<HeadDim, BC, kWarps, kStages, T>;
    using Mma = AttentionMma<Traits>;
    using Layout = typename Traits::FragmentLayout;

    const int group = p.q_head / p.kv_head;
    const int q_blocks = (p.q_len * group + kBM - 1) / kBM;
    const bool wave_y = IsCausal && q_blocks <= 65535;

    int batch, kv_head, q_block;
    if (wave_y) {
        const int bk = static_cast<int>(blockIdx.x);
        batch = bk / p.kv_head;
        kv_head = bk - batch * p.kv_head;
        q_block = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
    } else {
        batch = static_cast<int>(blockIdx.z);
        kv_head = static_cast<int>(blockIdx.y);
        const int raw_q = static_cast<int>(blockIdx.x);
        q_block = IsCausal ? (static_cast<int>(gridDim.x) - 1 - raw_q) : raw_q;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int packed0 = q_block * kBM;
    const int warp_begin = packed0 + warp * Traits::BR;

    int q_head[2], q_tok[2], q_off[2];
    bool q_valid[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int packed = warp_begin + Layout::row(lane, r);
        const int token = packed / group;
        const int head = kv_head * group + (packed - token * group);
        q_tok[r] = token;
        q_head[r] = head;
        q_valid[r] = token < p.q_len;
        q_off[r] = q_valid[r]
                       ? (batch * p.q_b_stride + head * p.q_h_stride + token * p.q_l_stride)
                       : 0;
    }

    typename Traits::QueryFragment query;
    Mma::load_query(p.q_ptr, q_off, q_valid, lane, query);

    const VisibleKeys<IsCausal> keys{p.kv_len, p.q_len};
    const RowMask<Layout, HasMask> mask{p, batch, q_head, q_tok, q_valid, keys, lane};
    const int full_tiles = keys.count(packed0 / group) / BC;
    const int warp_end = keys.count((warp_begin + Traits::BR - 1) / group);
    const int block_end = keys.count((packed0 + kBM - 1) / group);
    const int tiles = (block_end + BC - 1) / BC;

    __shared__ alignas(16) T sK[kStages * BC * HeadDim];
    __shared__ alignas(16) T sV[kStages * BC * HeadDim];

    const T* k_base = static_cast<const T*>(p.k_ptr) +
                      static_cast<int64_t>(batch) * p.kv_b_stride +
                      static_cast<int64_t>(kv_head) * p.kv_h_stride;
    const T* v_base = static_cast<const T*>(p.v_ptr) +
                      static_cast<int64_t>(batch) * p.kv_b_stride +
                      static_cast<int64_t>(kv_head) * p.kv_h_stride;
    const float scale_log2 = p.scale * LOG2E;
    constexpr auto kReduction = FixedSplits ? SumReduction::PerTile : SumReduction::Deferred;

    auto issue_load = [&](int ti, int buf) {
        load_swizzled_tile<T, BC, HeadDim, kThreads, true>(sK + buf * BC * HeadDim, k_base,
                                                           p.kv_l_stride, ti * BC, p.kv_len);
        load_swizzled_tile<T, BC, HeadDim, kThreads, true>(sV + buf * BC * HeadDim, v_base,
                                                           p.kv_l_stride, ti * BC, p.kv_len);
        astrai::cp_async_commit_group();
    };

    auto run_tiles = [&](int begin, int end, AttentionAccumulator<Traits>& acc) {
        if (begin >= end) return;
        issue_load(begin, begin & 1);
        for (int ti = begin; ti < end; ++ti) {
            const int buf = ti & 1;
            astrai::cp_async_wait_group<0>();
            __syncthreads();
            if (ti + 1 < end) issue_load(ti + 1, (ti + 1) & 1);

            const int kv0 = ti * BC;
            if (!IsCausal || kv0 < warp_end) {
                typename Traits::ScoreFragment scores;
                Mma::scores(query, sK + buf * BC * HeadDim, lane, scores);
                if (HasMask || ti >= full_tiles) mask.apply(scores, kv0);
                acc.template update_softmax<kReduction>(scores, scale_log2);
                Mma::values(scores, sV + buf * BC * HeadDim, lane, acc.output);
            }
        }
    };

    AttentionAccumulator<Traits> accum;
    if constexpr (FixedSplits) {
        const int split_tiles = p.kv_split_size / BC;
        if (tiles > split_tiles) {
            for (int begin = 0; begin < tiles; begin += split_tiles) {
                if (begin) __syncthreads();
                AttentionAccumulator<Traits> partial;
                run_tiles(begin, min(begin + split_tiles, tiles), partial);
                accum.merge(partial, scale_log2);
            }
        } else {
            run_tiles(0, tiles, accum);
        }
    } else {
        run_tiles(0, tiles, accum);
        accum.finish_sum();
    }

    store_output_rows<Traits, true>(p.o_ptr, q_off, q_valid, accum, 1.0f, lane);
}

template <int HeadDim, typename T>
inline void launch_dense(const AttentionParams& p, cudaStream_t stream) {
    const int group = p.q_head / p.kv_head;
    const int q_blocks = (p.q_len * group + kBM - 1) / kBM;
    ASTRAI_BOOL_SWITCH(p.is_causal, Causal, {
        const dim3 grid = (Causal && q_blocks <= 65535)
                              ? dim3(static_cast<unsigned>(static_cast<int64_t>(p.batch) * p.kv_head),
                                     static_cast<unsigned>(q_blocks), 1u)
                              : dim3(static_cast<unsigned>(q_blocks),
                                     static_cast<unsigned>(p.kv_head),
                                     static_cast<unsigned>(p.batch));
        ASTRAI_BOOL_SWITCH(p.kv_split_size != 0, FixedSplits, {
            constexpr int kBC = dense_bc<HeadDim, Causal, FixedSplits>();
            ASTRAI_BOOL_SWITCH(p.mask != nullptr, HasMask, {
                dense_fwd_kernel<T, HeadDim, kBC, Causal, HasMask, FixedSplits>
                    <<<grid, kThreads, 0, stream>>>(p);
            });
        });
    });
    ASTRAI_LAUNCH_CHECK();
}

} // namespace dense_detail
} // namespace astrai::attention
