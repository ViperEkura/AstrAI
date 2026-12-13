#pragma once
/*
 * Multi-batch dense paged FlashMLA decode kernel (pure CUDA, zero Torch headers).
 *
 * Design & shared-primitive reuse:
 *   - Named C++20 constexpr MlaDecodeConfig presets + single flat launch_decode<T, Cfg>
 *     replace deeply nested multi-parameter template dispatch.
 *   - Reuses AstrAI's shared attention primitives:
 *       * common.cuh        : VisibleKeys, smem_u32, ptr_aligned_16, page_size_shift,
 *                             ensure_dynamic_smem, load_pair_guarded.
 *       * arith/softmax.cuh : AttentionAccumulator<SumReduction::Deferred>, warp_split_weights.
 *   - Split-K QK^T + Split-V PV across Cfg.v_warps (1, 2, or 4): Q stays in warp registers
 *     (zero sQ SMEM, zero redundant QK^T FLOPs), partial scores reduce through lane-ordered
 *     float4 SMEM with per-Q-group bar.sync, and PV runs straight from register probabilities
 *     (zero sP SMEM).
 *   - Wave-efficient Split-KV up to MAX_SPLITS (128) + 1-warp vectorized combine.
 */

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include <api/native/attention.h>
#include <api/native/attention_launch.h>
#include <api/native/dtype.h>
#include <arith/softmax.cuh>
#include <datatype/element.cuh>
#include <kernel/attention/common.cuh>
#include <memory/pipeline.cuh>
#include <mma/ldmatrix.cuh>
#include <mma/mma.cuh>
#include <utils/define.cuh>
#include <utils/device.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace mla_decode_detail {

constexpr int kAppendThreads = 128;

/* Self-documenting compile-time tile recipe for mla_decode_kernel<T, Cfg>. */
template <int QWarps,
          int VWarps,
          int VTile,
          int BN,
          int Stages,
          int QChunks,
          bool AlignedOnly = false>
struct MlaDecodeCfg {
    static constexpr int kQWarps = QWarps;
    static constexpr int kVWarps = VWarps;
    static constexpr int kVTile = VTile;
    static constexpr int kBN = BN;
    static constexpr int kStages = Stages;
    static constexpr int kQChunks = QChunks;
    static constexpr bool kAlignedOnly = AlignedOnly;

    static constexpr int kBH = QWarps * 16;
    static constexpr int kWarps = QWarps * VWarps;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kWarpVCols = VTile / VWarps;
    static constexpr int kRegKBound = QChunks * VWarps * 16;
};

// Named tile recipes grouped by head_dim_v bucket.
using CfgV64_H16 = MlaDecodeCfg<1, 1, 64, 32, 2, 8>;
using CfgV64_H32 = MlaDecodeCfg<2, 1, 64, 32, 2, 8>;
using CfgV64_H64 = MlaDecodeCfg<4, 1, 64, 32, 2, 8>;
using CfgV64_Small = MlaDecodeCfg<1, 1, 64, 16, 2, 8>;

using CfgV128_H16 = MlaDecodeCfg<1, 1, 128, 32, 2, 12>;
using CfgV128_H32 = MlaDecodeCfg<2, 1, 128, 32, 2, 12>;
using CfgV128_H64 = MlaDecodeCfg<4, 1, 128, 32, 2, 12>;
using CfgV128_Small = MlaDecodeCfg<1, 1, 128, 16, 2, 12>;

using CfgV256_H16 = MlaDecodeCfg<1, 2, 256, 16, 2, 10>;
using CfgV256_H32 = MlaDecodeCfg<2, 2, 256, 16, 2, 10>;
using CfgV256_H64 = MlaDecodeCfg<4, 2, 256, 16, 2, 10>;

using CfgV512_H16 = MlaDecodeCfg<1, 4, 512, 16, 2, 9>;
using CfgV512_H32 = MlaDecodeCfg<2, 4, 512, 32, 2, 9>;
using CfgV512_H32S = MlaDecodeCfg<2, 4, 512, 16, 2, 9>;
using CfgV512_MTP = MlaDecodeCfg<4, 4, 512, 16, 3, 9, true>;

template <typename Cfg> inline size_t decode_smem_bytes(int ld, size_t elem_bytes) {
    const size_t kv_bytes = static_cast<size_t>(Cfg::kStages * Cfg::kBN * ld) * elem_bytes;
    const size_t ss_bytes =
        (Cfg::kVWarps > 1)
            ? static_cast<size_t>(Cfg::kQWarps * Cfg::kVWarps * (Cfg::kBN / 8) * 32) * sizeof(float4)
            : 0u;
    return kv_bytes + ss_bytes;
}

template <typename T> __global__ void mla_append_latent_kernel(const MlaDecodeParams p) {
    const int b = blockIdx.x;
    if (b >= p.batch) {
        return;
    }
    const int pos = p.cache_seqlens[b];
    if (pos < 0) {
        return;
    }
    const int logical_page = pos / p.page_size;
    const int slot = pos - logical_page * p.page_size;
    if (logical_page >= p.max_pages) {
        return;
    }
    const int phys_page = p.page_table[static_cast<int64_t>(b) * p.table_b_stride + logical_page];
    if (phys_page < 0 || phys_page >= p.num_pages) {
        return;
    }

    const T* src = static_cast<const T*>(p.new_k_ptr) + static_cast<int64_t>(b) * p.new_k_b_stride;
    T* dst = static_cast<T*>(const_cast<void*>(p.k_ptr)) +
             (static_cast<int64_t>(phys_page) * p.page_size + slot) * p.head_dim_k;

    const bool vec16 = ((p.head_dim_k & 7) == 0) && ptr_aligned_16(src) && ptr_aligned_16(dst);
    if (vec16) {
        const int vecs = p.head_dim_k >> 3;
        const auto* src4 = reinterpret_cast<const uint4*>(src);
        auto* dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = threadIdx.x; i < p.head_dim_k; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

/*
 * Stage [kBN, qk_dim] from paged KV cache into sKV[buf] with warp-coalesced 128-bit cp.async<16>
 * and full page-table bounds guards (unmapped/OOB rows zero-fill via cp.async predicate).
 */
template <typename T, int kBN, int kWarps, bool kAlignedOnly>
DEVICE_FORCEINLINE void load_paged_kv_tile(T* dst_buf,
                                           const T* cache_base,
                                           const int* pt_row,
                                           const MlaDecodeParams& p,
                                           int ld,
                                           int kv_base,
                                           int kv_valid,
                                           int page_shift,
                                           bool kv_vec16) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qk_dim = p.head_dim_k;
    const T zero_t = ElemTrait<T>::from_float(0.0f);
    for (int row = warp; row < kBN; row += kWarps) {
        T* dst_row = dst_buf + row * ld;
        const bool valid_row = row < kv_valid;
        const int tok = kv_base + row;
        const int logical_page =
            valid_row ? ((page_shift >= 0) ? (tok >> page_shift) : (tok / p.page_size)) : -1;
        const int slot = valid_row ? ((page_shift >= 0) ? (tok & (p.page_size - 1))
                                                        : (tok - logical_page * p.page_size))
                                   : 0;
        const int phys_page =
            (logical_page >= 0 && logical_page < p.max_pages) ? pt_row[logical_page] : -1;
        const bool load_ok = valid_row && (phys_page >= 0 && phys_page < p.num_pages);
        const T* src_row =
            load_ok ? (cache_base + (static_cast<int64_t>(phys_page) * p.page_size + slot) * qk_dim)
                    : cache_base;
        if constexpr (kAlignedOnly) {
            for (int c = lane * 8; c < qk_dim; c += 256) {
                astrai::cp_async<16>(dst_row + c, src_row + c, load_ok);
            }
        } else if (kv_vec16) {
            for (int c = lane * 8; c < qk_dim; c += 256) {
                astrai::cp_async<16>(dst_row + c, src_row + c, load_ok);
            }
        } else if (load_ok) {
            for (int c = lane; c < qk_dim; c += 32) {
                dst_row[c] = src_row[c];
            }
        } else {
            for (int c = lane; c < qk_dim; c += 32) {
                dst_row[c] = zero_t;
            }
        }
    }
    if constexpr (kAlignedOnly) {
        astrai::cp_async_commit_group();
    } else if (kv_vec16) {
        astrai::cp_async_commit_group();
    }
}

template <int kNC8, int kDN8> struct DecodeAccTraits {
    static constexpr int NC8 = kNC8;
    static constexpr int DN8 = kDN8;
    using ScoreFragment = float[NC8][4];
    using OutputFragment = float[DN8][4];
};

template <typename T, typename Cfg>
__global__ void __launch_bounds__(Cfg::kThreads, 1) mla_decode_kernel(
    const MlaDecodeParams p, int m_groups, int ld, int page_shift, bool kv_vec16) {
    using Atom = MmaOp<T, T, typename MmaShapeFor<T>::type>;
    using Layout = typename Atom::Layout;
    static_assert(Cfg::kVTile % (Cfg::kVWarps * 16) == 0,
                  "v_tile must divide evenly in N16 pairs");
    static_assert(Cfg::kBN % 16 == 0, "bn must be a multiple of 16");
    static_assert(Cfg::kStages == 2 || Cfg::kStages == 3, "stages must be 2 or 3");

    constexpr int kBH = Cfg::kBH;
    constexpr int kWarps = Cfg::kWarps;
    constexpr int kThreads = Cfg::kThreads;
    constexpr int kWarpVCols = Cfg::kWarpVCols;
    constexpr int kWarpN8 = kWarpVCols / 8;
    constexpr int kBN = Cfg::kBN;
    constexpr int kBN8 = kBN / 8;
    constexpr int kBN16 = kBN / 16;
    constexpr int kStages = Cfg::kStages;
    constexpr int kQChunks = Cfg::kQChunks;
    constexpr int kVWarps = Cfg::kVWarps;
    constexpr int kRegKBound = Cfg::kRegKBound;
    using AccTraits = DecodeAccTraits<kBN8, kWarpN8>;

    const int b = static_cast<int>(blockIdx.x) / m_groups;
    const int mg = static_cast<int>(blockIdx.x) - b * m_groups;
    const int split = static_cast<int>(blockIdx.y);
    const int vt = static_cast<int>(blockIdx.z);

    const int m_start = mg * kBH;
    const int m_count = min(kBH, p.s_q * p.q_head - m_start);
    const int v_col_start = vt * Cfg::kVTile;

    const int seq_len = max(0, p.cache_seqlens[b] + (p.new_k_ptr != nullptr ? 1 : 0));
    const int last_q_pos = (m_start + m_count - 1) / p.q_head;
    const int cta_total_len =
        p.is_causal ? VisibleKeys<true>{seq_len, p.s_q}.count(last_q_pos) : seq_len;

    const int tokens_per_split =
        p.num_splits > 1
            ? ((((seq_len + p.num_splits - 1) / p.num_splits) + kBN - 1) & ~(kBN - 1))
            : seq_len;
    const int kv_start = split * tokens_per_split;
    const int kv_end = min(cta_total_len, kv_start + tokens_per_split);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_q = warp / kVWarps;
    const int warp_v = warp - warp_q * kVWarps;

    if (kv_start >= kv_end) {
        if (p.num_splits > 1) {
            if (vt == 0 && tid < m_count) {
                const int m = m_start + tid;
                const int q_pos = m / p.q_head;
                const int h = m - q_pos * p.q_head;
                const int bs_idx = b * p.s_q + q_pos;
                const int64_t slot =
                    (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.num_splits + split;
                p.ml_part[slot * 2] = -FLT_MAX;
                p.ml_part[slot * 2 + 1] = 0.0f;
            }
        } else {
            const int v_cols = min(Cfg::kVTile, p.head_dim_v - v_col_start);
            const T zero_t = ElemTrait<T>::from_float(0.0f);
            for (int idx = tid; idx < m_count * v_cols; idx += kThreads) {
                const int r = idx / v_cols;
                const int c = idx - r * v_cols;
                const int m = m_start + r;
                const int q_pos = m / p.q_head;
                const int h = m - q_pos * p.q_head;
                const int bs_idx = b * p.s_q + q_pos;
                static_cast<T*>(
                    p.o_ptr)[(static_cast<int64_t>(bs_idx) * p.q_head + h) * p.head_dim_v +
                             v_col_start + c] = zero_t;
            }
            if (vt == 0 && tid < m_count) {
                const int m = m_start + tid;
                const int q_pos = m / p.q_head;
                const int h = m - q_pos * p.q_head;
                p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + q_pos] = -INFINITY;
            }
        }
        return;
    }

    // 1) Load this warp's strided D_qk slice of Q into registers once (zero sQ SMEM).
    int row_eff_end[2];
    unsigned q_frag[kQChunks][4];
    {
        const int col_pair = Layout::column(lane);
        const int qk_dim = p.head_dim_k;
        const int qk_k16 = (qk_dim + 15) & ~15;
        const T* q_batch_ptr =
            static_cast<const T*>(p.q_ptr) + static_cast<int64_t>(b) * p.q_b_stride;
        const T* q_row_ptr[2] = {nullptr, nullptr};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int local_r = warp_q * 16 + Layout::row(lane, r);
            if (local_r < m_count) {
                const int m = m_start + local_r;
                const int qp = m / p.q_head;
                const int h = m - qp * p.q_head;
                const int vis = p.is_causal ? VisibleKeys<true>{seq_len, p.s_q}.count(qp) : seq_len;
                row_eff_end[r] = min(kv_end, vis);
                q_row_ptr[r] = q_batch_ptr + static_cast<int64_t>(qp) * p.q_s_stride +
                               static_cast<int64_t>(h) * p.q_h_stride;
            } else {
                row_eff_end[r] = 0;
            }
        }
#pragma unroll
        for (int idx = 0; idx < kQChunks; ++idx) {
            const int k_off = (idx * kVWarps + warp_v) * 16;
            if (k_off < qk_k16) {
                q_frag[idx][0] =
                    q_row_ptr[0] ? load_pair_guarded(q_row_ptr[0], k_off + col_pair, qk_dim) : 0u;
                q_frag[idx][2] =
                    q_row_ptr[0] ? load_pair_guarded(q_row_ptr[0], k_off + col_pair + 8, qk_dim)
                                 : 0u;
                q_frag[idx][1] =
                    q_row_ptr[1] ? load_pair_guarded(q_row_ptr[1], k_off + col_pair, qk_dim) : 0u;
                q_frag[idx][3] =
                    q_row_ptr[1] ? load_pair_guarded(q_row_ptr[1], k_off + col_pair + 8, qk_dim)
                                 : 0u;
            } else {
                q_frag[idx][0] = q_frag[idx][1] = q_frag[idx][2] = q_frag[idx][3] = 0u;
            }
        }
    }

    extern __shared__ unsigned char smem_raw[];
    T* sKV = reinterpret_cast<T*>(smem_raw);
    if constexpr (!Cfg::kAlignedOnly) {
        const int qk_dim = p.head_dim_k;
        const int qk_k16 = (qk_dim + 15) & ~15;
        const int pad_cols = max(qk_k16, v_col_start + Cfg::kVTile);
        if (pad_cols > qk_dim) {
            const T zero_t = ElemTrait<T>::from_float(0.0f);
            const int pad_w = pad_cols - qk_dim;
            for (int idx = tid; idx < kStages * kBN * pad_w; idx += kThreads) {
                const int row_all = idx / pad_w;
                const int c = qk_dim + (idx - row_all * pad_w);
                sKV[row_all * ld + c] = zero_t;
            }
        }
    }

    AttentionAccumulator<AccTraits> accum;

    const T* cache_base = static_cast<const T*>(p.k_ptr);
    const int* pt_row = p.page_table + static_cast<int64_t>(b) * p.table_b_stride;
    const float scale_log2 = p.scale * LOG2E;
    const int num_tiles = (kv_end - kv_start + kBN - 1) / kBN;
    const int qk_k16 = (p.head_dim_k + 15) & ~15;

    // 2) Pipelined paged-KV mainloop (prefetch up to kStages - 1 tiles).
    constexpr int kPrefetch = kStages - 1;
#pragma unroll
    for (int st = 0; st < kPrefetch; ++st) {
        if (st < num_tiles) {
            const int kv_t = kv_start + st * kBN;
            load_paged_kv_tile<T, kBN, kWarps, Cfg::kAlignedOnly>(
                sKV + st * kBN * ld, cache_base, pt_row, p, ld, kv_t, min(kBN, kv_end - kv_t),
                page_shift, kv_vec16);
        }
    }

    for (int ti = 0; ti < num_tiles; ++ti) {
        const int buf = (kStages == 2) ? (ti & 1) : (ti % kStages);
        if (Cfg::kAlignedOnly || kv_vec16) {
            if constexpr (kStages == 2) {
                astrai::cp_async_wait_group<0>();
            } else {
                if (ti + 1 < num_tiles) {
                    astrai::cp_async_wait_group<1>();
                } else {
                    astrai::cp_async_wait_group<0>();
                }
            }
        }
        if constexpr (kWarps > 1) {
            __syncthreads();
        } else {
            __syncwarp();
        }

        if (ti + kPrefetch < num_tiles) {
            const int next_ti = ti + kPrefetch;
            const int next_buf = (kStages == 2) ? (next_ti & 1) : (next_ti % kStages);
            const int next_kv = kv_start + next_ti * kBN;
            load_paged_kv_tile<T, kBN, kWarps, Cfg::kAlignedOnly>(
                sKV + next_buf * kBN * ld, cache_base, pt_row, p, ld, next_kv,
                min(kBN, kv_end - next_kv), page_shift, kv_vec16);
        }

        const T* cur_kv = sKV + buf * kBN * ld;

        // 2a) Split-K QK^T [16, kBN] from register Q fragments.
        float scores[kBN8][4];
#pragma unroll
        for (int n = 0; n < kBN8; ++n) {
            scores[n][0] = scores[n][1] = scores[n][2] = scores[n][3] = 0.0f;
        }
        {
            const int lane_k_row = (lane & 7) + ((lane >> 4) << 3);
            const int lane_k_col = lane & 8;
#pragma unroll
            for (int idx = 0; idx < kQChunks; ++idx) {
                const int k_off = (idx * kVWarps + warp_v) * 16;
                if (k_off < qk_k16) {
#pragma unroll
                    for (int n = 0; n < kBN8; n += 2) {
                        const int n_row = n * 8 + lane_k_row;
                        unsigned b_frag[4];
                        ldmatrix_x4_lane<false>(b_frag,
                                                smem_u32(cur_kv + n_row * ld + k_off + lane_k_col));
                        Atom::fma(scores[n], q_frag[idx], &b_frag[0], scores[n]);
                        Atom::fma(scores[n + 1], q_frag[idx], &b_frag[2], scores[n + 1]);
                    }
                }
            }
            if constexpr (!Cfg::kAlignedOnly) {
                if (qk_k16 > kRegKBound) {
                    const int col_pair = Layout::column(lane);
                    const int qk_dim = p.head_dim_k;
                    const T* q_batch_ptr =
                        static_cast<const T*>(p.q_ptr) + static_cast<int64_t>(b) * p.q_b_stride;
                    const T* qr0 = nullptr;
                    const T* qr1 = nullptr;
                    const int lr0 = warp_q * 16 + Layout::row(lane, 0);
                    const int lr1 = warp_q * 16 + Layout::row(lane, 1);
                    if (lr0 < m_count) {
                        const int m = m_start + lr0;
                        const int qp = m / p.q_head;
                        qr0 = q_batch_ptr + static_cast<int64_t>(qp) * p.q_s_stride +
                              static_cast<int64_t>(m - qp * p.q_head) * p.q_h_stride;
                    }
                    if (lr1 < m_count) {
                        const int m = m_start + lr1;
                        const int qp = m / p.q_head;
                        qr1 = q_batch_ptr + static_cast<int64_t>(qp) * p.q_s_stride +
                              static_cast<int64_t>(m - qp * p.q_head) * p.q_h_stride;
                    }
                    for (int k_off = kRegKBound + warp_v * 16; k_off < qk_k16;
                         k_off += kVWarps * 16) {
                        unsigned qf[4];
                        qf[0] = qr0 ? load_pair_guarded(qr0, k_off + col_pair, qk_dim) : 0u;
                        qf[2] = qr0 ? load_pair_guarded(qr0, k_off + col_pair + 8, qk_dim) : 0u;
                        qf[1] = qr1 ? load_pair_guarded(qr1, k_off + col_pair, qk_dim) : 0u;
                        qf[3] = qr1 ? load_pair_guarded(qr1, k_off + col_pair + 8, qk_dim) : 0u;
#pragma unroll
                        for (int n = 0; n < kBN8; n += 2) {
                            const int n_row = n * 8 + lane_k_row;
                            unsigned b_frag[4];
                            ldmatrix_x4_lane<false>(
                                b_frag, smem_u32(cur_kv + n_row * ld + k_off + lane_k_col));
                            Atom::fma(scores[n], qf, &b_frag[0], scores[n]);
                            Atom::fma(scores[n + 1], qf, &b_frag[2], scores[n + 1]);
                        }
                    }
                }
            }
        }

        // 2b) Reduce partial QK^T across kVWarps in the same Q-group via lane-ordered float4 SMEM.
        if constexpr (kVWarps > 1) {
            float4* sS_q = reinterpret_cast<float4*>(sKV + kStages * kBN * ld) +
                           static_cast<size_t>(warp_q) * kVWarps * kBN8 * 32;
#pragma unroll
            for (int n = 0; n < kBN8; ++n) {
                sS_q[(warp_v * kBN8 + n) * 32 + lane] =
                    make_float4(scores[n][0], scores[n][1], scores[n][2], scores[n][3]);
            }
            asm volatile("bar.sync %0, %1;" ::"r"(warp_q + 1), "r"(kVWarps * 32) : "memory");
#pragma unroll
            for (int n = 0; n < kBN8; ++n) {
                const float4 v0 = sS_q[n * 32 + lane];
                scores[n][0] = v0.x;
                scores[n][1] = v0.y;
                scores[n][2] = v0.z;
                scores[n][3] = v0.w;
#pragma unroll
                for (int w = 1; w < kVWarps; ++w) {
                    const float4 vw = sS_q[(w * kBN8 + n) * 32 + lane];
                    scores[n][0] += vw.x;
                    scores[n][1] += vw.y;
                    scores[n][2] += vw.z;
                    scores[n][3] += vw.w;
                }
            }
        }

        // 2c) Mask tail/causal positions and update online softmax via shared AttentionAccumulator.
        const int kv_base = kv_start + ti * kBN;
        if (kv_base + kBN > min(row_eff_end[0], row_eff_end[1])) {
            const int col_pair = Layout::column(lane);
#pragma unroll
            for (int n = 0; n < kBN8; ++n) {
                const int k0 = kv_base + n * 8 + col_pair;
                const int k1 = k0 + 1;
                if (k0 >= row_eff_end[0]) scores[n][0] = -FLT_MAX;
                if (k1 >= row_eff_end[0]) scores[n][1] = -FLT_MAX;
                if (k0 >= row_eff_end[1]) scores[n][2] = -FLT_MAX;
                if (k1 >= row_eff_end[1]) scores[n][3] = -FLT_MAX;
            }
        }
        accum.template update_softmax<SumReduction::Deferred>(scores, scale_log2);

        // 2d) Split-V PV [16, kWarpVCols] directly from register probabilities (zero sP SMEM).
        const int warp_v_col = v_col_start + warp_v * kWarpVCols;
#pragma unroll
        for (int kt = 0; kt < kBN16; ++kt) {
            unsigned pa[4];
            pa[0] = ElemTrait<T>::pack2(scores[2 * kt][0], scores[2 * kt][1]);
            pa[1] = ElemTrait<T>::pack2(scores[2 * kt][2], scores[2 * kt][3]);
            pa[2] = ElemTrait<T>::pack2(scores[2 * kt + 1][0], scores[2 * kt + 1][1]);
            pa[3] = ElemTrait<T>::pack2(scores[2 * kt + 1][2], scores[2 * kt + 1][3]);
            const int v_row = kt * 16 + (lane & 15);
#pragma unroll
            for (int j = 0; j < kWarpN8; j += 2) {
                unsigned v_frag[4];
                const int vc = warp_v_col + (j + (lane >> 4)) * 8;
                ldmatrix_x4_lane<true>(v_frag, smem_u32(cur_kv + v_row * ld + vc));
                Atom::fma(accum.output[j], pa, &v_frag[0], accum.output[j]);
                Atom::fma(accum.output[j + 1], pa, &v_frag[2], accum.output[j + 1]);
            }
        }
    }

    // 3) Deferred lane-sum reduction & epilogue store.
    accum.finish_sum();

    const int col_pair = Layout::column(lane);
    const int warp_v_col = v_col_start + warp_v * kWarpVCols;
    if (p.num_splits == 1) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int local_r = warp_q * 16 + Layout::row(lane, r);
            if (local_r >= m_count) {
                continue;
            }
            const int m = m_start + local_r;
            const int q_pos = m / p.q_head;
            const int h = m - q_pos * p.q_head;
            const int bs_idx = b * p.s_q + q_pos;
            const float sum = accum.rows[r].l;
            const bool valid = sum > 1e-20f && accum.rows[r].m > -FLT_MAX;
            const float orig_lse = valid ? (accum.rows[r].m * p.scale + logf(sum)) : -INFINITY;
            const float inv = valid ? (1.0f / sum) : 0.0f;

            T* row_out = static_cast<T*>(p.o_ptr) +
                         (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.head_dim_v;
#pragma unroll
            for (int j = 0; j < kWarpN8; ++j) {
                const int c0 = warp_v_col + j * 8 + col_pair;
                if (c0 + 1 < p.head_dim_v) {
                    row_out[c0] = ElemTrait<T>::from_float(accum.output[j][2 * r] * inv);
                    row_out[c0 + 1] = ElemTrait<T>::from_float(accum.output[j][2 * r + 1] * inv);
                } else if (c0 < p.head_dim_v) {
                    row_out[c0] = ElemTrait<T>::from_float(accum.output[j][2 * r] * inv);
                }
            }
            if (vt == 0 && warp_v == 0 && col_pair == 0) {
                p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + q_pos] = orig_lse;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int local_r = warp_q * 16 + Layout::row(lane, r);
            if (local_r >= m_count) {
                continue;
            }
            const int m = m_start + local_r;
            const int q_pos = m / p.q_head;
            const int h = m - q_pos * p.q_head;
            const int bs_idx = b * p.s_q + q_pos;
            const int64_t slot =
                (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.num_splits + split;
            float* row_out = p.o_part + slot * p.head_dim_v;
#pragma unroll
            for (int j = 0; j < kWarpN8; ++j) {
                const int c0 = warp_v_col + j * 8 + col_pair;
                if (c0 + 1 < p.head_dim_v) {
                    row_out[c0] = accum.output[j][2 * r];
                    row_out[c0 + 1] = accum.output[j][2 * r + 1];
                } else if (c0 < p.head_dim_v) {
                    row_out[c0] = accum.output[j][2 * r];
                }
            }
            if (vt == 0 && warp_v == 0 && col_pair == 0) {
                p.ml_part[slot * 2] = accum.rows[r].m;
                p.ml_part[slot * 2 + 1] = accum.rows[r].l;
            }
        }
    }
}

/*
 * Single-warp, zero-SMEM, zero-barrier vectorized Split-KV combine reusing arith/softmax.cuh
 * warp_split_weights. Each 32-thread CTA owns (32 * kVec) output columns so small head counts
 * (e.g. B=1, H=16) saturate all SMs via blockIdx.z while reading o_part with 64-/128-bit loads.
 */
template <typename T, int kVec> __global__ void mla_split_combine_kernel(const MlaDecodeParams p) {
    const int bs_idx = blockIdx.x;
    const int b = bs_idx / p.s_q;
    const int q_pos = bs_idx - b * p.s_q;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;

    const int64_t bsh = static_cast<int64_t>(bs_idx) * p.q_head + h;
    const float* mlp = p.ml_part + bsh * p.num_splits * 2;
    const float* op = p.o_part + bsh * p.num_splits * p.head_dim_v;
    const float scale_log2 = p.scale * LOG2E;

    constexpr int kGroups = MAX_SPLITS / 32;
    float weights[kGroups];
    float max_m, sum_l;
    warp_split_weights<kGroups>(mlp, p.num_splits, scale_log2, lane, weights, max_m, sum_l);

    const bool valid = sum_l > 1e-20f && max_m > -FLT_MAX;
    const float inv_l = valid ? (1.0f / sum_l) : 0.0f;
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        weights[i] *= inv_l;
    }
    if (lane == 0 && blockIdx.z == 0) {
        p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + q_pos] =
            valid ? (max_m * p.scale + logf(sum_l)) : -INFINITY;
    }

    const int col0 = (static_cast<int>(blockIdx.z) * 32 + lane) * kVec;
    if (col0 >= p.head_dim_v) {
        return;
    }

    const bool full_vec = (col0 + kVec <= p.head_dim_v) && ((p.head_dim_v & (kVec - 1)) == 0);
    if constexpr (kVec == 4) {
        if (full_vec) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < kGroups; ++i) {
                const int s_end = min(p.num_splits, 32 * (i + 1));
                for (int s = 32 * i; s < s_end; ++s) {
                    const float w = __shfl_sync(0xffffffffu, weights[i], s & 31);
                    if (w == 0.0f) continue;
                    const float4 v = *reinterpret_cast<const float4*>(
                        op + static_cast<int64_t>(s) * p.head_dim_v + col0);
                    acc.x = fmaf(w, v.x, acc.x);
                    acc.y = fmaf(w, v.y, acc.y);
                    acc.z = fmaf(w, v.z, acc.z);
                    acc.w = fmaf(w, v.w, acc.w);
                }
            }
            T* dst = static_cast<T*>(p.o_ptr) + bsh * p.head_dim_v + col0;
            astrai::store2<T>(dst, acc.x, acc.y);
            astrai::store2<T>(dst + 2, acc.z, acc.w);
            return;
        }
    } else if constexpr (kVec == 2) {
        if (full_vec) {
            float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < kGroups; ++i) {
                const int s_end = min(p.num_splits, 32 * (i + 1));
                for (int s = 32 * i; s < s_end; ++s) {
                    const float w = __shfl_sync(0xffffffffu, weights[i], s & 31);
                    if (w == 0.0f) continue;
                    const float2 v = *reinterpret_cast<const float2*>(
                        op + static_cast<int64_t>(s) * p.head_dim_v + col0);
                    acc.x = fmaf(w, v.x, acc.x);
                    acc.y = fmaf(w, v.y, acc.y);
                }
            }
            T* dst = static_cast<T*>(p.o_ptr) + bsh * p.head_dim_v + col0;
            astrai::store2<T>(dst, acc.x, acc.y);
            return;
        }
    }

    float acc[kVec] = {};
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        const int s_end = min(p.num_splits, 32 * (i + 1));
        for (int s = 32 * i; s < s_end; ++s) {
            const float w = __shfl_sync(0xffffffffu, weights[i], s & 31);
            if (w == 0.0f) continue;
            const float* row = op + static_cast<int64_t>(s) * p.head_dim_v;
#pragma unroll
            for (int k = 0; k < kVec; ++k) {
                if (col0 + k < p.head_dim_v) {
                    acc[k] = fmaf(w, row[col0 + k], acc[k]);
                }
            }
        }
    }
    T* dst = static_cast<T*>(p.o_ptr) + bsh * p.head_dim_v;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        if (col0 + k < p.head_dim_v) {
            dst[col0 + k] = ElemTrait<T>::from_float(acc[k]);
        }
    }
}

template <typename Cfg>
inline int choose_num_splits(const MlaDecodeParams& p, int v_tiles, size_t smem_bytes) {
    if (p.batch_invariant || p.batch <= 0 || p.s_q <= 0 || p.q_head <= 0 || p.max_pages <= 0) {
        return 1;
    }
    const int64_t max_tokens = static_cast<int64_t>(p.max_pages) * p.page_size;
    if (max_tokens <= 2 * Cfg::kBN) {
        return 1;
    }
    const int sms = astrai::device_facts().sms;
    if (sms <= 0) {
        return 1;
    }
    const int m_groups = (p.s_q * p.q_head + Cfg::kBH - 1) / Cfg::kBH;
    const int base_blocks = p.batch * m_groups * v_tiles;
    const int ctas_per_sm = (smem_bytes <= 48u * 1024u && Cfg::kWarps <= 4) ? 2 : 1;
    const int target_blocks = sms * ctas_per_sm;
    if (base_blocks >= target_blocks) {
        return 1;
    }
    const int token_cap = static_cast<int>(std::max<int64_t>(1, max_tokens / 64));
    const int64_t kv_bytes = max_tokens * p.head_dim_k * 2;
    const int64_t opart_rt = static_cast<int64_t>(p.s_q) * p.q_head * p.head_dim_v * 4;
    const int bw_cap =
        static_cast<int>(std::max<int64_t>(1, (kv_bytes * 2) / std::max<int64_t>(1, opart_rt)));
    const int limit = std::min({token_cap, bw_cap, MAX_SPLITS});
    if (limit <= 1) {
        return 1;
    }

    const int one_wave = std::max(1, target_blocks / base_blocks);
    const int capped_one_wave = std::min(one_wave, limit);
    if (base_blocks * capped_one_wave * 100 >= target_blocks * 55 || capped_one_wave == limit) {
        return capped_one_wave;
    }
    return std::min(std::max(1, (2 * target_blocks) / base_blocks), limit);
}

template <typename T, typename Cfg>
void launch_decode(MlaDecodeParams& p, cudaStream_t stream, SplitAllocHook alloc) {
    const int v_tiles = (p.head_dim_v + Cfg::kVTile - 1) / Cfg::kVTile;
    const int m_groups = (p.s_q * p.q_head + Cfg::kBH - 1) / Cfg::kBH;
    const int qk_k16 = (p.head_dim_k + 15) & ~15;
    const int ld = std::max(qk_k16, v_tiles * Cfg::kVTile) + 8;
    const size_t smem_bytes = decode_smem_bytes<Cfg>(ld, sizeof(T));

    p.num_splits = choose_num_splits<Cfg>(p, v_tiles, smem_bytes);
    alloc.allocate(alloc.ctx, p.num_splits == 1);

    const int p_shift = page_size_shift(p.page_size);
    const bool kv_vec16 = ((p.head_dim_k & 7) == 0) && ptr_aligned_16(p.k_ptr);
    ensure_dynamic_smem<&mla_decode_kernel<T, Cfg>>(smem_bytes);

    const dim3 grid(static_cast<unsigned>(p.batch * m_groups),
                    static_cast<unsigned>(p.num_splits), static_cast<unsigned>(v_tiles));
    mla_decode_kernel<T, Cfg><<<grid, Cfg::kThreads, smem_bytes, stream>>>(
        p, m_groups, ld, p_shift, kv_vec16);
    ASTRAI_LAUNCH_CHECK();
}

template <typename T>
void dispatch_kvcache(MlaDecodeParams& p, cudaStream_t stream, SplitAllocHook alloc) {
    if (p.batch == 0 || p.s_q == 0) {
        return;
    }
    if (p.new_k_ptr != nullptr) {
        mla_append_latent_kernel<T>
            <<<static_cast<unsigned>(p.batch), kAppendThreads, 0, stream>>>(p);
        ASTRAI_LAUNCH_CHECK();
    }

    const int total_q = p.s_q * p.q_head;
    const int qk_k16 = (p.head_dim_k + 15) & ~15;
    const bool kv_vec16 = ((p.head_dim_k & 7) == 0) && ptr_aligned_16(p.k_ptr);

    if (p.head_dim_v <= 64) {
        const int ld = std::max(qk_k16, 64) + 8;
        if (decode_smem_bytes<CfgV64_H16>(ld, sizeof(T)) > 48u * 1024u) {
            launch_decode<T, CfgV64_Small>(p, stream, alloc);
        } else if (total_q <= 16) {
            launch_decode<T, CfgV64_H16>(p, stream, alloc);
        } else if (total_q <= 32) {
            launch_decode<T, CfgV64_H32>(p, stream, alloc);
        } else {
            launch_decode<T, CfgV64_H64>(p, stream, alloc);
        }
    } else if (p.head_dim_v <= 128) {
        const int ld = std::max(qk_k16, 128) + 8;
        if (decode_smem_bytes<CfgV128_H16>(ld, sizeof(T)) > 48u * 1024u) {
            launch_decode<T, CfgV128_Small>(p, stream, alloc);
        } else if (total_q <= 16) {
            launch_decode<T, CfgV128_H16>(p, stream, alloc);
        } else if (total_q <= 32) {
            launch_decode<T, CfgV128_H32>(p, stream, alloc);
        } else {
            launch_decode<T, CfgV128_H64>(p, stream, alloc);
        }
    } else if (p.head_dim_v <= 256) {
        if (total_q <= 16) {
            launch_decode<T, CfgV256_H16>(p, stream, alloc);
        } else if (total_q <= 32) {
            launch_decode<T, CfgV256_H32>(p, stream, alloc);
        } else {
            launch_decode<T, CfgV256_H64>(p, stream, alloc);
        }
    } else {
        const int v_tiles = (p.head_dim_v + 511) / 512;
        const int ld = std::max(qk_k16, v_tiles * 512) + 8;
        const bool prefer_mtp =
            kv_vec16 && p.head_dim_k <= CfgV512_MTP::kRegKBound &&
            (total_q > 128 || (total_q >= 64 && p.batch >= 12)) &&
            decode_smem_bytes<CfgV512_MTP>(ld, sizeof(T)) <= 96u * 1024u;
        if (total_q <= 16) {
            launch_decode<T, CfgV512_H16>(p, stream, alloc);
        } else if (prefer_mtp) {
            launch_decode<T, CfgV512_MTP>(p, stream, alloc);
        } else if (decode_smem_bytes<CfgV512_H32>(ld, sizeof(T)) <= 96u * 1024u) {
            launch_decode<T, CfgV512_H32>(p, stream, alloc);
        } else {
            launch_decode<T, CfgV512_H32S>(p, stream, alloc);
        }
    }

    if (p.num_splits > 1) {
        const int64_t rows = static_cast<int64_t>(p.batch) * p.s_q * p.q_head;
        if (rows <= 32) {
            const int col_blocks = (p.head_dim_v + 63) / 64;
            const dim3 cgrid(static_cast<unsigned>(p.batch * p.s_q), static_cast<unsigned>(p.q_head),
                             static_cast<unsigned>(col_blocks));
            mla_split_combine_kernel<T, 2><<<cgrid, 32, 0, stream>>>(p);
        } else {
            const int col_blocks = (p.head_dim_v + 127) / 128;
            const dim3 cgrid(static_cast<unsigned>(p.batch * p.s_q), static_cast<unsigned>(p.q_head),
                             static_cast<unsigned>(col_blocks));
            mla_split_combine_kernel<T, 4><<<cgrid, 32, 0, stream>>>(p);
        }
        ASTRAI_LAUNCH_CHECK();
    }
}

} // namespace mla_decode_detail
} // namespace astrai::attention
