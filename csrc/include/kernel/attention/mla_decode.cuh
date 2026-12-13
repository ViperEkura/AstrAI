#pragma once
/*
 * Multi-batch dense paged FlashMLA decode kernel (pure CUDA, zero Torch headers).
 *
 * Design & shared-primitive reuse:
 *   - Named MlaDecodeCfg presets + flat launch_decode<T, Cfg> and dispatch_v_bucket.
 *   - Reuses common.cuh (SharedTileLayout<64>, VisibleKeys, smem_u32, ptr_aligned_16,
 *     page_size_shift, ensure_dynamic_smem, load_pair_guarded) and arith/softmax.cuh
 *     (AttentionAccumulator<SumReduction::Deferred>, warp_split_weights).
 *   - Zero-padding XOR-swizzled sKV (ld % 64 == 0, zero bank conflicts on QK^T and PV),
 *     Split-K QK^T + Split-V PV with register-resident Q (zero sQ/sP SMEM), wave-aligned
 *     Split-KV up to 256 splits, and cooperative multi-warp vectorized mla_split_combine_kernel.
 */

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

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
constexpr int kMaxDecodeSplits = 256;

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
    static constexpr int kSSlots = (VWarps > 1) ? VWarps : 0;
};

using CfgV64_Small = MlaDecodeCfg<1, 1, 64, 16, 2, 8>;
using CfgV128_Small = MlaDecodeCfg<1, 1, 128, 16, 2, 12>;
using CfgV512_H16 = MlaDecodeCfg<1, 4, 512, 16, 2, 9>;
using CfgV512_H32 = MlaDecodeCfg<2, 4, 512, 32, 2, 9>;
using CfgV512_H32S = MlaDecodeCfg<2, 4, 512, 16, 2, 9>;
using CfgV512_H64 = MlaDecodeCfg<4, 4, 512, 16, 3, 9, true>;

template <typename Cfg> inline size_t decode_smem_bytes(int ld, size_t elem_bytes) {
    const size_t kv_bytes = static_cast<size_t>(Cfg::kStages * Cfg::kBN * ld) * elem_bytes;
    const size_t ss_bytes =
        static_cast<size_t>(Cfg::kQWarps * Cfg::kSSlots * (Cfg::kBN / 8) * 32) * sizeof(float4);
    return kv_bytes + ss_bytes;
}

inline int swizzled_kv_ld(int qk_dim, int v_cols_total) {
    const int base = std::max((qk_dim + 15) & ~15, v_cols_total);
    return (base + 63) & ~63;
}

template <typename T> __global__ void mla_append_latent_kernel(const MlaDecodeParams p) {
    const int b = blockIdx.x;
    if (b >= p.batch) return;
    const int pos = p.cache_seqlens[b];
    if (pos < 0) return;
    const int logical_page = pos / p.page_size;
    const int slot = pos - logical_page * p.page_size;
    if (logical_page >= p.max_pages) return;
    const int phys_page = p.page_table[static_cast<int64_t>(b) * p.table_b_stride + logical_page];
    if (phys_page < 0 || phys_page >= p.num_pages) return;

    const T* src = static_cast<const T*>(p.new_k_ptr) + static_cast<int64_t>(b) * p.new_k_b_stride;
    T* dst = static_cast<T*>(const_cast<void*>(p.k_ptr)) +
             (static_cast<int64_t>(phys_page) * p.page_size + slot) * p.head_dim_k;

    if (((p.head_dim_k & 7) == 0) && ptr_aligned_16(src) && ptr_aligned_16(dst)) {
        const auto* src4 = reinterpret_cast<const uint4*>(src);
        auto* dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < (p.head_dim_k >> 3); i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = threadIdx.x; i < p.head_dim_k; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

/* Stage [kBN, qk_dim] from paged KV cache into XOR-swizzled sKV[buf] (zero bank conflicts). */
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
        if (kAlignedOnly || kv_vec16) {
            for (int c = lane * 8; c < qk_dim; c += 256) {
                astrai::cp_async<16>(dst_row + SharedTileLayout<64>::column(c, row), src_row + c,
                                     load_ok);
            }
        } else {
            for (int c = lane; c < qk_dim; c += 32) {
                dst_row[SharedTileLayout<64>::column(c, row)] = load_ok ? src_row[c] : zero_t;
            }
        }
    }
    if (kAlignedOnly || kv_vec16) {
        astrai::cp_async_commit_group();
    }
}

DEVICE_FORCEINLINE void
decode_m_index(int m, int q_head, int b, int s_q, int& q_pos, int& h, int& bs_idx) {
    q_pos = m / q_head;
    h = m - q_pos * q_head;
    bs_idx = b * s_q + q_pos;
}

template <typename T>
DEVICE_FORCEINLINE const T* resolve_q_row(const MlaDecodeParams& p,
                                          const T* q_batch_ptr,
                                          int m_start,
                                          int local_r,
                                          int m_count,
                                          int& q_pos) {
    if (local_r >= m_count) return nullptr;
    const int m = m_start + local_r;
    q_pos = m / p.q_head;
    const int h = m - q_pos * p.q_head;
    return q_batch_ptr + static_cast<int64_t>(q_pos) * p.q_s_stride +
           static_cast<int64_t>(h) * p.q_h_stride;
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
                int qp, h, bs_idx;
                decode_m_index(m_start + tid, p.q_head, b, p.s_q, qp, h, bs_idx);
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
                int qp, h, bs_idx;
                decode_m_index(m_start + r, p.q_head, b, p.s_q, qp, h, bs_idx);
                static_cast<T*>(
                    p.o_ptr)[(static_cast<int64_t>(bs_idx) * p.q_head + h) * p.head_dim_v +
                             v_col_start + c] = zero_t;
            }
            if (vt == 0 && tid < m_count) {
                int qp, h, bs_idx;
                decode_m_index(m_start + tid, p.q_head, b, p.s_q, qp, h, bs_idx);
                p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + qp] = -INFINITY;
            }
        }
        return;
    }

    // 1) Load this warp's strided D_qk slice of Q into registers once (zero sQ SMEM).
    const int col_pair = Layout::column(lane);
    const int qk_dim = p.head_dim_k;
    const int qk_k16 = (qk_dim + 15) & ~15;
    const T* q_batch_ptr = static_cast<const T*>(p.q_ptr) + static_cast<int64_t>(b) * p.q_b_stride;
    int row_eff_end[2];
    unsigned q_frag[kQChunks][4];
    {
        const T* q_row_ptr[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int qp = 0;
            q_row_ptr[r] =
                resolve_q_row(p, q_batch_ptr, m_start, warp_q * 16 + Layout::row(lane, r), m_count,
                              qp);
            if (q_row_ptr[r]) {
                const int vis = p.is_causal ? VisibleKeys<true>{seq_len, p.s_q}.count(qp) : seq_len;
                row_eff_end[r] = min(kv_end, vis);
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
        const int pad_cols = max(qk_k16, v_col_start + Cfg::kVTile);
        if (pad_cols > qk_dim) {
            const T zero_t = ElemTrait<T>::from_float(0.0f);
            const int pad_w = pad_cols - qk_dim;
            for (int idx = tid; idx < kStages * kBN * pad_w; idx += kThreads) {
                const int row_all = idx / pad_w;
                const int row_local = row_all % kBN;
                const int c = qk_dim + (idx - row_all * pad_w);
                sKV[row_all * ld + SharedTileLayout<64>::column(c, row_local)] = zero_t;
            }
        }
    }

    AttentionAccumulator<AccTraits> accum;
    const T* cache_base = static_cast<const T*>(p.k_ptr);
    const int* pt_row = p.page_table + static_cast<int64_t>(b) * p.table_b_stride;
    const float scale_log2 = p.scale * LOG2E;
    const int num_tiles = (kv_end - kv_start + kBN - 1) / kBN;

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

    const int lane_k_row = (lane & 7) + ((lane >> 4) << 3);
    const int lane_k_col = lane & 8;
    const int warp_v_col = v_col_start + warp_v * kWarpVCols;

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

        // 2a) Split-K QK^T [16, kBN] from register Q fragments and swizzled sKV.
        float scores[kBN8][4] = {};
#pragma unroll
        for (int idx = 0; idx < kQChunks; ++idx) {
            const int k_off = (idx * kVWarps + warp_v) * 16;
            if (k_off < qk_k16) {
#pragma unroll
                for (int n = 0; n < kBN8; n += 2) {
                    const int n_row = n * 8 + lane_k_row;
                    unsigned b_frag[4];
                    ldmatrix_x4_lane<false>(
                        b_frag, smem_u32(cur_kv + n_row * ld +
                                         SharedTileLayout<64>::column(k_off + lane_k_col, n_row)));
                    Atom::fma(scores[n], q_frag[idx], &b_frag[0], scores[n]);
                    Atom::fma(scores[n + 1], q_frag[idx], &b_frag[2], scores[n + 1]);
                }
            }
        }
        if constexpr (!Cfg::kAlignedOnly) {
            if (qk_k16 > kRegKBound) {
                int dummy_qp = 0;
                const T* qr0 = resolve_q_row(p, q_batch_ptr, m_start,
                                             warp_q * 16 + Layout::row(lane, 0), m_count, dummy_qp);
                const T* qr1 = resolve_q_row(p, q_batch_ptr, m_start,
                                             warp_q * 16 + Layout::row(lane, 1), m_count, dummy_qp);
                for (int k_off = kRegKBound + warp_v * 16; k_off < qk_k16; k_off += kVWarps * 16) {
                    unsigned qf[4] = {
                        qr0 ? load_pair_guarded(qr0, k_off + col_pair, qk_dim) : 0u,
                        qr1 ? load_pair_guarded(qr1, k_off + col_pair, qk_dim) : 0u,
                        qr0 ? load_pair_guarded(qr0, k_off + col_pair + 8, qk_dim) : 0u,
                        qr1 ? load_pair_guarded(qr1, k_off + col_pair + 8, qk_dim) : 0u,
                    };
#pragma unroll
                    for (int n = 0; n < kBN8; n += 2) {
                        const int n_row = n * 8 + lane_k_row;
                        unsigned b_frag[4];
                        ldmatrix_x4_lane<false>(
                            b_frag,
                            smem_u32(cur_kv + n_row * ld +
                                     SharedTileLayout<64>::column(k_off + lane_k_col, n_row)));
                        Atom::fma(scores[n], qf, &b_frag[0], scores[n]);
                        Atom::fma(scores[n + 1], qf, &b_frag[2], scores[n + 1]);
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

        // 2d) Split-V PV [16, kWarpVCols] directly from register probabilities and swizzled sKV.
#pragma unroll
        for (int kt = 0; kt < kBN16; ++kt) {
            unsigned pa[4] = {
                ElemTrait<T>::pack2(scores[2 * kt][0], scores[2 * kt][1]),
                ElemTrait<T>::pack2(scores[2 * kt][2], scores[2 * kt][3]),
                ElemTrait<T>::pack2(scores[2 * kt + 1][0], scores[2 * kt + 1][1]),
                ElemTrait<T>::pack2(scores[2 * kt + 1][2], scores[2 * kt + 1][3]),
            };
            const int v_row = kt * 16 + (lane & 15);
#pragma unroll
            for (int j = 0; j < kWarpN8; j += 2) {
                unsigned v_frag[4];
                const int vc = warp_v_col + (j + (lane >> 4)) * 8;
                ldmatrix_x4_lane<true>(
                    v_frag, smem_u32(cur_kv + v_row * ld + SharedTileLayout<64>::column(vc, v_row)));
                Atom::fma(accum.output[j], pa, &v_frag[0], accum.output[j]);
                Atom::fma(accum.output[j + 1], pa, &v_frag[2], accum.output[j + 1]);
            }
        }
    }

    // 3) Unified epilogue (direct output or FP32 split partials).
    accum.finish_sum();
    const bool direct = (p.num_splits == 1);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local_r = warp_q * 16 + Layout::row(lane, r);
        if (local_r >= m_count) continue;
        int qp, h, bs_idx;
        decode_m_index(m_start + local_r, p.q_head, b, p.s_q, qp, h, bs_idx);
        const int64_t bsh = static_cast<int64_t>(bs_idx) * p.q_head + h;
        const int64_t slot = bsh * p.num_splits + split;
        const float sum = accum.rows[r].l;
        const bool valid = sum > 1e-20f && accum.rows[r].m > -FLT_MAX;
        const float inv = valid ? (1.0f / sum) : 0.0f;

        T* direct_out = static_cast<T*>(p.o_ptr) + bsh * p.head_dim_v;
        float* part_out = p.o_part + slot * p.head_dim_v;
#pragma unroll
        for (int j = 0; j < kWarpN8; ++j) {
            const int c0 = warp_v_col + j * 8 + col_pair;
            const float v0 = accum.output[j][2 * r];
            const float v1 = accum.output[j][2 * r + 1];
            if (direct) {
                if (c0 + 1 < p.head_dim_v) {
                    direct_out[c0] = ElemTrait<T>::from_float(v0 * inv);
                    direct_out[c0 + 1] = ElemTrait<T>::from_float(v1 * inv);
                } else if (c0 < p.head_dim_v) {
                    direct_out[c0] = ElemTrait<T>::from_float(v0 * inv);
                }
            } else {
                if (c0 + 1 < p.head_dim_v) {
                    part_out[c0] = v0;
                    part_out[c0 + 1] = v1;
                } else if (c0 < p.head_dim_v) {
                    part_out[c0] = v0;
                }
            }
        }
        if (vt == 0 && warp_v == 0 && col_pair == 0) {
            if (direct) {
                p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + qp] =
                    valid ? (accum.rows[r].m * p.scale + logf(sum)) : -INFINITY;
            } else {
                p.ml_part[slot * 2] = accum.rows[r].m;
                p.ml_part[slot * 2 + 1] = accum.rows[r].l;
            }
        }
    }
}

/*
 * Cooperative vectorized Split-KV combine (up to kMaxDecodeSplits = 256) reusing
 * arith/softmax.cuh warp_split_weights. kWarps=4 hides split load latency on
 * small-row regimes (e.g. B=1, H=16); kWarps=1 runs zero-SMEM on large batches.
 */
template <typename T, int kWarps, int kVec, int kGroups>
__global__ void mla_split_combine_kernel(const MlaDecodeParams p) {
    const int bs_idx = blockIdx.x;
    const int b = bs_idx / p.s_q;
    const int q_pos = bs_idx - b * p.s_q;
    const int h = blockIdx.y;
    const int warp = (kWarps > 1) ? (threadIdx.x >> 5) : 0;
    const int lane = threadIdx.x & 31;

    const int64_t bsh = static_cast<int64_t>(bs_idx) * p.q_head + h;
    const float* mlp = p.ml_part + bsh * p.num_splits * 2;
    const float* op = p.o_part + bsh * p.num_splits * p.head_dim_v;
    const float scale_log2 = p.scale * LOG2E;

    float weights[kGroups];
    float max_m, sum_l;
    warp_split_weights<kGroups>(mlp, p.num_splits, scale_log2, lane, weights, max_m, sum_l);

    const bool valid = sum_l > 1e-20f && max_m > -FLT_MAX;
    const float inv_l = valid ? (1.0f / sum_l) : 0.0f;
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        weights[i] *= inv_l;
    }
    if (warp == 0 && lane == 0 && blockIdx.z == 0) {
        p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + q_pos] =
            valid ? (max_m * p.scale + logf(sum_l)) : -INFINITY;
    }

    const int col0 = (static_cast<int>(blockIdx.z) * 32 + lane) * kVec;
    const bool col_active = col0 < p.head_dim_v;
    const bool full_vec =
        col_active && (col0 + kVec <= p.head_dim_v) && ((p.head_dim_v & (kVec - 1)) == 0);

    const int chunk = (p.num_splits + kWarps - 1) / kWarps;
    const int s_lo = warp * chunk;
    const int s_hi = min(p.num_splits, s_lo + chunk);

    float acc[kVec] = {};
    if (col_active) {
#pragma unroll
        for (int i = 0; i < kGroups; ++i) {
            const int g_lo = max(s_lo, 32 * i);
            const int g_hi = min(s_hi, 32 * (i + 1));
            for (int s = g_lo; s < g_hi; ++s) {
                const float w = __shfl_sync(0xffffffffu, weights[i], s & 31);
                if (w == 0.0f) continue;
                const float* row = op + static_cast<int64_t>(s) * p.head_dim_v + col0;
                if constexpr (kVec == 4) {
                    if (full_vec) {
                        const float4 v = *reinterpret_cast<const float4*>(row);
                        acc[0] = fmaf(w, v.x, acc[0]);
                        acc[1] = fmaf(w, v.y, acc[1]);
                        acc[2] = fmaf(w, v.z, acc[2]);
                        acc[3] = fmaf(w, v.w, acc[3]);
                        continue;
                    }
                } else if constexpr (kVec == 2) {
                    if (full_vec) {
                        const float2 v = *reinterpret_cast<const float2*>(row);
                        acc[0] = fmaf(w, v.x, acc[0]);
                        acc[1] = fmaf(w, v.y, acc[1]);
                        continue;
                    }
                }
#pragma unroll
                for (int k = 0; k < kVec; ++k) {
                    if (col0 + k < p.head_dim_v) acc[k] = fmaf(w, row[k], acc[k]);
                }
            }
        }
    }

    if constexpr (kWarps > 1) {
        __shared__ float sAcc[kWarps][32][kVec];
#pragma unroll
        for (int k = 0; k < kVec; ++k) sAcc[warp][lane][k] = acc[k];
        __syncthreads();
        if (warp != 0) return;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) {
#pragma unroll
            for (int k = 0; k < kVec; ++k) acc[k] += sAcc[w][lane][k];
        }
    }

    if (!col_active) return;
    T* dst = static_cast<T*>(p.o_ptr) + bsh * p.head_dim_v + col0;
    if (full_vec) {
#pragma unroll
        for (int k = 0; k < kVec; k += 2) astrai::store2<T>(dst + k, acc[k], acc[k + 1]);
    } else {
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            if (col0 + k < p.head_dim_v) dst[k] = ElemTrait<T>::from_float(acc[k]);
        }
    }
}

template <typename Cfg>
inline int choose_num_splits(const MlaDecodeParams& p, int v_tiles, size_t smem_bytes) {
    if (p.batch_invariant || p.batch <= 0 || p.s_q <= 0 || p.q_head <= 0 || p.max_pages <= 0) {
        return 1;
    }
    const int64_t max_tokens = static_cast<int64_t>(p.max_pages) * p.page_size;
    if (max_tokens <= 2 * Cfg::kBN) return 1;
    const int sms = astrai::device_facts().sms;
    if (sms <= 0) return 1;

    const int m_groups = (p.s_q * p.q_head + Cfg::kBH - 1) / Cfg::kBH;
    const int base_blocks = p.batch * m_groups * v_tiles;
    const int ctas_per_sm = (smem_bytes <= 48u * 1024u && Cfg::kWarps <= 4) ? 2 : 1;
    const int target_blocks = sms * ctas_per_sm;
    if (base_blocks >= target_blocks) return 1;

    const int caller_cap =
        (p.num_splits > 0) ? std::min(p.num_splits, kMaxDecodeSplits) : kMaxDecodeSplits;
    const int token_cap = static_cast<int>(std::max<int64_t>(1, max_tokens / 64));
    const int64_t kv_bytes = max_tokens * p.head_dim_k * 2;
    const int64_t opart_rt = static_cast<int64_t>(p.s_q) * p.q_head * p.head_dim_v * 4;
    const int bw_cap =
        static_cast<int>(std::max<int64_t>(1, (kv_bytes * 2) / std::max<int64_t>(1, opart_rt)));
    const int limit = std::min({token_cap, bw_cap, caller_cap});
    if (limit <= 1) return 1;

    // Prefer exact 1-wave SM fill (e.g. 170 splits on 170 SMs) before jumping to 2 waves.
    const int one_sm_wave = std::max(1, sms / base_blocks);
    const int full_wave = std::max(1, target_blocks / base_blocks);
    if (full_wave <= limit) {
        if (base_blocks * full_wave * 100 >= target_blocks * 55) return full_wave;
        return std::min(std::max(1, (2 * target_blocks) / base_blocks), limit);
    }
    if (one_sm_wave <= limit && base_blocks * one_sm_wave * 100 >= sms * 85) {
        return one_sm_wave;
    }
    return limit;
}

template <typename T, typename Cfg>
void launch_decode(MlaDecodeParams& p, cudaStream_t stream, SplitAllocHook alloc) {
    const int v_tiles = (p.head_dim_v + Cfg::kVTile - 1) / Cfg::kVTile;
    const int m_groups = (p.s_q * p.q_head + Cfg::kBH - 1) / Cfg::kBH;
    const int ld = swizzled_kv_ld(p.head_dim_k, v_tiles * Cfg::kVTile);
    const size_t smem_bytes = decode_smem_bytes<Cfg>(ld, sizeof(T));
    const size_t max_smem = static_cast<size_t>(astrai::device_facts().smem_max);
    if (smem_bytes > max_smem) {
        throw std::runtime_error("ASTRAI: mla_with_kvcache requires " + std::to_string(smem_bytes) +
                                 " B shared memory, exceeding device limit " +
                                 std::to_string(max_smem) + " B");
    }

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

template <typename T, int VWarps, int VTile, int BN, int Stages, int QChunks>
void dispatch_q_bucket(MlaDecodeParams& p, int total_q, cudaStream_t stream, SplitAllocHook alloc) {
    if (total_q <= 16) {
        launch_decode<T, MlaDecodeCfg<1, VWarps, VTile, BN, Stages, QChunks>>(p, stream, alloc);
    } else if (total_q <= 32) {
        launch_decode<T, MlaDecodeCfg<2, VWarps, VTile, BN, Stages, QChunks>>(p, stream, alloc);
    } else {
        launch_decode<T, MlaDecodeCfg<4, VWarps, VTile, BN, Stages, QChunks>>(p, stream, alloc);
    }
}

template <typename T>
void dispatch_kvcache(MlaDecodeParams& p, cudaStream_t stream, SplitAllocHook alloc) {
    if (p.batch == 0 || p.s_q == 0) return;
    if (p.new_k_ptr != nullptr) {
        mla_append_latent_kernel<T>
            <<<static_cast<unsigned>(p.batch), kAppendThreads, 0, stream>>>(p);
        ASTRAI_LAUNCH_CHECK();
    }

    const int total_q = p.s_q * p.q_head;
    const bool kv_vec16 = ((p.head_dim_k & 7) == 0) && ptr_aligned_16(p.k_ptr);
    const size_t max_smem = static_cast<size_t>(astrai::device_facts().smem_max);

    if (p.head_dim_v <= 64) {
        const int ld = swizzled_kv_ld(p.head_dim_k, 64);
        if (decode_smem_bytes<MlaDecodeCfg<1, 1, 64, 32, 2, 8>>(ld, sizeof(T)) > 48u * 1024u) {
            launch_decode<T, CfgV64_Small>(p, stream, alloc);
        } else {
            dispatch_q_bucket<T, 1, 64, 32, 2, 8>(p, total_q, stream, alloc);
        }
    } else if (p.head_dim_v <= 128) {
        const int ld = swizzled_kv_ld(p.head_dim_k, 128);
        if (decode_smem_bytes<MlaDecodeCfg<1, 1, 128, 32, 2, 12>>(ld, sizeof(T)) > 48u * 1024u) {
            launch_decode<T, CfgV128_Small>(p, stream, alloc);
        } else {
            dispatch_q_bucket<T, 1, 128, 32, 2, 12>(p, total_q, stream, alloc);
        }
    } else if (p.head_dim_v <= 256) {
        dispatch_q_bucket<T, 2, 256, 16, 2, 10>(p, total_q, stream, alloc);
    } else {
        const int v_tiles = (p.head_dim_v + 511) / 512;
        const int ld = swizzled_kv_ld(p.head_dim_k, v_tiles * 512);
        const bool prefer_h64 = kv_vec16 && p.head_dim_k <= CfgV512_H64::kRegKBound &&
                                (total_q > 128 || (total_q >= 64 && p.batch >= 8)) &&
                                decode_smem_bytes<CfgV512_H64>(ld, sizeof(T)) <= max_smem;
        if (total_q <= 16) {
            launch_decode<T, CfgV512_H16>(p, stream, alloc);
        } else if (prefer_h64) {
            launch_decode<T, CfgV512_H64>(p, stream, alloc);
        } else if (decode_smem_bytes<CfgV512_H32>(ld, sizeof(T)) <= max_smem) {
            launch_decode<T, CfgV512_H32>(p, stream, alloc);
        } else {
            launch_decode<T, CfgV512_H32S>(p, stream, alloc);
        }
    }

    if (p.num_splits > 1) {
        const int64_t rows = static_cast<int64_t>(p.batch) * p.s_q * p.q_head;
        ASTRAI_BOOL_SWITCH(p.num_splits > 128, WideSplits, {
            constexpr int kGroups = WideSplits ? 8 : 4;
            if (rows <= 32 && p.num_splits > 32) {
                const dim3 cgrid(static_cast<unsigned>(p.batch * p.s_q),
                                 static_cast<unsigned>(p.q_head),
                                 static_cast<unsigned>((p.head_dim_v + 63) / 64));
                mla_split_combine_kernel<T, 4, 2, kGroups><<<cgrid, 128, 0, stream>>>(p);
            } else {
                const dim3 cgrid(static_cast<unsigned>(p.batch * p.s_q),
                                 static_cast<unsigned>(p.q_head),
                                 static_cast<unsigned>((p.head_dim_v + 127) / 128));
                mla_split_combine_kernel<T, 1, 4, kGroups><<<cgrid, 32, 0, stream>>>(p);
            }
        });
        ASTRAI_LAUNCH_CHECK();
    }
}

} // namespace mla_decode_detail
} // namespace astrai::attention
