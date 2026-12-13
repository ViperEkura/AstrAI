#pragma once
/*
 * Multi-batch dense paged FlashMLA decode kernel (pure CUDA, zero Torch headers).
 *
 * Aligns with deepseek-ai/FlashMLA's flash_mla_with_kvcache contract:
 *   - 4D queries [batch, s_q, q_head, head_dim_k] (s_q == 1 decode or s_q > 1 causal MTP)
 *   - Shared single-head paged cache [num_pages, page_size, 1, head_dim_k] (BF16/FP16)
 *   - Optional zero-sync in-place new_latent append before split-KV
 *   - Outputs both out [batch, s_q, q_head, head_dim_v] and natural-log softmax_lse
 *     [batch, q_head, s_q], with batch_invariant mode and SplitAllocHook workspace.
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
#include <mma/ldmatrix.cuh>
#include <mma/sm80.cuh>
#include <utils/define.cuh>
#include <utils/device.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace mla_decode_detail {

constexpr int kBH = 16;
constexpr int kBN = 16;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kPStride = 24; // 16 + 8 elems (16B-aligned, bank-conflict-free)
constexpr int kMaxSplitsCap = 32;

DEVICE_FORCEINLINE unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

inline bool ptr_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

template <typename T> __global__ void mla_append_latent_kernel(const MlaDecodeParams p) {
    const int b = blockIdx.x;
    if (b >= p.batch) {
        return;
    }
    const int pos = p.cache_seqlens[b];
    const int logical_page = pos / p.page_size;
    const int slot = pos - logical_page * p.page_size;
    if (pos < 0 || logical_page >= p.max_pages) {
        return;
    }
    const int phys_page = p.page_table[static_cast<int64_t>(b) * p.table_b_stride + logical_page];
    if (phys_page < 0 || phys_page >= p.num_pages) {
        return;
    }

    const T* src = static_cast<const T*>(p.new_k_ptr) + static_cast<int64_t>(b) * p.new_k_b_stride;
    T* dst = static_cast<T*>(const_cast<void*>(p.k_ptr)) +
             (static_cast<int64_t>(phys_page) * p.page_size + slot) * p.head_dim_k;

    const bool vec16 = ((p.head_dim_k & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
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

template <typename T, int kVTile>
__global__ void
mla_with_kvcache_kernel(const MlaDecodeParams p, int v_tiles, int ld, bool q_vec16, bool kv_vec16) {
    static_assert(kVTile % 32 == 0, "kVTile must divide evenly across 4 warps in N8 pairs");
    constexpr int kWarpVCols = kVTile / kWarps;
    constexpr int kWarpN8 = kWarpVCols / 8;

    const int bs_idx = blockIdx.x;
    const int b = bs_idx / p.s_q;
    const int q_pos = bs_idx - b * p.s_q;
    const int hg = blockIdx.y / v_tiles;
    const int vt = blockIdx.y - hg * v_tiles;
    const int split = blockIdx.z;

    const int q_head_start = hg * kBH;
    const int q_head_count = min(kBH, p.q_head - q_head_start);
    const int v_col_start = vt * kVTile;

    const int seq_len = p.cache_seqlens[b] + (p.new_k_ptr != nullptr ? 1 : 0);
    const int total_len = p.is_causal ? max(0, seq_len - (p.s_q - 1 - q_pos)) : seq_len;

    const int tokens_per_split =
        p.num_splits > 1
            ? ((((total_len + p.num_splits - 1) / p.num_splits) + kBN - 1) & ~(kBN - 1))
            : total_len;
    const int kv_start = split * tokens_per_split;
    const int kv_end = min(total_len, kv_start + tokens_per_split);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    if (kv_start >= kv_end) {
        if (p.num_splits > 1) {
            if (vt == 0 && tid < q_head_count) {
                const int h = q_head_start + tid;
                const int64_t slot =
                    (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.num_splits + split;
                p.ml_part[slot * 2] = -FLT_MAX;
                p.ml_part[slot * 2 + 1] = 0.0f;
            }
        } else {
            const int v_cols = min(kVTile, p.head_dim_v - v_col_start);
            const T zero_t = ElemTrait<T>::from_float(0.0f);
            for (int idx = tid; idx < q_head_count * v_cols; idx += kThreads) {
                const int r = idx / v_cols;
                const int c = idx - r * v_cols;
                const int h = q_head_start + r;
                static_cast<T*>(
                    p.o_ptr)[(static_cast<int64_t>(bs_idx) * p.q_head + h) * p.head_dim_v +
                             v_col_start + c] = zero_t;
            }
            if (vt == 0 && tid < q_head_count) {
                const int h = q_head_start + tid;
                p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + q_pos] = -INFINITY;
            }
        }
        return;
    }

    extern __shared__ unsigned char smem_raw[];
    T* sQ = reinterpret_cast<T*>(smem_raw);
    T* sKV = sQ + kBH * ld;
    T* sP = sKV + kBN * ld;
    float* sS = reinterpret_cast<float*>(sP + kBH * kPStride);

    const int qk_dim = p.head_dim_k;
    const int qk_k16 = (qk_dim + 15) & ~15;
    const int pad_cols = max(qk_k16, v_col_start + kVTile);
    const T zero_t = ElemTrait<T>::from_float(0.0f);

    // Stage Q[16, qk_dim] once for the entire KV split (8 threads per row).
    {
        const int row = tid >> 3;
        const int t_in_row = tid & 7;
        T* dst_row = sQ + row * ld;
        if (row < q_head_count) {
            const int h = q_head_start + row;
            const T* src_row =
                static_cast<const T*>(p.q_ptr) + static_cast<int64_t>(b) * p.q_b_stride +
                static_cast<int64_t>(q_pos) * p.q_s_stride + static_cast<int64_t>(h) * p.q_h_stride;
            if (q_vec16) {
                for (int c = t_in_row * 8; c < qk_dim; c += 64) {
                    *reinterpret_cast<uint4*>(dst_row + c) =
                        *reinterpret_cast<const uint4*>(src_row + c);
                }
            } else {
                for (int c = t_in_row; c < qk_dim; c += 8) {
                    dst_row[c] = src_row[c];
                }
            }
            for (int c = qk_dim + t_in_row; c < qk_k16; c += 8) {
                dst_row[c] = zero_t;
            }
        } else {
            for (int c = t_in_row; c < qk_k16; c += 8) {
                dst_row[c] = zero_t;
            }
        }
    }

    SoftmaxState state[2];
    float o_acc[kWarpN8][4];
#pragma unroll
    for (int j = 0; j < kWarpN8; ++j) {
        o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;
    }

    const T* cache_base = static_cast<const T*>(p.k_ptr);
    const int* pt_row = p.page_table + static_cast<int64_t>(b) * p.table_b_stride;
    const float scale_log2 = p.scale * LOG2E;
    const int k_iters = qk_k16 >> 4;
    const int warp_v_col = v_col_start + warp * kWarpVCols;

    for (int kv_base = kv_start; kv_base < kv_end; kv_base += kBN) {
        const int kv_valid = min(kBN, kv_end - kv_base);

        // Stage KV[16, qk_dim] directly from paged storage (8 threads per row).
        {
            const int row = tid >> 3;
            const int t_in_row = tid & 7;
            T* dst_row = sKV + row * ld;
            if (row < kv_valid) {
                const int tok = kv_base + row;
                const int logical_page = tok / p.page_size;
                const int slot = tok - logical_page * p.page_size;
                const int phys_page = pt_row[logical_page];
                const T* src_row =
                    cache_base + (static_cast<int64_t>(phys_page) * p.page_size + slot) * qk_dim;
                if (kv_vec16) {
                    for (int c = t_in_row * 8; c < qk_dim; c += 64) {
                        *reinterpret_cast<uint4*>(dst_row + c) =
                            *reinterpret_cast<const uint4*>(src_row + c);
                    }
                } else {
                    for (int c = t_in_row; c < qk_dim; c += 8) {
                        dst_row[c] = src_row[c];
                    }
                }
                for (int c = qk_dim + t_in_row; c < pad_cols; c += 8) {
                    dst_row[c] = zero_t;
                }
            } else {
                for (int c = t_in_row; c < pad_cols; c += 8) {
                    dst_row[c] = zero_t;
                }
            }
        }
        __syncthreads();

        // QK^T: 4 warps split qk_k16 along K -> partial 16x16 in sS[warp].
        float s_acc[2][4] = {};
        for (int ki = warp; ki < k_iters; ki += kWarps) {
            const int k_off = ki * 16;
            unsigned a_frag[4];
            unsigned b_frag[4];
            ldmatrix_x4_lane<false>(a_frag,
                                    smem_u32(sQ + (lane & 15) * ld + k_off + ((lane >> 4) << 3)));
            const int n_row = ((lane >> 4) << 3) | (lane & 7);
            const int k_col = ((lane >> 3) & 1) << 3;
            ldmatrix_x4_lane<false>(b_frag, smem_u32(sKV + n_row * ld + k_off + k_col));
            mma::WarpMma<T>::fma(s_acc[0], a_frag, &b_frag[0], s_acc[0]);
            mma::WarpMma<T>::fma(s_acc[1], a_frag, &b_frag[2], s_acc[1]);
        }

        float* s_warp = sS + warp * 256;
        s_warp[group * 16 + tid4 * 2] = s_acc[0][0];
        s_warp[group * 16 + tid4 * 2 + 1] = s_acc[0][1];
        s_warp[(group + 8) * 16 + tid4 * 2] = s_acc[0][2];
        s_warp[(group + 8) * 16 + tid4 * 2 + 1] = s_acc[0][3];
        s_warp[group * 16 + 8 + tid4 * 2] = s_acc[1][0];
        s_warp[group * 16 + 8 + tid4 * 2 + 1] = s_acc[1][1];
        s_warp[(group + 8) * 16 + 8 + tid4 * 2] = s_acc[1][2];
        s_warp[(group + 8) * 16 + 8 + tid4 * 2 + 1] = s_acc[1][3];
        __syncthreads();

        // Reduce QK^T across 4 warps, update online softmax, rescale O, stage P -> sP.
#pragma unroll
        for (int r_idx = 0; r_idx < 2; ++r_idx) {
            const int row = group + r_idx * 8;
            const int c0 = tid4 * 2;
            const int c1 = c0 + 1;
            const int c2 = 8 + c0;
            const int c3 = c2 + 1;
            auto load_score = [&](int c) {
                if (c >= kv_valid) {
                    return -FLT_MAX;
                }
                const int idx = row * 16 + c;
                return sS[idx] + sS[256 + idx] + sS[512 + idx] + sS[768 + idx];
            };
            const float v0 = load_score(c0);
            const float v1 = load_score(c1);
            const float v2 = load_score(c2);
            const float v3 = load_score(c3);

            float m_tile = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));

            const float m_old = state[r_idx].m;
            const float m_new = fmaxf(m_old, m_tile);
            const float corr = (m_old == -FLT_MAX) ? 0.0f : exp2f((m_old - m_new) * scale_log2);
            const float scaled_max = softmax_scaled_max(m_new, scale_log2);

            const float p0 = (c0 < kv_valid) ? exp2f(v0 * scale_log2 - scaled_max) : 0.0f;
            const float p1 = (c1 < kv_valid) ? exp2f(v1 * scale_log2 - scaled_max) : 0.0f;
            const float p2 = (c2 < kv_valid) ? exp2f(v2 * scale_log2 - scaled_max) : 0.0f;
            const float p3 = (c3 < kv_valid) ? exp2f(v3 * scale_log2 - scaled_max) : 0.0f;

            const float l_tile = quad_sum(p0 + p1 + p2 + p3);
            state[r_idx].l = state[r_idx].l * corr + l_tile;
            state[r_idx].m = m_new;

            if (warp == 0) {
                T* p_row = sP + row * kPStride;
                p_row[c0] = ElemTrait<T>::from_float(p0);
                p_row[c1] = ElemTrait<T>::from_float(p1);
                p_row[c2] = ElemTrait<T>::from_float(p2);
                p_row[c3] = ElemTrait<T>::from_float(p3);
            }

            if (corr != 1.0f) {
#pragma unroll
                for (int j = 0; j < kWarpN8; ++j) {
                    o_acc[j][2 * r_idx] *= corr;
                    o_acc[j][2 * r_idx + 1] *= corr;
                }
            }
        }
        __syncthreads();

        // PV: each warp accumulates its [16, kWarpVCols] slice reusing sKV in SMEM.
        unsigned p_frag[4];
        ldmatrix_x4_lane<false>(p_frag, smem_u32(sP + (lane & 15) * kPStride + ((lane >> 4) << 3)));
#pragma unroll
        for (int j = 0; j < kWarpN8; j += 2) {
            unsigned v_frag[4];
            const int vc = warp_v_col + j * 8;
            ldmatrix_x4_lane<true>(v_frag,
                                   smem_u32(sKV + (lane & 15) * ld + vc + ((lane >> 4) << 3)));
            mma::WarpMma<T>::fma(o_acc[j], p_frag, &v_frag[0], o_acc[j]);
            mma::WarpMma<T>::fma(o_acc[j + 1], p_frag, &v_frag[2], o_acc[j + 1]);
        }
        __syncthreads();
    }

    // Epilogue: direct normalized store (num_splits == 1) or FP32 partial store.
    if (p.num_splits == 1) {
        auto finalize_row = [&](int r_idx, int row_off) {
            if (row_off >= q_head_count) {
                return;
            }
            const int h = q_head_start + row_off;
            const float sum = state[r_idx].l;
            const bool valid = sum > 1e-20f && state[r_idx].m > -FLT_MAX;
            const float orig_lse = valid ? (state[r_idx].m * p.scale + logf(sum)) : -INFINITY;
            const float inv = valid ? (1.0f / sum) : 0.0f;

            T* row_out = static_cast<T*>(p.o_ptr) +
                         (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.head_dim_v;
#pragma unroll
            for (int j = 0; j < kWarpN8; ++j) {
                const int c0 = warp_v_col + j * 8 + tid4 * 2;
                if (c0 + 1 < p.head_dim_v) {
                    row_out[c0] = ElemTrait<T>::from_float(o_acc[j][2 * r_idx] * inv);
                    row_out[c0 + 1] = ElemTrait<T>::from_float(o_acc[j][2 * r_idx + 1] * inv);
                } else if (c0 < p.head_dim_v) {
                    row_out[c0] = ElemTrait<T>::from_float(o_acc[j][2 * r_idx] * inv);
                }
            }
            if (vt == 0 && warp == 0 && tid4 == 0) {
                p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + q_pos] = orig_lse;
            }
        };
        finalize_row(0, group);
        finalize_row(1, group + 8);
    } else {
#pragma unroll
        for (int j = 0; j < kWarpN8; ++j) {
            const int c0 = warp_v_col + j * 8 + tid4 * 2;
            if (group < q_head_count) {
                const int h = q_head_start + group;
                const int64_t slot =
                    (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.num_splits + split;
                float* row_out = p.o_part + slot * p.head_dim_v;
                if (c0 + 1 < p.head_dim_v) {
                    row_out[c0] = o_acc[j][0];
                    row_out[c0 + 1] = o_acc[j][1];
                } else if (c0 < p.head_dim_v) {
                    row_out[c0] = o_acc[j][0];
                }
            }
            if (group + 8 < q_head_count) {
                const int h = q_head_start + group + 8;
                const int64_t slot =
                    (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.num_splits + split;
                float* row_out = p.o_part + slot * p.head_dim_v;
                if (c0 + 1 < p.head_dim_v) {
                    row_out[c0] = o_acc[j][2];
                    row_out[c0 + 1] = o_acc[j][3];
                } else if (c0 < p.head_dim_v) {
                    row_out[c0] = o_acc[j][2];
                }
            }
        }
        if (vt == 0 && warp == 0 && tid4 == 0) {
            if (group < q_head_count) {
                const int h = q_head_start + group;
                const int64_t slot =
                    (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.num_splits + split;
                p.ml_part[slot * 2] = state[0].m;
                p.ml_part[slot * 2 + 1] = state[0].l;
            }
            if (group + 8 < q_head_count) {
                const int h = q_head_start + group + 8;
                const int64_t slot =
                    (static_cast<int64_t>(bs_idx) * p.q_head + h) * p.num_splits + split;
                p.ml_part[slot * 2] = state[1].m;
                p.ml_part[slot * 2 + 1] = state[1].l;
            }
        }
    }
}

template <typename T> __global__ void mla_split_combine_kernel(const MlaDecodeParams p) {
    const int bs_idx = blockIdx.x;
    const int b = bs_idx / p.s_q;
    const int q_pos = bs_idx - b * p.s_q;
    const int h = blockIdx.y;
    const int col = blockIdx.z * kThreads + threadIdx.x;
    if (col >= p.head_dim_v) {
        return;
    }

    const int64_t bsh = static_cast<int64_t>(bs_idx) * p.q_head + h;
    const float* mlp = p.ml_part + bsh * p.num_splits * 2;
    const float* op = p.o_part + bsh * p.num_splits * p.head_dim_v;
    const float scale_log2 = p.scale * LOG2E;

    SoftmaxState total;
    float acc = 0.0f;
    for (int s = 0; s < p.num_splits; ++s) {
        const SoftmaxState part{mlp[2 * s], mlp[2 * s + 1]};
        if (part.l == 0.0f) {
            continue;
        }
        float alpha, beta;
        merge_softmax(total, part, alpha, beta, scale_log2);
        acc = merge_output(acc, op[static_cast<int64_t>(s) * p.head_dim_v + col], alpha, beta);
    }

    const bool valid = total.l > 1e-20f && total.m > -FLT_MAX;
    const float orig_lse = valid ? (total.m * p.scale + logf(total.l)) : -INFINITY;
    const float inv = valid ? (1.0f / total.l) : 0.0f;
    static_cast<T*>(p.o_ptr)[bsh * p.head_dim_v + col] = ElemTrait<T>::from_float(acc * inv);

    if (col == 0) {
        p.lse_ptr[(static_cast<int64_t>(b) * p.q_head + h) * p.s_q + q_pos] = orig_lse;
    }
}

inline int choose_num_splits(const MlaDecodeParams& p) {
    if (p.batch_invariant || p.batch <= 0 || p.s_q <= 0 || p.q_head <= 0 || p.max_pages <= 1) {
        return 1;
    }
    const int sms = astrai::device_facts().sms;
    if (sms <= 0) {
        return 1;
    }
    const int head_groups = (p.q_head + kBH - 1) / kBH;
    const int base_blocks = p.batch * p.s_q * head_groups;
    const int target_blocks = sms * 2;
    if (base_blocks >= target_blocks) {
        return 1;
    }
    const int desired = (target_blocks + base_blocks - 1) / base_blocks;
    return std::min({desired, p.max_pages, MAX_SPLITS, kMaxSplitsCap});
}

template <typename T, int kVTile> void launch_vtile(const MlaDecodeParams& p, cudaStream_t stream) {
    const int v_tiles = (p.head_dim_v + kVTile - 1) / kVTile;
    const int head_groups = (p.q_head + kBH - 1) / kBH;
    const int qk_k16 = (p.head_dim_k + 15) & ~15;
    const int ld = std::max(qk_k16, v_tiles * kVTile) + 8;
    const size_t smem_bytes = static_cast<size_t>((kBH + kBN) * ld + kBH * kPStride) * sizeof(T) +
                              static_cast<size_t>(kWarps * kBH * kBN) * sizeof(float);

    auto kernel = &mla_with_kvcache_kernel<T, kVTile>;
    if (smem_bytes > 48u * 1024u) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem_bytes)));
    }

    const bool q_vec16 = ((p.head_dim_k & 7) == 0) && ptr_aligned_16(p.q_ptr) &&
                         (p.batch == 1 || (p.q_b_stride & 7) == 0) &&
                         (p.s_q == 1 || (p.q_s_stride & 7) == 0) &&
                         (p.q_head == 1 || (p.q_h_stride & 7) == 0);
    const bool kv_vec16 = ((p.head_dim_k & 7) == 0) && ptr_aligned_16(p.k_ptr);

    const dim3 grid(static_cast<unsigned>(p.batch * p.s_q),
                    static_cast<unsigned>(head_groups * v_tiles),
                    static_cast<unsigned>(p.num_splits));
    kernel<<<grid, kThreads, smem_bytes, stream>>>(p, v_tiles, ld, q_vec16, kv_vec16);
    ASTRAI_LAUNCH_CHECK();
}

template <typename T>
void dispatch_kvcache(MlaDecodeParams& p, cudaStream_t stream, SplitAllocHook alloc) {
    if (p.batch == 0 || p.s_q == 0) {
        return;
    }
    if (p.new_k_ptr != nullptr) {
        mla_append_latent_kernel<T><<<static_cast<unsigned>(p.batch), kThreads, 0, stream>>>(p);
        ASTRAI_LAUNCH_CHECK();
    }

    p.num_splits = choose_num_splits(p);
    alloc.allocate(alloc.ctx, p.num_splits == 1);

    if (p.head_dim_v <= 64) {
        launch_vtile<T, 64>(p, stream);
    } else if (p.head_dim_v <= 128) {
        launch_vtile<T, 128>(p, stream);
    } else if (p.head_dim_v <= 256) {
        launch_vtile<T, 256>(p, stream);
    } else {
        launch_vtile<T, 512>(p, stream);
    }

    if (p.num_splits > 1) {
        const dim3 cgrid(static_cast<unsigned>(p.batch * p.s_q), static_cast<unsigned>(p.q_head),
                         static_cast<unsigned>((p.head_dim_v + kThreads - 1) / kThreads));
        mla_split_combine_kernel<T><<<cgrid, kThreads, 0, stream>>>(p);
        ASTRAI_LAUNCH_CHECK();
    }
}

} // namespace mla_decode_detail
} // namespace astrai::attention
