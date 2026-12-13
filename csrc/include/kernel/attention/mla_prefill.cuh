#pragma once
/*
 * Asymmetric-head-dim FlashMLA dense/varlen prefill forward kernel (pure CUDA, zero Torch).
 *
 * Supports independent (HeadDimQK, HeadDimVO) pairs (e.g. (192, 128), (128, 128), (128, 64),
 * (96, 64), (64, 64)) with MHA and GQA, varlen or fixed-length batches, bottom-right causal
 * masking, arbitrary outer strides (zero-copy qkvpacked/kvpacked views), and natural-log LSE
 * output in FlashMLA's [q_head, total_qo] layout (stride(0) == 1 on [total_qo, q_head]).
 */

#include <cfloat>
#include <cmath>
#include <cstdint>

#include <api/native/attention.h>
#include <api/native/dtype.h>
#include <arith/softmax.cuh>
#include <datatype/element.cuh>
#include <memory/pipeline.cuh>
#include <mma/ldmatrix.cuh>
#include <mma/mma.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace mla_prefill_detail {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kBM = 64; // 4 warps * 16 Q rows
constexpr int kBN = 32; // 32 KV tokens per tile
constexpr int kStages = 2;

/* Block-local XOR swizzle: bijective inside each 64-elem (or 32-elem) chunk, no padding needed. */
template <int D> struct MlaSwizzle {
    static_assert(D >= 32 && D % 32 == 0, "MlaSwizzle requires D to be a multiple of 32");
    static constexpr int kMask = (D % 64 == 0) ? 7 : 3;
    static DEVICE_FORCEINLINE int col(int d, int row) {
        return (((d >> 3) ^ (row & kMask)) << 3) | (d & 7);
    }
};

inline bool aligned16(const void* ptr, int64_t s0, int64_t s1) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u && ((s0 & 7) == 0) && ((s1 & 7) == 0);
}

DEVICE_FORCEINLINE void resolve_seq_bounds(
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

template <typename T, int D, bool Aligned16>
DEVICE_FORCEINLINE void
load_kv_tile(T* dst_buf, const T* base_ptr, int64_t tok_stride, int kv0, int kv_len) {
    constexpr int kVec = 8; // 16 bytes
    constexpr int kTotal = kBN * D;
    const T zero_t = ElemTrait<T>::from_float(0.0f);
#pragma unroll
    for (int i = threadIdx.x * kVec; i < kTotal; i += kThreads * kVec) {
        const int r = i / D;
        const int d = i - r * D;
        const int tok = kv0 + r;
        const bool valid = tok < kv_len;
        const int off = r * D + MlaSwizzle<D>::col(d, r);
        const T* src = base_ptr + static_cast<int64_t>(valid ? tok : 0) * tok_stride + d;
        if constexpr (Aligned16) {
            astrai::cp_async<16>(&dst_buf[off], src, valid);
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                dst_buf[off + j] = valid ? src[j] : zero_t;
            }
        }
    }
}

template <typename T, int HeadDimQK, int HeadDimVO, bool IsCausal, bool Aligned16>
__global__ void mla_varlen_fwd_kernel(const MlaVarlenParams p) {
    using Atom = MmaOp<T, T, typename MmaShapeFor<T>::type>;
    constexpr int kQK16 = HeadDimQK / 16;
    constexpr int kVN8 = HeadDimVO / 8;
    constexpr int kBN8 = kBN / 8;
    constexpr int kBN16 = kBN / 16;

    const int batch = blockIdx.z;
    int q_start = 0, q_len = 0, k_start = 0, kv_len = 0;
    resolve_seq_bounds(p, batch, q_start, q_len, k_start, kv_len);

    const int q_tile = IsCausal ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int q_block0 = q_tile * kBM;
    if (q_block0 >= q_len) {
        return;
    }

    const int q_head = blockIdx.y;
    const int kv_head = q_head / (p.q_head / p.kv_head);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int col_pair = tid4 * 2;

    const int warp_q0 = q_block0 + warp * 16;
    const int q_pos[2] = {warp_q0 + group, warp_q0 + group + 8};
    const bool q_valid[2] = {q_pos[0] < q_len, q_pos[1] < q_len};

    // Visible key upper bound (bottom-right causal alignment: k <= q + kv_len - q_len).
    auto visible_end = [&](int qp) -> int {
        if constexpr (IsCausal) {
            return max(0, min(kv_len, qp + kv_len - q_len + 1));
        }
        return kv_len;
    };

    const int row_end[2] = {q_valid[0] ? visible_end(q_pos[0]) : 0,
                            q_valid[1] ? visible_end(q_pos[1]) : 0};
    const int block_q_last = min(q_len - 1, q_block0 + kBM - 1);
    const int block_kv_end = visible_end(block_q_last);
    const int num_tiles = (block_kv_end + kBN - 1) / kBN;

    if (num_tiles <= 0) {
        const T zero_t = ElemTrait<T>::from_float(0.0f);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (!q_valid[r]) continue;
            const int g_tok = q_start + q_pos[r];
            T* o_row = static_cast<T*>(p.o_ptr) + static_cast<int64_t>(g_tok) * p.o_t_stride +
                       static_cast<int64_t>(q_head) * p.o_h_stride;
#pragma unroll
            for (int n = 0; n < kVN8; ++n) {
                const int d = n * 8 + col_pair;
                o_row[d] = zero_t;
                o_row[d + 1] = zero_t;
            }
            if (tid4 == 0) {
                p.lse_ptr[static_cast<int64_t>(q_head) * p.total_qo + g_tok] = -INFINITY;
            }
        }
        return;
    }

    // Load Q fragment directly into registers (held across the entire KV loop).
    auto load_raw2 = [](const T* ptr) -> unsigned {
        const auto* u16 = reinterpret_cast<const uint16_t*>(ptr);
        return static_cast<unsigned>(u16[0]) | (static_cast<unsigned>(u16[1]) << 16);
    };
    unsigned q_frag[kQK16][4];
    const T* q_head_ptr =
        static_cast<const T*>(p.q_ptr) + static_cast<int64_t>(q_head) * p.q_h_stride;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const T* row_ptr =
            q_valid[r] ? (q_head_ptr + static_cast<int64_t>(q_start + q_pos[r]) * p.q_t_stride)
                       : nullptr;
#pragma unroll
        for (int k = 0; k < kQK16; ++k) {
            const int d = k * 16 + col_pair;
            if (q_valid[r]) {
                q_frag[k][r] = load_raw2(row_ptr + d);
                q_frag[k][r + 2] = load_raw2(row_ptr + d + 8);
            } else {
                q_frag[k][r] = 0u;
                q_frag[k][r + 2] = 0u;
            }
        }
    }

    __shared__ alignas(16) T sK[kStages * kBN * HeadDimQK];
    __shared__ alignas(16) T sV[kStages * kBN * HeadDimVO];

    const T* k_base = static_cast<const T*>(p.k_ptr) +
                      static_cast<int64_t>(k_start) * p.k_t_stride +
                      static_cast<int64_t>(kv_head) * p.k_h_stride;
    const T* v_base = static_cast<const T*>(p.v_ptr) +
                      static_cast<int64_t>(k_start) * p.v_t_stride +
                      static_cast<int64_t>(kv_head) * p.v_h_stride;

    const int warp_kv_end = visible_end(min(q_len - 1, warp_q0 + 15));
    const int full_tiles = visible_end(q_block0) / kBN;
    const float scale_log2 = p.scale * LOG2E;

    SoftmaxState state[2];
    float o_acc[kVN8][4];
#pragma unroll
    for (int n = 0; n < kVN8; ++n) {
        o_acc[n][0] = o_acc[n][1] = o_acc[n][2] = o_acc[n][3] = 0.0f;
    }

    auto issue_load = [&](int ti, int buf) {
        load_kv_tile<T, HeadDimQK, Aligned16>(sK + buf * kBN * HeadDimQK, k_base, p.k_t_stride,
                                              ti * kBN, kv_len);
        load_kv_tile<T, HeadDimVO, Aligned16>(sV + buf * kBN * HeadDimVO, v_base, p.v_t_stride,
                                              ti * kBN, kv_len);
        if constexpr (Aligned16) {
            astrai::cp_async_commit_group();
        }
    };

    issue_load(0, 0);
    for (int ti = 0; ti < num_tiles; ++ti) {
        const int buf = ti & 1;
        if constexpr (Aligned16) {
            astrai::cp_async_wait_group<0>();
        }
        __syncthreads();
        if (ti + 1 < num_tiles) {
            issue_load(ti + 1, (ti + 1) & 1);
        }

        const int kv0 = ti * kBN;
        if (kv0 < warp_kv_end) {
            const T* bK = sK + buf * kBN * HeadDimQK;
            const T* bV = sV + buf * kBN * HeadDimVO;

            float scores[kBN8][4];
#pragma unroll
            for (int n = 0; n < kBN8; n += 2) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    scores[n][c] = 0.0f;
                    scores[n + 1][c] = 0.0f;
                }
                const int k_row = n * 8 + (lane & 7) + ((lane >> 4) << 3);
#pragma unroll
                for (int k = 0; k < kQK16; ++k) {
                    const int d_col = k * 16 + (lane & 8);
                    unsigned b[4];
                    const int off = k_row * HeadDimQK + MlaSwizzle<HeadDimQK>::col(d_col, k_row);
                    astrai::ldmatrix_x4_lane<false>(b, __cvta_generic_to_shared(bK + off));
                    Atom::fma(scores[n], q_frag[k], b, scores[n]);
                    Atom::fma(scores[n + 1], q_frag[k], b + 2, scores[n + 1]);
                }
            }

            if (ti >= full_tiles) {
#pragma unroll
                for (int n = 0; n < kBN8; ++n) {
                    const int k0 = kv0 + n * 8 + col_pair;
                    const int k1 = k0 + 1;
                    if (k0 >= row_end[0]) scores[n][0] = -FLT_MAX;
                    if (k1 >= row_end[0]) scores[n][1] = -FLT_MAX;
                    if (k0 >= row_end[1]) scores[n][2] = -FLT_MAX;
                    if (k1 >= row_end[1]) scores[n][3] = -FLT_MAX;
                }
            }

#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float m_tile = -FLT_MAX;
#pragma unroll
                for (int n = 0; n < kBN8; ++n) {
                    m_tile = fmaxf(m_tile, fmaxf(scores[n][2 * r], scores[n][2 * r + 1]));
                }
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));

                const float m_old = state[r].m;
                const float m_new = fmaxf(m_old, m_tile);
                const bool has_valid = m_new > -FLT_MAX;
                const float corr =
                    (!has_valid || m_old == -FLT_MAX) ? 0.0f : exp2f((m_old - m_new) * scale_log2);
                const float scaled_max = has_valid ? softmax_scaled_max(m_new, scale_log2) : 0.0f;

                float l_local = 0.0f;
#pragma unroll
                for (int n = 0; n < kBN8; ++n) {
                    const float s0 = scores[n][2 * r];
                    const float s1 = scores[n][2 * r + 1];
                    const float p0 =
                        (has_valid && s0 > -FLT_MAX) ? exp2f(s0 * scale_log2 - scaled_max) : 0.0f;
                    const float p1 =
                        (has_valid && s1 > -FLT_MAX) ? exp2f(s1 * scale_log2 - scaled_max) : 0.0f;
                    scores[n][2 * r] = p0;
                    scores[n][2 * r + 1] = p1;
                    l_local += p0 + p1;
                }
                const float l_tile = quad_sum(l_local);
                if (has_valid) {
                    state[r].l = state[r].l * corr + l_tile;
                    state[r].m = m_new;
                    if (corr != 1.0f) {
#pragma unroll
                        for (int n = 0; n < kVN8; ++n) {
                            o_acc[n][2 * r] *= corr;
                            o_acc[n][2 * r + 1] *= corr;
                        }
                    }
                }
            }

#pragma unroll
            for (int kt = 0; kt < kBN16; ++kt) {
                unsigned pa[4];
                pa[0] = ElemTrait<T>::pack2(scores[2 * kt][0], scores[2 * kt][1]);
                pa[1] = ElemTrait<T>::pack2(scores[2 * kt][2], scores[2 * kt][3]);
                pa[2] = ElemTrait<T>::pack2(scores[2 * kt + 1][0], scores[2 * kt + 1][1]);
                pa[3] = ElemTrait<T>::pack2(scores[2 * kt + 1][2], scores[2 * kt + 1][3]);
                const int v_row = kt * 16 + (lane & 15);
#pragma unroll
                for (int n = 0; n < kVN8; n += 2) {
                    const int v_col = (n + (lane >> 4)) * 8;
                    unsigned b[4];
                    const int off = v_row * HeadDimVO + MlaSwizzle<HeadDimVO>::col(v_col, v_row);
                    astrai::ldmatrix_x4_lane<true>(b, __cvta_generic_to_shared(bV + off));
                    Atom::fma(o_acc[n], pa, b, o_acc[n]);
                    Atom::fma(o_acc[n + 1], pa, b + 2, o_acc[n + 1]);
                }
            }
        }
    }

    // Epilogue: normalize O and store natural-log LSE [q_head, total_qo].
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!q_valid[r]) continue;
        const int g_tok = q_start + q_pos[r];
        T* o_row = static_cast<T*>(p.o_ptr) + static_cast<int64_t>(g_tok) * p.o_t_stride +
                   static_cast<int64_t>(q_head) * p.o_h_stride;
        const float sum = state[r].l;
        const float inv = sum > 1e-20f ? 1.0f / sum : 0.0f;
#pragma unroll
        for (int n = 0; n < kVN8; ++n) {
            const int d = n * 8 + col_pair;
            o_row[d] = ElemTrait<T>::from_float(o_acc[n][2 * r] * inv);
            o_row[d + 1] = ElemTrait<T>::from_float(o_acc[n][2 * r + 1] * inv);
        }
        if (tid4 == 0) {
            p.lse_ptr[static_cast<int64_t>(q_head) * p.total_qo + g_tok] =
                (sum > 0.0f && state[r].m > -FLT_MAX) ? (state[r].m * p.scale + logf(sum))
                                                      : -INFINITY;
        }
    }
}

template <int HeadDimQK, int HeadDimVO, typename T>
inline void launch_fwd(const MlaVarlenParams& p, cudaStream_t stream) {
    const int q_blocks = (p.max_seqlen_qo + kBM - 1) / kBM;
    if (q_blocks <= 0 || p.q_head <= 0 || p.batch <= 0) {
        return;
    }
    const bool vec16 = aligned16(p.k_ptr, p.k_t_stride, p.k_h_stride) &&
                       aligned16(p.v_ptr, p.v_t_stride, p.v_h_stride);
    const dim3 grid(static_cast<unsigned>(q_blocks), static_cast<unsigned>(p.q_head),
                    static_cast<unsigned>(p.batch));
    if (p.is_causal) {
        if (vec16) {
            mla_varlen_fwd_kernel<T, HeadDimQK, HeadDimVO, true, true>
                <<<grid, kThreads, 0, stream>>>(p);
        } else {
            mla_varlen_fwd_kernel<T, HeadDimQK, HeadDimVO, true, false>
                <<<grid, kThreads, 0, stream>>>(p);
        }
    } else {
        if (vec16) {
            mla_varlen_fwd_kernel<T, HeadDimQK, HeadDimVO, false, true>
                <<<grid, kThreads, 0, stream>>>(p);
        } else {
            mla_varlen_fwd_kernel<T, HeadDimQK, HeadDimVO, false, false>
                <<<grid, kThreads, 0, stream>>>(p);
        }
    }
    ASTRAI_LAUNCH_CHECK();
}

} // namespace mla_prefill_detail
} // namespace astrai::attention
