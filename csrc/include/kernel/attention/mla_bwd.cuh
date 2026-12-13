#pragma once
/*
 * Asymmetric-head-dim FlashMLA dense/varlen backward kernel (pure CUDA, zero Torch).
 *
 * Three-stage FlashAttention-2 Tensor Core (mma.sync.m16n8k16) backward:
 *   1. Preprocess: D_{t,h} = sum_d O_{t,h,d} * dO_{t,h,d} -> delta[h, t] + zero dq_acc.
 *   2. Mainloop: 8 warps (256 threads) arranged 4x2 over (BN=64 KV rows x 2 column halves):
 *      - Each CTA owns (kv_block [64], kv_head, batch) and loops over all Q heads in the GQA
 *        group (zero atomics on dK/dV) and visible Q blocks [32].
 *      - Splitting D_qk and D_vo across 2 warps cuts persistent accumulators in half (80 regs
 *        at D_qk=192, D_vo=128 -> ~128 total regs, 0 stack/spills, 2x warp occupancy on SM).
 *      - dQ = s * sdS @ sK streams 16-col pairs across all 8 warps into FP32 dq_acc.
 *   3. Convert: vectorized cast FP32 dq_acc -> T dq.
 */

#include <cfloat>
#include <cmath>
#include <cstdint>

#include <api/native/attention.h>
#include <api/native/dtype.h>
#include <datatype/element.cuh>
#include <kernel/attention/mla_prefill.cuh>
#include <memory/pipeline.cuh>
#include <mma/ldmatrix.cuh>
#include <mma/mma.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace mla_bwd_detail {

using mla_prefill_detail::aligned16;
using mla_prefill_detail::MlaSwizzle;
using mla_prefill_detail::resolve_seq_bounds;

constexpr int kPreWarps = 4;
constexpr int kPreThreads = kPreWarps * 32;
constexpr int kWarps = 8; // 4 M-warps (16 KV rows each) x 2 N-warps (D/2 cols each)
constexpr int kThreads = kWarps * 32;
constexpr int kBN = 64;
constexpr int kBM = 32;
constexpr int kPStride = kBM + 8; // 40 elems (80B, 16B-aligned)
constexpr int kDStride = kBN + 8; // 72 elems (144B, 16B-aligned)

DEVICE_FORCEINLINE unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

template <typename T, int HeadDimVO> __global__ void mla_bwd_preprocess_kernel(MlaVarlenParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = static_cast<int>(blockIdx.x) * kPreWarps + warp;
    const int h = blockIdx.y;
    if (tok >= p.total_qo) {
        return;
    }

    const T* o_row = static_cast<const T*>(p.o_ptr) + static_cast<int64_t>(tok) * p.o_t_stride +
                     static_cast<int64_t>(h) * p.o_h_stride;
    const T* do_row = static_cast<const T*>(p.do_ptr) + static_cast<int64_t>(tok) * p.do_t_stride +
                      static_cast<int64_t>(h) * p.do_h_stride;

    float sum = 0.0f;
#pragma unroll
    for (int d = lane; d < HeadDimVO; d += 32) {
        sum = fmaf(ElemTrait<T>::to_float(o_row[d]), ElemTrait<T>::to_float(do_row[d]), sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) {
        p.delta_ptr[static_cast<int64_t>(h) * p.total_qo + tok] = sum;
    }
}

template <typename T, int Rows, int D, bool Aligned16>
DEVICE_FORCEINLINE void
load_tile_swizzled(T* dst, const T* base_ptr, int64_t tok_stride, int row0, int max_rows) {
    constexpr int kVec = 8;
    constexpr int kTotal = Rows * D;
    const T zero_t = ElemTrait<T>::from_float(0.0f);
    for (int i = threadIdx.x * kVec; i < kTotal; i += kThreads * kVec) {
        const int r = i / D;
        const int d = i - r * D;
        const int tok = row0 + r;
        const bool valid = tok < max_rows;
        const int off = r * D + MlaSwizzle<D>::col(d, r);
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

template <typename T, int HeadDimQK, int HeadDimVO, bool IsCausal, bool Aligned16>
__global__ void mla_bwd_dkdv_dq_kernel(const MlaVarlenParams p) {
    using Atom = MmaOp<T, T, typename MmaShapeFor<T>::type>;
    constexpr int kQK16 = HeadDimQK / 16;
    constexpr int kVO16 = HeadDimVO / 16;
    constexpr int kQKN8 = HeadDimQK / 8;
    constexpr int kVON8 = HeadDimVO / 8;
    constexpr int kHalfQKN8 = kQKN8 / 2;
    constexpr int kHalfVON8 = kVON8 / 2;
    constexpr int kBM16 = kBM / 16;
    constexpr int kBN16 = kBN / 16;

    const int batch = blockIdx.z;
    int q_start = 0, q_len = 0, k_start = 0, kv_len = 0;
    resolve_seq_bounds(p, batch, q_start, q_len, k_start, kv_len);

    const int kv_block0 = static_cast<int>(blockIdx.x) * kBN;
    if (kv_block0 >= kv_len) {
        return;
    }

    const int kv_head = blockIdx.y;
    const int group_size = p.q_head / p.kv_head;
    const int q_head_base = kv_head * group_size;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int col_pair = tid4 * 2;

    const int warp_m = warp >> 1; // 0..3: 16 KV rows each
    const int warp_n = warp & 1;  // 0..1: half of D_qk / D_vo / kBM

    extern __shared__ unsigned char smem_raw[];
    T* sK = reinterpret_cast<T*>(smem_raw);
    T* sV = sK + kBN * HeadDimQK;
    T* sQ = sV + kBN * HeadDimVO;
    T* sdO = sQ + kBM * HeadDimQK;
    T* sP = sdO + kBM * HeadDimVO;
    T* sdS = sP + kBN * kPStride;
    float* sLSE = reinterpret_cast<float*>(sdS + kBM * kDStride);
    float* sDelta = sLSE + kBM;

    const T* k_base = static_cast<const T*>(p.k_ptr) +
                      static_cast<int64_t>(k_start) * p.k_t_stride +
                      static_cast<int64_t>(kv_head) * p.k_h_stride;
    const T* v_base = static_cast<const T*>(p.v_ptr) +
                      static_cast<int64_t>(k_start) * p.v_t_stride +
                      static_cast<int64_t>(kv_head) * p.v_h_stride;

    load_tile_swizzled<T, kBN, HeadDimQK, Aligned16>(sK, k_base, p.k_t_stride, kv_block0, kv_len);
    load_tile_swizzled<T, kBN, HeadDimVO, Aligned16>(sV, v_base, p.v_t_stride, kv_block0, kv_len);
    if constexpr (Aligned16) {
        astrai::cp_async_commit_group();
        astrai::cp_async_wait_group<0>();
    }
    __syncthreads();

    float dk_acc[kHalfQKN8][4];
#pragma unroll
    for (int n = 0; n < kHalfQKN8; ++n) {
        dk_acc[n][0] = dk_acc[n][1] = dk_acc[n][2] = dk_acc[n][3] = 0.0f;
    }
    float dv_acc[kHalfVON8][4];
#pragma unroll
    for (int n = 0; n < kHalfVON8; ++n) {
        dv_acc[n][0] = dv_acc[n][1] = dv_acc[n][2] = dv_acc[n][3] = 0.0f;
    }

    const int k_row_base = warp_m * 16;
    const int k_local0 = k_row_base + group;
    const int k_local1 = k_local0 + 8;
    const int k_pos0 = kv_block0 + k_local0;
    const int k_pos1 = kv_block0 + k_local1;
    const int q_half_base = warp_n * 16; // warp_n=0 handles q 0..15, warp_n=1 handles q 16..31
    const int dk_col_n0 = warp_n * kHalfQKN8;
    const int dv_col_n0 = warp_n * kHalfVON8;

    // dQ partition across 8 warps: 2 Q-row halves x 4 column stripes (each stride-8 in N8 pairs).
    const int dq_wm = warp >> 2; // 0..1
    const int dq_wn = warp & 3;  // 0..3
    const int q_m0 = dq_wm * 16;

    const int q_min = IsCausal ? max(0, kv_block0 - (kv_len - q_len)) : 0;
    const int q_iter_start = (q_min / kBM) * kBM;
    const float scale_log2 = p.scale * LOG2E;

    for (int g = 0; g < group_size; ++g) {
        const int q_head = q_head_base + g;
        const T* q_base = static_cast<const T*>(p.q_ptr) +
                          static_cast<int64_t>(q_start) * p.q_t_stride +
                          static_cast<int64_t>(q_head) * p.q_h_stride;
        const T* do_base = static_cast<const T*>(p.do_ptr) +
                           static_cast<int64_t>(q_start) * p.do_t_stride +
                           static_cast<int64_t>(q_head) * p.do_h_stride;
        const float* lse_base = p.lse_ptr + static_cast<int64_t>(q_head) * p.total_qo + q_start;
        const float* delta_base = p.delta_ptr + static_cast<int64_t>(q_head) * p.total_qo + q_start;

        for (int q_block0 = q_iter_start; q_block0 < q_len; q_block0 += kBM) {
            load_tile_swizzled<T, kBM, HeadDimQK, Aligned16>(sQ, q_base, p.q_t_stride, q_block0,
                                                             q_len);
            load_tile_swizzled<T, kBM, HeadDimVO, Aligned16>(sdO, do_base, p.do_t_stride, q_block0,
                                                             q_len);
            if constexpr (Aligned16) {
                astrai::cp_async_commit_group();
                astrai::cp_async_wait_group<0>();
            }
            if (tid < kBM) {
                const int qp = q_block0 + tid;
                const float lv = qp < q_len ? lse_base[qp] : 0.0f;
                sLSE[tid] = isfinite(lv) ? lv : 0.0f;
                sDelta[tid] = qp < q_len ? delta_base[qp] : 0.0f;
            }
            __syncthreads();

            // 1) S^T [16, 16] = sK_warp [16, D_qk] @ sQ_half [16, D_qk]^T
            float s_t[2][4] = {};
#pragma unroll
            for (int k = 0; k < kQK16; ++k) {
                unsigned a[4];
                unsigned b[4];
                const int a_row = k_row_base + (lane & 15);
                const int a_col = k * 16 + ((lane >> 4) << 3);
                astrai::ldmatrix_x4_lane<false>(
                    a, smem_u32(sK + a_row * HeadDimQK + MlaSwizzle<HeadDimQK>::col(a_col, a_row)));
                const int b_row = q_half_base + (lane & 7) + ((lane >> 4) << 3);
                const int b_col = k * 16 + (lane & 8);
                astrai::ldmatrix_x4_lane<false>(
                    b, smem_u32(sQ + b_row * HeadDimQK + MlaSwizzle<HeadDimQK>::col(b_col, b_row)));
                Atom::fma(s_t[0], a, b, s_t[0]);
                Atom::fma(s_t[1], a, b + 2, s_t[1]);
            }

            // 2) dP^T [16, 16] = sV_warp [16, D_vo] @ sdO_half [16, D_vo]^T
            float dp_t[2][4] = {};
#pragma unroll
            for (int k = 0; k < kVO16; ++k) {
                unsigned a[4];
                unsigned b[4];
                const int a_row = k_row_base + (lane & 15);
                const int a_col = k * 16 + ((lane >> 4) << 3);
                astrai::ldmatrix_x4_lane<false>(
                    a, smem_u32(sV + a_row * HeadDimVO + MlaSwizzle<HeadDimVO>::col(a_col, a_row)));
                const int b_row = q_half_base + (lane & 7) + ((lane >> 4) << 3);
                const int b_col = k * 16 + (lane & 8);
                astrai::ldmatrix_x4_lane<false>(
                    b,
                    smem_u32(sdO + b_row * HeadDimVO + MlaSwizzle<HeadDimVO>::col(b_col, b_row)));
                Atom::fma(dp_t[0], a, b, dp_t[0]);
                Atom::fma(dp_t[1], a, b + 2, dp_t[1]);
            }

            // 3) Compute P^T -> sP[64][40] and dS -> sdS[32][72]
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int q_local0 = q_half_base + sub * 8 + col_pair;
                const int q_local1 = q_local0 + 1;
                const int q_pos0 = q_block0 + q_local0;
                const int q_pos1 = q_block0 + q_local1;
                const float lse0 = sLSE[q_local0];
                const float lse1 = sLSE[q_local1];
                const float del0 = sDelta[q_local0];
                const float del1 = sDelta[q_local1];

                auto eval_entry = [&](int kp, int qp, float s_val, float dp_val, float lse_v,
                                      float del_v, float& p_out, float& ds_out) {
                    bool valid = (kp < kv_len) && (qp < q_len);
                    if constexpr (IsCausal) {
                        valid = valid && (kp <= qp + kv_len - q_len);
                    }
                    if (valid) {
                        p_out = exp2f(fmaf(s_val, scale_log2, -lse_v * LOG2E));
                        ds_out = p_out * (dp_val - del_v);
                    } else {
                        p_out = 0.0f;
                        ds_out = 0.0f;
                    }
                };

                float p0, p1, p2, p3;
                float ds0, ds1, ds2, ds3;
                eval_entry(k_pos0, q_pos0, s_t[sub][0], dp_t[sub][0], lse0, del0, p0, ds0);
                eval_entry(k_pos0, q_pos1, s_t[sub][1], dp_t[sub][1], lse1, del1, p1, ds1);
                eval_entry(k_pos1, q_pos0, s_t[sub][2], dp_t[sub][2], lse0, del0, p2, ds2);
                eval_entry(k_pos1, q_pos1, s_t[sub][3], dp_t[sub][3], lse1, del1, p3, ds3);

                sP[k_local0 * kPStride + q_local0] = ElemTrait<T>::from_float(p0);
                sP[k_local0 * kPStride + q_local1] = ElemTrait<T>::from_float(p1);
                sP[k_local1 * kPStride + q_local0] = ElemTrait<T>::from_float(p2);
                sP[k_local1 * kPStride + q_local1] = ElemTrait<T>::from_float(p3);

                sdS[q_local0 * kDStride + k_local0] = ElemTrait<T>::from_float(ds0);
                sdS[q_local1 * kDStride + k_local0] = ElemTrait<T>::from_float(ds1);
                sdS[q_local0 * kDStride + k_local1] = ElemTrait<T>::from_float(ds2);
                sdS[q_local1 * kDStride + k_local1] = ElemTrait<T>::from_float(ds3);
            }
            __syncthreads();

            // 4) dV_acc [16, D_vo/2] += sP [16, 32] @ sdO [32, D_vo/2]
#pragma unroll
            for (int kt = 0; kt < kBM16; ++kt) {
                unsigned p_a[4];
                astrai::ldmatrix_x4_lane<false>(
                    p_a, smem_u32(sP + (k_row_base + (lane & 15)) * kPStride + kt * 16 +
                                  ((lane >> 4) << 3)));
                const int row = kt * 16 + (lane & 15);
#pragma unroll
                for (int j = 0; j < kHalfVON8; j += 2) {
                    const int col = (dv_col_n0 + j + (lane >> 4)) * 8;
                    unsigned b[4];
                    astrai::ldmatrix_x4_lane<true>(
                        b, smem_u32(sdO + row * HeadDimVO + MlaSwizzle<HeadDimVO>::col(col, row)));
                    Atom::fma(dv_acc[j], p_a, b, dv_acc[j]);
                    Atom::fma(dv_acc[j + 1], p_a, b + 2, dv_acc[j + 1]);
                }
            }

            // 5) dK_acc [16, D_qk/2] += sdS^T [16, 32] @ sQ [32, D_qk/2]
#pragma unroll
            for (int kt = 0; kt < kBM16; ++kt) {
                unsigned ds_a[4];
                // Transpose load of sdS[kt*16..+16, k_row_base..+16] into [k 0..15, q 0..15]
                // A-frag: lanes 0..7 -> (q0..7, k0..7), 8..15 -> (q0..7, k8..15), lanes 16..23 ->
                // (q8..15, k0..7), 24..31 -> (q8..15, k8..15).
                const int ds_q = kt * 16 + ((lane >> 4) << 3) + (lane & 7);
                const int ds_k = k_row_base + ((lane & 8) ? 8 : 0);
                astrai::ldmatrix_x4_lane<true>(ds_a, smem_u32(sdS + ds_q * kDStride + ds_k));

                const int row = kt * 16 + (lane & 15);
#pragma unroll
                for (int j = 0; j < kHalfQKN8; j += 2) {
                    const int col = (dk_col_n0 + j + (lane >> 4)) * 8;
                    unsigned b[4];
                    astrai::ldmatrix_x4_lane<true>(
                        b, smem_u32(sQ + row * HeadDimQK + MlaSwizzle<HeadDimQK>::col(col, row)));
                    Atom::fma(dk_acc[j], ds_a, b, dk_acc[j]);
                    Atom::fma(dk_acc[j + 1], ds_a, b + 2, dk_acc[j + 1]);
                }
            }

            // 6) dQ [32, D_qk] += s * sdS [32, 64] @ sK [64, D_qk] (8 warps = 2 M x 4 N stripes)
            const int dq_pos0 = q_block0 + q_m0 + group;
            const int dq_pos1 = dq_pos0 + 8;
            float* dq_row0 =
                dq_pos0 < q_len
                    ? (p.dq_acc_ptr +
                       (static_cast<int64_t>(q_start + dq_pos0) * p.q_head + q_head) * HeadDimQK)
                    : nullptr;
            float* dq_row1 =
                dq_pos1 < q_len
                    ? (p.dq_acc_ptr +
                       (static_cast<int64_t>(q_start + dq_pos1) * p.q_head + q_head) * HeadDimQK)
                    : nullptr;

#pragma unroll
            for (int n = dq_wn * 2; n < kQKN8; n += 8) {
                float dq_frag[2][4] = {};
#pragma unroll
                for (int kt = 0; kt < kBN16; ++kt) {
                    unsigned a[4];
                    unsigned b[4];
                    const int ds_row = q_m0 + (lane & 15);
                    const int ds_col = kt * 16 + ((lane >> 4) << 3);
                    astrai::ldmatrix_x4_lane<false>(a, smem_u32(sdS + ds_row * kDStride + ds_col));

                    const int k_row = kt * 16 + (lane & 15);
                    const int k_col = (n + (lane >> 4)) * 8;
                    astrai::ldmatrix_x4_lane<true>(
                        b, smem_u32(sK + k_row * HeadDimQK +
                                    MlaSwizzle<HeadDimQK>::col(k_col, k_row)));
                    Atom::fma(dq_frag[0], a, b, dq_frag[0]);
                    Atom::fma(dq_frag[1], a, b + 2, dq_frag[1]);
                }
                const int d0 = n * 8 + col_pair;
                const int d1 = (n + 1) * 8 + col_pair;
                if (dq_row0) {
                    atomicAdd(&dq_row0[d0], dq_frag[0][0] * p.scale);
                    atomicAdd(&dq_row0[d0 + 1], dq_frag[0][1] * p.scale);
                    atomicAdd(&dq_row0[d1], dq_frag[1][0] * p.scale);
                    atomicAdd(&dq_row0[d1 + 1], dq_frag[1][1] * p.scale);
                }
                if (dq_row1) {
                    atomicAdd(&dq_row1[d0], dq_frag[0][2] * p.scale);
                    atomicAdd(&dq_row1[d0 + 1], dq_frag[0][3] * p.scale);
                    atomicAdd(&dq_row1[d1], dq_frag[1][2] * p.scale);
                    atomicAdd(&dq_row1[d1 + 1], dq_frag[1][3] * p.scale);
                }
            }
            __syncthreads();
        }
    }

    // Store dK (scaled by p.scale) and dV directly to global memory (zero atomics).
    T* dk_head_ptr = static_cast<T*>(p.dk_ptr) + static_cast<int64_t>(kv_head) * p.dk_h_stride;
    T* dv_head_ptr = static_cast<T*>(p.dv_ptr) + static_cast<int64_t>(kv_head) * p.dv_h_stride;

    const int k_pos_arr[2] = {k_pos0, k_pos1};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (k_pos_arr[r] >= kv_len) continue;
        const int g_tok = k_start + k_pos_arr[r];
        T* dk_row = dk_head_ptr + static_cast<int64_t>(g_tok) * p.dk_t_stride;
        T* dv_row = dv_head_ptr + static_cast<int64_t>(g_tok) * p.dv_t_stride;
#pragma unroll
        for (int j = 0; j < kHalfQKN8; ++j) {
            const int d = (dk_col_n0 + j) * 8 + col_pair;
            dk_row[d] = ElemTrait<T>::from_float(dk_acc[j][2 * r] * p.scale);
            dk_row[d + 1] = ElemTrait<T>::from_float(dk_acc[j][2 * r + 1] * p.scale);
        }
#pragma unroll
        for (int j = 0; j < kHalfVON8; ++j) {
            const int d = (dv_col_n0 + j) * 8 + col_pair;
            dv_row[d] = ElemTrait<T>::from_float(dv_acc[j][2 * r]);
            dv_row[d + 1] = ElemTrait<T>::from_float(dv_acc[j][2 * r + 1]);
        }
    }
}

template <typename T, int HeadDimQK> __global__ void mla_bwd_convert_dq_kernel(MlaVarlenParams p) {
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    if (tok >= p.total_qo) {
        return;
    }
    const float* src = p.dq_acc_ptr + (static_cast<int64_t>(tok) * p.q_head + h) * HeadDimQK;
    T* dst = static_cast<T*>(p.dq_ptr) + static_cast<int64_t>(tok) * p.dq_t_stride +
             static_cast<int64_t>(h) * p.dq_h_stride;
    for (int d = threadIdx.x; d < HeadDimQK; d += blockDim.x) {
        dst[d] = ElemTrait<T>::from_float(src[d]);
    }
}

template <int HeadDimQK, int HeadDimVO, typename T>
inline void launch_bwd(const MlaVarlenParams& p, cudaStream_t stream) {
    if (p.total_qo <= 0 || p.total_kv <= 0 || p.batch <= 0) {
        return;
    }

    const size_t dq_acc_bytes =
        static_cast<size_t>(p.total_qo) * p.q_head * HeadDimQK * sizeof(float);
    ASTRAI_CUDA_CHECK(cudaMemsetAsync(p.dq_acc_ptr, 0, dq_acc_bytes, stream));

    const dim3 pre_grid(static_cast<unsigned>((p.total_qo + kPreWarps - 1) / kPreWarps),
                        static_cast<unsigned>(p.q_head));
    mla_bwd_preprocess_kernel<T, HeadDimVO><<<pre_grid, kPreThreads, 0, stream>>>(p);
    ASTRAI_LAUNCH_CHECK();

    const int kv_blocks = (p.max_seqlen_kv + kBN - 1) / kBN;
    if (kv_blocks > 0) {
        const size_t smem_bytes = static_cast<size_t>((kBN + kBM) * (HeadDimQK + HeadDimVO) +
                                                      kBN * kPStride + kBM * kDStride) *
                                      sizeof(T) +
                                  static_cast<size_t>(2 * kBM) * sizeof(float);
        const bool vec16 = aligned16(p.q_ptr, p.q_t_stride, p.q_h_stride) &&
                           aligned16(p.k_ptr, p.k_t_stride, p.k_h_stride) &&
                           aligned16(p.v_ptr, p.v_t_stride, p.v_h_stride) &&
                           aligned16(p.do_ptr, p.do_t_stride, p.do_h_stride);
        const dim3 bwd_grid(static_cast<unsigned>(kv_blocks), static_cast<unsigned>(p.kv_head),
                            static_cast<unsigned>(p.batch));
        auto launch_k = [&](auto kernel) {
            if (smem_bytes > 48u * 1024u) {
                ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(kernel,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(smem_bytes)));
            }
            kernel<<<bwd_grid, kThreads, smem_bytes, stream>>>(p);
        };
        if (p.is_causal) {
            if (vec16) {
                launch_k(&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, true, true>);
            } else {
                launch_k(&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, true, false>);
            }
        } else {
            if (vec16) {
                launch_k(&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, false, true>);
            } else {
                launch_k(&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, false, false>);
            }
        }
        ASTRAI_LAUNCH_CHECK();
    }

    const dim3 cvt_grid(static_cast<unsigned>(p.total_qo), static_cast<unsigned>(p.q_head));
    mla_bwd_convert_dq_kernel<T, HeadDimQK><<<cvt_grid, kPreThreads, 0, stream>>>(p);
    ASTRAI_LAUNCH_CHECK();
}

} // namespace mla_bwd_detail
} // namespace astrai::attention
