#pragma once
/*
 * Asymmetric-head-dim FlashMLA dense/varlen backward kernel (pure CUDA, zero Torch).
 *
 * Three-stage FlashAttention-2 Tensor Core (mma.sync.m16n8k16) backward sharing AstrAI's
 * common.cuh primitives (SharedTileLayout, ensure_dynamic_smem, load_swizzled_tile,
 * resolve_mla_seq_bounds):
 *   1. Preprocess: vectorized D_{t,h} = sum_d O_{t,h,d} * dO_{t,h,d} -> delta[h, t].
 *   2. Mainloop: 8 warps (4 M-warps x 2 N-warps) over BN=64 KV rows x BM=64 Q rows:
 *      - Wave-balanced causal grid (kv_head * batch, kv_blocks) launches heaviest kv_block=0
 *        across all (batch, kv_head) in Wave 1 (eliminates GQA tail-wave stragglers).
 *      - Zero-extra-SMEM cp.async overlap: next tile's sQ/sdO/sLSE/sDelta prefetch runs
 *        concurrently with Step 6 dQ MMA + staggered-order atomicAdd (eliminates L2 contention).
 *      - Swizzled zero-padding sP[64,64] (packed 32-bit stores) and sdS[64,64] keep peak SMEM
 *        at 96.5 KB for (192,128) (<= 99 KB opt-in on SM86/89/120).
 *   3. Convert: vectorized float4 -> pack2 cast of (p.scale * dq_acc) -> dq (4 tokens/CTA).
 */

#include <cfloat>
#include <cmath>
#include <cstdint>

#include <api/native/attention.h>
#include <api/native/dtype.h>
#include <datatype/element.cuh>
#include <kernel/attention/common.cuh>
#include <memory/pipeline.cuh>
#include <mma/ldmatrix.cuh>
#include <mma/mma.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace mla_bwd_detail {

constexpr int kPreWarps = 4;
constexpr int kPreThreads = kPreWarps * 32;
constexpr int kWarps = 8; // 4 M-warps (16 rows each) x 2 N-warps (D/2 cols each)
constexpr int kThreads = kWarps * 32;
constexpr int kBN = 64;
constexpr int kBM = 64;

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
    const bool vec4 = ((reinterpret_cast<uintptr_t>(o_row) |
                        reinterpret_cast<uintptr_t>(do_row)) &
                       7u) == 0u;
    if (vec4) {
        constexpr int kVec4 = HeadDimVO / 4;
        const auto* o4 = reinterpret_cast<const uint2*>(o_row);
        const auto* do4 = reinterpret_cast<const uint2*>(do_row);
#pragma unroll
        for (int i = lane; i < kVec4; i += 32) {
            const uint2 ov = o4[i];
            const uint2 dv = do4[i];
            const T* ot = reinterpret_cast<const T*>(&ov);
            const T* dt = reinterpret_cast<const T*>(&dv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sum = fmaf(ElemTrait<T>::to_float(ot[k]), ElemTrait<T>::to_float(dt[k]), sum);
            }
        }
    } else {
#pragma unroll
        for (int d = lane; d < HeadDimVO; d += 32) {
            sum = fmaf(ElemTrait<T>::to_float(o_row[d]), ElemTrait<T>::to_float(do_row[d]), sum);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) {
        p.delta_ptr[static_cast<int64_t>(h) * p.total_qo + tok] = sum;
    }
}

DEVICE_FORCEINLINE void atomic_add_f32x2(float* addr, float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" ::"l"(addr), "f"(a), "f"(b)
                 : "memory");
#else
    atomicAdd(addr, a);
    atomicAdd(addr + 1, b);
#endif
}

template <typename T, int HeadDimQK, int HeadDimVO, bool IsCausal, bool Aligned16>
__global__ void __launch_bounds__(kThreads, 1)
mla_bwd_dkdv_dq_kernel(const MlaVarlenParams p, bool wave_y) {
    using Atom = MmaOp<T, T, typename MmaShapeFor<T>::type>;
    constexpr int kQK16 = HeadDimQK / 16;
    constexpr int kVO16 = HeadDimVO / 16;
    constexpr int kQKN8 = HeadDimQK / 8;
    constexpr int kVON8 = HeadDimVO / 8;
    constexpr int kHalfQKN8 = kQKN8 / 2;
    constexpr int kHalfVON8 = kVON8 / 2;
    constexpr int kBM16 = kBM / 16;
    constexpr int kBN16 = kBN / 16;
    constexpr int kSubN8 = (kBM / 2) / 8; // 4 N8 tiles per warp_n (32 Q cols)

    int kv_tile, kv_head, batch;
    if (wave_y) {
        const int bk = static_cast<int>(blockIdx.x);
        batch = bk / p.kv_head;
        kv_head = bk - batch * p.kv_head;
        kv_tile = static_cast<int>(blockIdx.y);
    } else {
        kv_tile = static_cast<int>(blockIdx.x);
        kv_head = static_cast<int>(blockIdx.y);
        batch = static_cast<int>(blockIdx.z);
    }

    int q_start = 0, q_len = 0, k_start = 0, kv_len = 0;
    resolve_mla_seq_bounds(p, batch, q_start, q_len, k_start, kv_len);

    const int kv_block0 = kv_tile * kBN;
    if (kv_block0 >= kv_len) {
        return;
    }

    const int group_size = p.q_head / p.kv_head;
    const int q_head_base = kv_head * group_size;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int col_pair = tid4 * 2;

    const int warp_m = warp >> 1; // 0..3: 16 rows each
    const int warp_n = warp & 1;  // 0..1: half of D_qk / D_vo / kBM

    extern __shared__ unsigned char smem_raw[];
    T* sK = reinterpret_cast<T*>(smem_raw);
    T* sV = sK + kBN * HeadDimQK;
    T* sQ = sV + kBN * HeadDimVO;
    T* sdO = sQ + kBM * HeadDimQK;
    T* sP = sdO + kBM * HeadDimVO;
    T* sdS = sP + kBN * kBM;
    float* sLSE = reinterpret_cast<float*>(sdS + kBM * kBN);
    float* sDelta = sLSE + kBM;

    const T* k_base = static_cast<const T*>(p.k_ptr) +
                      static_cast<int64_t>(k_start) * p.k_t_stride +
                      static_cast<int64_t>(kv_head) * p.k_h_stride;
    const T* v_base = static_cast<const T*>(p.v_ptr) +
                      static_cast<int64_t>(k_start) * p.v_t_stride +
                      static_cast<int64_t>(kv_head) * p.v_h_stride;

    load_swizzled_tile<T, kBN, HeadDimQK, kThreads, Aligned16>(sK, k_base, p.k_t_stride, kv_block0,
                                                               kv_len);
    load_swizzled_tile<T, kBN, HeadDimVO, kThreads, Aligned16>(sV, v_base, p.v_t_stride, kv_block0,
                                                               kv_len);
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
    const int q_half_base = warp_n * (kBM / 2); // warp_n=0: q 0..31, warp_n=1: q 32..63
    const int dk_col_n0 = warp_n * kHalfQKN8;
    const int dv_col_n0 = warp_n * kHalfVON8;

    const int q_min = IsCausal ? max(0, kv_block0 - (kv_len - q_len)) : 0;
    const int q_iter_start = (q_min / kBM) * kBM;
    const int q_num_blocks = (q_len > q_iter_start) ? ((q_len - q_iter_start + kBM - 1) / kBM) : 0;
    const int total_steps = group_size * q_num_blocks;
    const int kv_rot = (q_num_blocks > 0) ? (kv_tile % q_num_blocks) : 0;
    const float scale_log2 = p.scale * LOG2E;

    auto resolve_step = [&](int step, int& q_head, int& q_block0) {
        const int g = step / q_num_blocks;
        const int local_q = step - g * q_num_blocks;
        int rot_q = local_q + kv_rot;
        if (rot_q >= q_num_blocks) rot_q -= q_num_blocks;
        q_head = q_head_base + g;
        q_block0 = q_iter_start + rot_q * kBM;
    };

    auto issue_q_do_load = [&](int step) {
        int q_head, q_block0;
        resolve_step(step, q_head, q_block0);
        const T* q_base = static_cast<const T*>(p.q_ptr) +
                          static_cast<int64_t>(q_start) * p.q_t_stride +
                          static_cast<int64_t>(q_head) * p.q_h_stride;
        const T* do_base = static_cast<const T*>(p.do_ptr) +
                           static_cast<int64_t>(q_start) * p.do_t_stride +
                           static_cast<int64_t>(q_head) * p.do_h_stride;
        load_swizzled_tile<T, kBM, HeadDimQK, kThreads, Aligned16>(sQ, q_base, p.q_t_stride,
                                                                   q_block0, q_len);
        load_swizzled_tile<T, kBM, HeadDimVO, kThreads, Aligned16>(sdO, do_base, p.do_t_stride,
                                                                   q_block0, q_len);
        if constexpr (Aligned16) {
            astrai::cp_async_commit_group();
        }
        if (tid < kBM) {
            const int qp = q_block0 + tid;
            const float* lse_base = p.lse_ptr + static_cast<int64_t>(q_head) * p.total_qo + q_start;
            const float* delta_base =
                p.delta_ptr + static_cast<int64_t>(q_head) * p.total_qo + q_start;
            const float lv = qp < q_len ? lse_base[qp] : 0.0f;
            sLSE[tid] = isfinite(lv) ? (lv * LOG2E) : 0.0f;
            sDelta[tid] = qp < q_len ? delta_base[qp] : 0.0f;
        }
    };

    if (total_steps > 0) {
        issue_q_do_load(0);
    }

    for (int step = 0; step < total_steps; ++step) {
        int q_head, q_block0;
        resolve_step(step, q_head, q_block0);

        if constexpr (Aligned16) {
            astrai::cp_async_wait_group<0>();
        }
        __syncthreads();

        // 1) S^T [16, 32] = sK_warp [16, D_qk] @ sQ_half [32, D_qk]^T (reuses sK fragment 2x)
        float s_t[kSubN8][4] = {};
#pragma unroll
        for (int k = 0; k < kQK16; ++k) {
            unsigned a[4];
            const int a_row = k_row_base + (lane & 15);
            const int a_col = k * 16 + ((lane >> 4) << 3);
            astrai::ldmatrix_x4_lane<false>(
                a, smem_u32(sK + a_row * HeadDimQK +
                            SharedTileLayout<HeadDimQK>::column(a_col, a_row)));
#pragma unroll
            for (int sub = 0; sub < kSubN8; sub += 2) {
                unsigned b[4];
                const int b_row = q_half_base + sub * 8 + (lane & 7) + ((lane >> 4) << 3);
                const int b_col = k * 16 + (lane & 8);
                astrai::ldmatrix_x4_lane<false>(
                    b, smem_u32(sQ + b_row * HeadDimQK +
                                SharedTileLayout<HeadDimQK>::column(b_col, b_row)));
                Atom::fma(s_t[sub], a, b, s_t[sub]);
                Atom::fma(s_t[sub + 1], a, b + 2, s_t[sub + 1]);
            }
        }

        // 2) dP^T [16, 32] = sV_warp [16, D_vo] @ sdO_half [32, D_vo]^T (reuses sV fragment 2x)
        float dp_t[kSubN8][4] = {};
#pragma unroll
        for (int k = 0; k < kVO16; ++k) {
            unsigned a[4];
            const int a_row = k_row_base + (lane & 15);
            const int a_col = k * 16 + ((lane >> 4) << 3);
            astrai::ldmatrix_x4_lane<false>(
                a, smem_u32(sV + a_row * HeadDimVO +
                            SharedTileLayout<HeadDimVO>::column(a_col, a_row)));
#pragma unroll
            for (int sub = 0; sub < kSubN8; sub += 2) {
                unsigned b[4];
                const int b_row = q_half_base + sub * 8 + (lane & 7) + ((lane >> 4) << 3);
                const int b_col = k * 16 + (lane & 8);
                astrai::ldmatrix_x4_lane<false>(
                    b, smem_u32(sdO + b_row * HeadDimVO +
                                SharedTileLayout<HeadDimVO>::column(b_col, b_row)));
                Atom::fma(dp_t[sub], a, b, dp_t[sub]);
                Atom::fma(dp_t[sub + 1], a, b + 2, dp_t[sub + 1]);
            }
        }

        // 3) Compute P^T -> swizzled sP[64][64] (packed 32-bit) & dS -> swizzled sdS[64][64]
        const bool full_tile = (kv_block0 + kBN <= kv_len) && (q_block0 + kBM <= q_len) &&
                               (!IsCausal || (kv_block0 + kBN - 1 <= q_block0 + kv_len - q_len));
#pragma unroll
        for (int sub = 0; sub < kSubN8; ++sub) {
            const int q_local0 = q_half_base + sub * 8 + col_pair;
            const int q_local1 = q_local0 + 1;
            const float lse0 = sLSE[q_local0];
            const float lse1 = sLSE[q_local1];
            const float del0 = sDelta[q_local0];
            const float del1 = sDelta[q_local1];

            float p0, p1, p2, p3;
            float ds0, ds1, ds2, ds3;
            if (full_tile) {
                p0 = exp2f(fmaf(s_t[sub][0], scale_log2, -lse0));
                ds0 = p0 * (dp_t[sub][0] - del0);
                p1 = exp2f(fmaf(s_t[sub][1], scale_log2, -lse1));
                ds1 = p1 * (dp_t[sub][1] - del1);
                p2 = exp2f(fmaf(s_t[sub][2], scale_log2, -lse0));
                ds2 = p2 * (dp_t[sub][2] - del0);
                p3 = exp2f(fmaf(s_t[sub][3], scale_log2, -lse1));
                ds3 = p3 * (dp_t[sub][3] - del1);
            } else {
                const int q_pos0 = q_block0 + q_local0;
                const int q_pos1 = q_block0 + q_local1;
                auto eval_entry = [&](int kp, int qp, float s_val, float dp_val, float lse_v,
                                      float del_v, float& p_out, float& ds_out) {
                    bool valid = (kp < kv_len) && (qp < q_len);
                    if constexpr (IsCausal) {
                        valid = valid && (kp <= qp + kv_len - q_len);
                    }
                    if (valid) {
                        p_out = exp2f(fmaf(s_val, scale_log2, -lse_v));
                        ds_out = p_out * (dp_val - del_v);
                    } else {
                        p_out = 0.0f;
                        ds_out = 0.0f;
                    }
                };
                eval_entry(k_pos0, q_pos0, s_t[sub][0], dp_t[sub][0], lse0, del0, p0, ds0);
                eval_entry(k_pos0, q_pos1, s_t[sub][1], dp_t[sub][1], lse1, del1, p1, ds1);
                eval_entry(k_pos1, q_pos0, s_t[sub][2], dp_t[sub][2], lse0, del0, p2, ds2);
                eval_entry(k_pos1, q_pos1, s_t[sub][3], dp_t[sub][3], lse1, del1, p3, ds3);
            }

            *reinterpret_cast<unsigned*>(sP + k_local0 * kBM +
                                         SharedTileLayout<kBM>::column(q_local0, k_local0)) =
                ElemTrait<T>::pack2(p0, p1);
            *reinterpret_cast<unsigned*>(sP + k_local1 * kBM +
                                         SharedTileLayout<kBM>::column(q_local0, k_local1)) =
                ElemTrait<T>::pack2(p2, p3);

            sdS[q_local0 * kBN + SharedTileLayout<kBN>::column(k_local0, q_local0)] =
                ElemTrait<T>::from_float(ds0);
            sdS[q_local1 * kBN + SharedTileLayout<kBN>::column(k_local0, q_local1)] =
                ElemTrait<T>::from_float(ds1);
            sdS[q_local0 * kBN + SharedTileLayout<kBN>::column(k_local1, q_local0)] =
                ElemTrait<T>::from_float(ds2);
            sdS[q_local1 * kBN + SharedTileLayout<kBN>::column(k_local1, q_local1)] =
                ElemTrait<T>::from_float(ds3);
        }
        __syncthreads();

        // 4) dV_acc [16, D_vo/2] += sP [16, 64] @ sdO [64, D_vo/2]
#pragma unroll
        for (int kt = 0; kt < kBM16; ++kt) {
            unsigned p_a[4];
            const int p_row = k_row_base + (lane & 15);
            const int p_col = kt * 16 + ((lane >> 4) << 3);
            astrai::ldmatrix_x4_lane<false>(
                p_a, smem_u32(sP + p_row * kBM + SharedTileLayout<kBM>::column(p_col, p_row)));
            const int row = kt * 16 + (lane & 15);
#pragma unroll
            for (int j = 0; j < kHalfVON8; j += 2) {
                const int col = (dv_col_n0 + j + (lane >> 4)) * 8;
                unsigned b[4];
                astrai::ldmatrix_x4_lane<true>(
                    b, smem_u32(sdO + row * HeadDimVO +
                                SharedTileLayout<HeadDimVO>::column(col, row)));
                Atom::fma(dv_acc[j], p_a, b, dv_acc[j]);
                Atom::fma(dv_acc[j + 1], p_a, b + 2, dv_acc[j + 1]);
            }
        }

        // 5) dK_acc [16, D_qk/2] += sdS^T [16, 64] @ sQ [64, D_qk/2]
#pragma unroll
        for (int kt = 0; kt < kBM16; ++kt) {
            unsigned ds_a[4];
            const int ds_q = kt * 16 + ((lane >> 4) << 3) + (lane & 7);
            const int ds_k = k_row_base + ((lane & 8) ? 8 : 0);
            astrai::ldmatrix_x4_lane<true>(
                ds_a, smem_u32(sdS + ds_q * kBN + SharedTileLayout<kBN>::column(ds_k, ds_q)));

            const int row = kt * 16 + (lane & 15);
#pragma unroll
            for (int j = 0; j < kHalfQKN8; j += 2) {
                const int col = (dk_col_n0 + j + (lane >> 4)) * 8;
                unsigned b[4];
                astrai::ldmatrix_x4_lane<true>(
                    b, smem_u32(sQ + row * HeadDimQK +
                                SharedTileLayout<HeadDimQK>::column(col, row)));
                Atom::fma(dk_acc[j], ds_a, b, dk_acc[j]);
                Atom::fma(dk_acc[j + 1], ds_a, b + 2, dk_acc[j + 1]);
            }
        }

        // All warps finished reading sQ/sdO/sLSE/sDelta: prefetch next step concurrently with dQ.
        __syncthreads();
        if (step + 1 < total_steps) {
            issue_q_do_load(step + 1);
        }

        // 6) dQ [64, D_qk] += sdS [64, 64] @ sK [64, D_qk] (4 M-warps x 2 N-warps; scale folded in convert)
        const int q_m0 = warp_m * 16;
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
        for (int n = dk_col_n0; n < dk_col_n0 + kHalfQKN8; n += 2) {
            float dq_frag[2][4] = {};
#pragma unroll
            for (int kt = 0; kt < kBN16; ++kt) {
                unsigned a[4];
                unsigned b[4];
                const int ds_row = q_m0 + (lane & 15);
                const int ds_col = kt * 16 + ((lane >> 4) << 3);
                astrai::ldmatrix_x4_lane<false>(
                    a, smem_u32(sdS + ds_row * kBN +
                                SharedTileLayout<kBN>::column(ds_col, ds_row)));

                const int k_row = kt * 16 + (lane & 15);
                const int k_col = (n + (lane >> 4)) * 8;
                astrai::ldmatrix_x4_lane<true>(
                    b, smem_u32(sK + k_row * HeadDimQK +
                                SharedTileLayout<HeadDimQK>::column(k_col, k_row)));
                Atom::fma(dq_frag[0], a, b, dq_frag[0]);
                Atom::fma(dq_frag[1], a, b + 2, dq_frag[1]);
            }
            const int d0 = n * 8 + col_pair;
            const int d1 = (n + 1) * 8 + col_pair;
            if (dq_row0) {
                atomic_add_f32x2(&dq_row0[d0], dq_frag[0][0], dq_frag[0][1]);
                atomic_add_f32x2(&dq_row0[d1], dq_frag[1][0], dq_frag[1][1]);
            }
            if (dq_row1) {
                atomic_add_f32x2(&dq_row1[d0], dq_frag[0][2], dq_frag[0][3]);
                atomic_add_f32x2(&dq_row1[d1], dq_frag[1][2], dq_frag[1][3]);
            }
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
            const float x = dk_acc[j][2 * r] * p.scale;
            const float y = dk_acc[j][2 * r + 1] * p.scale;
            if constexpr (Aligned16) {
                astrai::store2<T>(dk_row + d, x, y);
            } else {
                dk_row[d] = ElemTrait<T>::from_float(x);
                dk_row[d + 1] = ElemTrait<T>::from_float(y);
            }
        }
#pragma unroll
        for (int j = 0; j < kHalfVON8; ++j) {
            const int d = (dv_col_n0 + j) * 8 + col_pair;
            const float x = dv_acc[j][2 * r];
            const float y = dv_acc[j][2 * r + 1];
            if constexpr (Aligned16) {
                astrai::store2<T>(dv_row + d, x, y);
            } else {
                dv_row[d] = ElemTrait<T>::from_float(x);
                dv_row[d + 1] = ElemTrait<T>::from_float(y);
            }
        }
    }
}

template <typename T, int HeadDimQK> __global__ void mla_bwd_convert_dq_kernel(MlaVarlenParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = static_cast<int>(blockIdx.x) * kPreWarps + warp;
    const int h = blockIdx.y;
    if (tok >= p.total_qo) {
        return;
    }
    const float* src = p.dq_acc_ptr + (static_cast<int64_t>(tok) * p.q_head + h) * HeadDimQK;
    T* dst = static_cast<T*>(p.dq_ptr) + static_cast<int64_t>(tok) * p.dq_t_stride +
             static_cast<int64_t>(h) * p.dq_h_stride;
    const float scale = p.scale;
    const bool dst_aligned4 = (reinterpret_cast<uintptr_t>(dst) & 3u) == 0u;
    const auto* src4 = reinterpret_cast<const float4*>(src);
    constexpr int kVec4 = HeadDimQK / 4;
#pragma unroll
    for (int i = lane; i < kVec4; i += 32) {
        const float4 v = src4[i];
        const int d = i * 4;
        if (dst_aligned4) {
            astrai::store2<T>(dst + d, v.x * scale, v.y * scale);
            astrai::store2<T>(dst + d + 2, v.z * scale, v.w * scale);
        } else {
            dst[d] = ElemTrait<T>::from_float(v.x * scale);
            dst[d + 1] = ElemTrait<T>::from_float(v.y * scale);
            dst[d + 2] = ElemTrait<T>::from_float(v.z * scale);
            dst[d + 3] = ElemTrait<T>::from_float(v.w * scale);
        }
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

    const dim3 tok_grid(static_cast<unsigned>((p.total_qo + kPreWarps - 1) / kPreWarps),
                        static_cast<unsigned>(p.q_head));
    mla_bwd_preprocess_kernel<T, HeadDimVO><<<tok_grid, kPreThreads, 0, stream>>>(p);
    ASTRAI_LAUNCH_CHECK();

    const int kv_blocks = (p.max_seqlen_kv + kBN - 1) / kBN;
    if (kv_blocks > 0) {
        const size_t smem_bytes =
            static_cast<size_t>((kBN + kBM) * (HeadDimQK + HeadDimVO) + 2 * kBN * kBM) *
                sizeof(T) +
            static_cast<size_t>(2 * kBM) * sizeof(float);
        const bool vec16 = strided_aligned_16(p.q_ptr, p.q_t_stride, p.q_h_stride) &&
                           strided_aligned_16(p.k_ptr, p.k_t_stride, p.k_h_stride) &&
                           strided_aligned_16(p.v_ptr, p.v_t_stride, p.v_h_stride) &&
                           strided_aligned_16(p.do_ptr, p.do_t_stride, p.do_h_stride) &&
                           strided_aligned_16(p.dk_ptr, p.dk_t_stride, p.dk_h_stride) &&
                           strided_aligned_16(p.dv_ptr, p.dv_t_stride, p.dv_h_stride);
        const int64_t qdo_bytes =
            static_cast<int64_t>(p.total_qo) * p.q_head * (HeadDimQK + HeadDimVO) * sizeof(T);
        const bool wave_y = p.is_causal && (p.q_head > p.kv_head) && (kv_blocks <= 65535) &&
                            (qdo_bytes <= 48ll * 1024 * 1024);
        const dim3 bwd_grid =
            wave_y ? dim3(static_cast<unsigned>(static_cast<int64_t>(p.batch) * p.kv_head),
                          static_cast<unsigned>(kv_blocks), 1u)
                   : dim3(static_cast<unsigned>(kv_blocks), static_cast<unsigned>(p.kv_head),
                          static_cast<unsigned>(p.batch));
        if (p.is_causal) {
            if (vec16) {
                ensure_dynamic_smem<&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, true, true>>(
                    smem_bytes);
                mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, true, true>
                    <<<bwd_grid, kThreads, smem_bytes, stream>>>(p, wave_y);
            } else {
                ensure_dynamic_smem<&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, true, false>>(
                    smem_bytes);
                mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, true, false>
                    <<<bwd_grid, kThreads, smem_bytes, stream>>>(p, wave_y);
            }
        } else {
            if (vec16) {
                ensure_dynamic_smem<&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, false, true>>(
                    smem_bytes);
                mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, false, true>
                    <<<bwd_grid, kThreads, smem_bytes, stream>>>(p, wave_y);
            } else {
                ensure_dynamic_smem<&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, false, false>>(
                    smem_bytes);
                mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, false, false>
                    <<<bwd_grid, kThreads, smem_bytes, stream>>>(p, wave_y);
            }
        }
        ASTRAI_LAUNCH_CHECK();
    }

    mla_bwd_convert_dq_kernel<T, HeadDimQK><<<tok_grid, kPreThreads, 0, stream>>>(p);
    ASTRAI_LAUNCH_CHECK();
}

} // namespace mla_bwd_detail
} // namespace astrai::attention
