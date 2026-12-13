#pragma once
/*
 * Asymmetric-head-dim FlashMLA dense/varlen backward kernel (pure CUDA, zero Torch).
 *
 * Three-stage FlashAttention-2 Tensor Core (mma.sync.m16n8k16) backward composing common.cuh
 * primitives (SharedTileLayout, ensure_dynamic_smem, load_swizzled_tile, store_pair,
 * smem_mma_nt, smem_mma_nn, resolve_mla_seq_bounds, ASTRAI_BOOL_SWITCH):
 *   1. Preprocess: vectorized D_{t,h} = sum_d O_{t,h,d} * dO_{t,h,d} -> delta[h, t]
 *      fused with float4 zero-initialization of dq_acc (eliminates cudaMemsetAsync).
 *   2. Mainloop: 8 warps (4 M-warps x 2 N-warps) over BN=64 KV rows x BM=64 Q rows:
 *      - Zero-padding swizzled sP[64,64] and sdS[64,64] both in [kBN, kBM] layout (packed
 *        32-bit STS.32 stores; peak SMEM 96.5 KB for (192,128) <= 99 KB opt-in).
 *      - Zero-extra-SMEM cp.async overlap of next sQ/sdO/sLSE/sDelta during Step 6 dQ.
 *      - Staggered kv_rot Q-block order + SM90+ red.relaxed.gpu.global.add.v2.f32.
 *   3. Convert: vectorized float4 -> store_pair of (p.scale * dq_acc) -> dq (4 tokens/CTA).
 */

#include <cfloat>
#include <cmath>
#include <cstdint>

#include <api/native/attention.h>
#include <api/native/dtype.h>
#include <datatype/element.cuh>
#include <kernel/attention/common.cuh>
#include <memory/pipeline.cuh>
#include <utils/define.cuh>
#include <utils/device.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace mla_bwd_detail {

constexpr int kPreWarps = 4;
constexpr int kPreThreads = kPreWarps * 32;
constexpr int kWarps = 8; // 4 M-warps (16 rows each) x 2 N-warps (D/2 cols each)
constexpr int kThreads = kWarps * 32;
constexpr int kBN = 64;
constexpr int kBM = 64;

template <typename T, int HeadDimQK, int HeadDimVO>
__global__ void mla_bwd_preprocess_kernel(MlaVarlenParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = static_cast<int>(blockIdx.x) * kPreWarps + warp;
    const int h = blockIdx.y;
    if (tok >= p.total_qo) return;

    // Fused float4 zero-init of dq_acc[tok, h, :] (eliminates separate cudaMemsetAsync).
    auto* dq_acc4 = reinterpret_cast<float4*>(
        p.dq_acc_ptr + (static_cast<int64_t>(tok) * p.q_head + h) * HeadDimQK);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = lane; i < HeadDimQK / 4; i += 32) {
        dq_acc4[i] = z4;
    }

    const T* o_row = static_cast<const T*>(p.o_ptr) + static_cast<int64_t>(tok) * p.o_t_stride +
                     static_cast<int64_t>(h) * p.o_h_stride;
    const T* do_row = static_cast<const T*>(p.do_ptr) + static_cast<int64_t>(tok) * p.do_t_stride +
                      static_cast<int64_t>(h) * p.do_h_stride;

    float sum = 0.0f;
    if (((reinterpret_cast<uintptr_t>(o_row) | reinterpret_cast<uintptr_t>(do_row)) & 7u) == 0u) {
        const auto* o4 = reinterpret_cast<const uint2*>(o_row);
        const auto* do4 = reinterpret_cast<const uint2*>(do_row);
#pragma unroll
        for (int i = lane; i < HeadDimVO / 4; i += 32) {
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
    constexpr int kQK16 = HeadDimQK / 16;
    constexpr int kVO16 = HeadDimVO / 16;
    constexpr int kHalfQKN8 = (HeadDimQK / 8) / 2;
    constexpr int kHalfVON8 = (HeadDimVO / 8) / 2;
    constexpr int kBM16 = kBM / 16;
    constexpr int kBN16 = kBN / 16;
    constexpr int kSubN8 = (kBM / 2) / 8; // 4 N8 tiles per warp_n (32 Q cols)

    const int kv_tile = wave_y ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int batch =
        wave_y ? (static_cast<int>(blockIdx.x) / p.kv_head) : static_cast<int>(blockIdx.z);
    const int kv_head = wave_y ? (static_cast<int>(blockIdx.x) - batch * p.kv_head)
                               : static_cast<int>(blockIdx.y);

    int q_start = 0, q_len = 0, k_start = 0, kv_len = 0;
    resolve_mla_seq_bounds(p, batch, q_start, q_len, k_start, kv_len);

    const int kv_block0 = kv_tile * kBN;
    if (kv_block0 >= kv_len) return;

    const int group_size = p.q_head / p.kv_head;
    const int q_head_base = kv_head * group_size;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int col_pair = (lane & 3) * 2;
    const int warp_m = warp >> 1; // 0..3: 16 rows each
    const int warp_n = warp & 1;  // 0..1: half of D_qk / D_vo / kBM

    extern __shared__ unsigned char smem_raw[];
    T* sK = reinterpret_cast<T*>(smem_raw);
    T* sV = sK + kBN * HeadDimQK;
    T* sQ = sV + kBN * HeadDimVO;
    T* sdO = sQ + kBM * HeadDimQK;
    T* sP = sdO + kBM * HeadDimVO;
    T* sdS = sP + kBN * kBM; // [kBN, kBM] layout matching sP (packed STS.32)
    float* sLSE = reinterpret_cast<float*>(sdS + kBN * kBM);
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

    float dk_acc[kHalfQKN8][4] = {};
    float dv_acc[kHalfVON8][4] = {};

    const int k_row_base = warp_m * 16;
    const int q_half_base = warp_n * (kBM / 2);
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
        int rot_q = (step - g * q_num_blocks) + kv_rot;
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
            const int64_t h_off = static_cast<int64_t>(q_head) * p.total_qo + q_start;
            const float lv = qp < q_len ? p.lse_ptr[h_off + qp] : 0.0f;
            sLSE[tid] = isfinite(lv) ? (lv * LOG2E) : 0.0f;
            sDelta[tid] = qp < q_len ? p.delta_ptr[h_off + qp] : 0.0f;
        }
    };

    if (total_steps > 0) issue_q_do_load(0);

    for (int step = 0; step < total_steps; ++step) {
        int q_head, q_block0;
        resolve_step(step, q_head, q_block0);

        if constexpr (Aligned16) astrai::cp_async_wait_group<0>();
        __syncthreads();

        // 1) S^T [16, 32] = sK @ sQ^T   and   2) dP^T [16, 32] = sV @ sdO^T
        float s_t[kSubN8][4] = {};
        float dp_t[kSubN8][4] = {};
        smem_mma_nt<T, HeadDimQK, kQK16, kSubN8>(s_t, sK, k_row_base, sQ, q_half_base, lane);
        smem_mma_nt<T, HeadDimVO, kVO16, kSubN8>(dp_t, sV, k_row_base, sdO, q_half_base, lane);

        // 3) P^T & dS^T -> swizzled [kBN, kBM] sP / sdS with packed 32-bit STS.32 stores
        const int k_local0 = k_row_base + group;
        const int k_local1 = k_local0 + 8;
        const bool full_tile = (kv_block0 + kBN <= kv_len) && (q_block0 + kBM <= q_len) &&
                               (!IsCausal || (kv_block0 + kBN - 1 <= q_block0 + kv_len - q_len));
#pragma unroll
        for (int sub = 0; sub < kSubN8; ++sub) {
            const int q_local0 = q_half_base + sub * 8 + col_pair;
            const int q_local1 = q_local0 + 1;
            const float lse0 = sLSE[q_local0], lse1 = sLSE[q_local1];
            const float del0 = sDelta[q_local0], del1 = sDelta[q_local1];

            float p0, p1, p2, p3, ds0, ds1, ds2, ds3;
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
                const int k_pos0 = kv_block0 + k_local0;
                const int k_pos1 = kv_block0 + k_local1;
                const int q_pos0 = q_block0 + q_local0;
                const int q_pos1 = q_block0 + q_local1;
                auto eval_entry = [&](int kp, int qp, float sv, float dpv, float lv, float dv,
                                      float& po, float& dso) {
                    bool valid = (kp < kv_len) && (qp < q_len);
                    if constexpr (IsCausal) valid = valid && (kp <= qp + kv_len - q_len);
                    po = valid ? exp2f(fmaf(sv, scale_log2, -lv)) : 0.0f;
                    dso = valid ? po * (dpv - dv) : 0.0f;
                };
                eval_entry(k_pos0, q_pos0, s_t[sub][0], dp_t[sub][0], lse0, del0, p0, ds0);
                eval_entry(k_pos0, q_pos1, s_t[sub][1], dp_t[sub][1], lse1, del1, p1, ds1);
                eval_entry(k_pos1, q_pos0, s_t[sub][2], dp_t[sub][2], lse0, del0, p2, ds2);
                eval_entry(k_pos1, q_pos1, s_t[sub][3], dp_t[sub][3], lse1, del1, p3, ds3);
            }

            const int off0 = k_local0 * kBM + SharedTileLayout<kBM>::column(q_local0, k_local0);
            const int off1 = k_local1 * kBM + SharedTileLayout<kBM>::column(q_local0, k_local1);
            *reinterpret_cast<unsigned*>(sP + off0) = ElemTrait<T>::pack2(p0, p1);
            *reinterpret_cast<unsigned*>(sP + off1) = ElemTrait<T>::pack2(p2, p3);
            *reinterpret_cast<unsigned*>(sdS + off0) = ElemTrait<T>::pack2(ds0, ds1);
            *reinterpret_cast<unsigned*>(sdS + off1) = ElemTrait<T>::pack2(ds2, ds3);
        }
        __syncthreads();

        // 4) dV += sP @ sdO   and   5) dK += sdS @ sQ   (both [kBN, kBM] non-transposed A)
        smem_mma_nn<T, kBM, HeadDimVO, kBM16, kHalfVON8, false>(dv_acc, sP, k_row_base, sdO,
                                                                dv_col_n0, lane);
        smem_mma_nn<T, kBM, HeadDimQK, kBM16, kHalfQKN8, false>(dk_acc, sdS, k_row_base, sQ,
                                                                dk_col_n0, lane);

        // Prefetch next step's sQ/sdO/sLSE/sDelta concurrently with Step 6 dQ.
        __syncthreads();
        if (step + 1 < total_steps) issue_q_do_load(step + 1);

        // 6) dQ += sdS^T @ sK  (4 M-warps x 2 N-warps; p.scale folded in convert_dq)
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
            smem_mma_nn<T, kBM, HeadDimQK, kBN16, 2, true>(dq_frag, sdS, q_m0, sK, n, lane);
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
    const int k_pos_arr[2] = {kv_block0 + k_row_base + group, kv_block0 + k_row_base + group + 8};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (k_pos_arr[r] >= kv_len) continue;
        const int g_tok = k_start + k_pos_arr[r];
        T* dk_row = dk_head_ptr + static_cast<int64_t>(g_tok) * p.dk_t_stride;
        T* dv_row = dv_head_ptr + static_cast<int64_t>(g_tok) * p.dv_t_stride;
#pragma unroll
        for (int j = 0; j < kHalfQKN8; ++j) {
            const int d = (dk_col_n0 + j) * 8 + col_pair;
            store_pair<T, Aligned16>(dk_row + d, dk_acc[j][2 * r] * p.scale,
                                     dk_acc[j][2 * r + 1] * p.scale);
        }
#pragma unroll
        for (int j = 0; j < kHalfVON8; ++j) {
            const int d = (dv_col_n0 + j) * 8 + col_pair;
            store_pair<T, Aligned16>(dv_row + d, dv_acc[j][2 * r], dv_acc[j][2 * r + 1]);
        }
    }
}

template <typename T, int HeadDimQK> __global__ void mla_bwd_convert_dq_kernel(MlaVarlenParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = static_cast<int>(blockIdx.x) * kPreWarps + warp;
    const int h = blockIdx.y;
    if (tok >= p.total_qo) return;

    const auto* src4 = reinterpret_cast<const float4*>(
        p.dq_acc_ptr + (static_cast<int64_t>(tok) * p.q_head + h) * HeadDimQK);
    T* dst = static_cast<T*>(p.dq_ptr) + static_cast<int64_t>(tok) * p.dq_t_stride +
             static_cast<int64_t>(h) * p.dq_h_stride;
    const float scale = p.scale;
    const bool dst_aligned4 = (reinterpret_cast<uintptr_t>(dst) & 3u) == 0u;
#pragma unroll
    for (int i = lane; i < HeadDimQK / 4; i += 32) {
        const float4 v = src4[i];
        const int d = i * 4;
        if (dst_aligned4) {
            astrai::store2<T>(dst + d, v.x * scale, v.y * scale);
            astrai::store2<T>(dst + d + 2, v.z * scale, v.w * scale);
        } else {
            store_pair<T, false>(dst + d, v.x * scale, v.y * scale);
            store_pair<T, false>(dst + d + 2, v.z * scale, v.w * scale);
        }
    }
}

template <int HeadDimQK, int HeadDimVO, typename T>
inline void launch_bwd(const MlaVarlenParams& p, cudaStream_t stream) {
    if (p.total_qo <= 0 || p.total_kv <= 0 || p.batch <= 0) return;

    const dim3 tok_grid(static_cast<unsigned>((p.total_qo + kPreWarps - 1) / kPreWarps),
                        static_cast<unsigned>(p.q_head));
    mla_bwd_preprocess_kernel<T, HeadDimQK, HeadDimVO><<<tok_grid, kPreThreads, 0, stream>>>(p);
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
        const int64_t active_kv_heads = static_cast<int64_t>(p.batch) * p.kv_head;
        const int64_t qdo_bytes =
            static_cast<int64_t>(p.total_qo) * p.q_head * (HeadDimQK + HeadDimVO) * sizeof(T);
        const int64_t l2_cap = (astrai::device_facts().l2_bytes * 7) / 8;
        const bool wave_y = p.is_causal && (kv_blocks <= 65535) && (active_kv_heads <= kv_blocks) &&
                            (qdo_bytes <= l2_cap);
        const dim3 bwd_grid =
            wave_y ? dim3(static_cast<unsigned>(active_kv_heads),
                          static_cast<unsigned>(kv_blocks), 1u)
                   : dim3(static_cast<unsigned>(kv_blocks), static_cast<unsigned>(p.kv_head),
                          static_cast<unsigned>(p.batch));
        ASTRAI_BOOL_SWITCH(p.is_causal, Causal, {
            ASTRAI_BOOL_SWITCH(vec16, Aligned, {
                ensure_dynamic_smem<&mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, Causal,
                                                            Aligned>>(smem_bytes);
                mla_bwd_dkdv_dq_kernel<T, HeadDimQK, HeadDimVO, Causal, Aligned>
                    <<<bwd_grid, kThreads, smem_bytes, stream>>>(p, wave_y);
            });
        });
        ASTRAI_LAUNCH_CHECK();
    }

    mla_bwd_convert_dq_kernel<T, HeadDimQK><<<tok_grid, kPreThreads, 0, stream>>>(p);
    ASTRAI_LAUNCH_CHECK();
}

} // namespace mla_bwd_detail
} // namespace astrai::attention
