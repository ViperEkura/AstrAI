#pragma once
/*
 * Dedicated Newton-Schulz CUDA kernels (pure CUDA, zero Torch headers):
 *   1. ns_sumsq_kernel + ns_scale_kernel: deterministic vectorized uint4/float4
 *      Frobenius normalization (BF16 in-place & FP32 -> BF16, zero atomicAdd,
 *      zero memset required for CUDA Graph replay).
 *   2. ns_fused_small_m_kernel<64, 64, SrcT>: single-launch persistent
 *      multi-iteration NS for M <= 512 with optional fused Pass 0 normalization,
 *      aliased 32 KB SMEM (3 CTAs/SM), lock-free per-batch barriers, tile-atomic
 *      Split-K on Stage 1, and direct coalesced Stage 2/3.
 */

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

#include <datatype/element.cuh>
#include <memory/pipeline.cuh>
#include <mma/ldmatrix.cuh>
#include <mma/mma.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::newton_schulz::detail {

template <int LD> struct Swz {
    static constexpr int kChunks = LD / 8;
    static constexpr int kMask = (kChunks >= 8) ? 7 : ((kChunks >= 4) ? 3 : 1);
    static DEVICE_FORCEINLINE int col(int d, int r) {
        return (((d >> 3) ^ (r & kMask)) << 3) | (d & 7);
    }
};

DEVICE_FORCEINLINE unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

DEVICE_FORCEINLINE int2 tri_coords(int tile_id) {
    int bx = static_cast<int>((sqrtf(8.0f * tile_id + 1.0f) - 1.0f) * 0.5f);
    while (bx * (bx + 1) / 2 > tile_id) --bx;
    while ((bx + 1) * (bx + 2) / 2 <= tile_id) ++bx;
    return int2{bx, tile_id - bx * (bx + 1) / 2};
}

using Bf16Atom = astrai::MmaOp<__nv_bfloat16, __nv_bfloat16,
                               typename astrai::MmaShapeFor<__nv_bfloat16>::type>;

/* ---- Coalesced uint4 symmetric mirror store from swizzled [BM, BM] SMEM ---- */
template <int BM, int kThreads>
DEVICE_FORCEINLINE void store_symmetric_tile_u4(__nv_bfloat16* __restrict__ Ob,
                                                __nv_bfloat16* __restrict__ sO,
                                                int M,
                                                int bx,
                                                int by,
                                                bool is_diag,
                                                int tid) {
    if (is_diag) {
        for (int i = tid; i < BM * BM; i += kThreads) {
            const int r = i / BM;
            const int c = i - r * BM;
            if (r < c) sO[r * BM + Swz<BM>::col(c, r)] = sO[c * BM + Swz<BM>::col(r, c)];
        }
        __syncthreads();
        for (int i = tid * 8; i < BM * BM; i += kThreads * 8) {
            const int r = i / BM;
            const int c = i - r * BM;
            *reinterpret_cast<uint4*>(Ob + static_cast<int64_t>(bx * BM + r) * M + by * BM + c) =
                *reinterpret_cast<const uint4*>(sO + r * BM + Swz<BM>::col(c, r));
        }
    } else {
        for (int i = tid * 8; i < BM * BM; i += kThreads * 8) {
            const int r = i / BM;
            const int c = i - r * BM;
            *reinterpret_cast<uint4*>(Ob + static_cast<int64_t>(bx * BM + r) * M + by * BM + c) =
                *reinterpret_cast<const uint4*>(sO + r * BM + Swz<BM>::col(c, r));
        }
        for (int i = tid * 8; i < BM * BM; i += kThreads * 8) {
            const int r = i / BM;
            const int c = i - r * BM;
            __nv_bfloat16 tr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) tr[j] = sO[(c + j) * BM + Swz<BM>::col(r, c + j)];
            *reinterpret_cast<uint4*>(Ob + static_cast<int64_t>(by * BM + r) * M + bx * BM + c) =
                *reinterpret_cast<const uint4*>(tr);
        }
    }
}

/* ============================================================================
 * 1. Deterministic Vectorized Frobenius Normalize (BF16 in-place & FP32 -> BF16)
 * ============================================================================ */
template <typename SrcT>
__global__ void ns_sumsq_kernel(const SrcT* __restrict__ src,
                                float* __restrict__ partial,
                                int64_t elems_per_batch) {
    const int b = static_cast<int>(blockIdx.y);
    const SrcT* sb = src + b * elems_per_batch;
    float s = 0.0f;
    if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
        const uint4* s8 = reinterpret_cast<const uint4*>(sb);
        const int64_t n8 = elems_per_batch >> 3;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const uint4 v = s8[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                s = fmaf(f.x, f.x, fmaf(f.y, f.y, s));
            }
        }
    } else {
        const float4* s4 = reinterpret_cast<const float4*>(sb);
        const int64_t n4 = elems_per_batch >> 2;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const float4 v = s4[i];
            const float x0 = __bfloat162float(__float2bfloat16_rn(v.x));
            const float x1 = __bfloat162float(__float2bfloat16_rn(v.y));
            const float x2 = __bfloat162float(__float2bfloat16_rn(v.z));
            const float x3 = __bfloat162float(__float2bfloat16_rn(v.w));
            s = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, s))));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sw[w];
        partial[static_cast<int64_t>(b) * gridDim.x + blockIdx.x] = tot;
    }
}

template <typename SrcT>
__global__ void ns_scale_kernel(const SrcT* __restrict__ src,
                                __nv_bfloat16* __restrict__ dst,
                                const float* __restrict__ partial,
                                int num_partial_blocks,
                                int64_t elems_per_batch,
                                float eps) {
    const int b = static_cast<int>(blockIdx.y);
    __shared__ float s_denom;
    if (threadIdx.x < 32) {
        const float* pb = partial + static_cast<int64_t>(b) * num_partial_blocks;
        float acc = 0.0f;
        for (int i = threadIdx.x; i < num_partial_blocks; i += 32) acc += pb[i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0) {
            s_denom = __bfloat162float(__float2bfloat16_rn(fmaxf(sqrtf(acc), eps)));
        }
    }
    __syncthreads();
    const float denom = s_denom;
    const SrcT* sb = src + b * elems_per_batch;
    uint4* d8 = reinterpret_cast<uint4*>(dst + b * elems_per_batch);
    const int64_t n8 = elems_per_batch >> 3;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
        if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
            const uint4 in_v = reinterpret_cast<const uint4*>(sb)[i];
            const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&in_v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(ip[j]);
                op[j] = __float22bfloat162_rn(make_float2(f.x / denom, f.y / denom));
            }
        } else {
            const float4* s4 = reinterpret_cast<const float4*>(sb) + (i << 1);
            const float4 v0 = s4[0], v1 = s4[1];
            const float f0 = __bfloat162float(__float2bfloat16_rn(v0.x)) / denom;
            const float f1 = __bfloat162float(__float2bfloat16_rn(v0.y)) / denom;
            const float f2 = __bfloat162float(__float2bfloat16_rn(v0.z)) / denom;
            const float f3 = __bfloat162float(__float2bfloat16_rn(v0.w)) / denom;
            const float f4 = __bfloat162float(__float2bfloat16_rn(v1.x)) / denom;
            const float f5 = __bfloat162float(__float2bfloat16_rn(v1.y)) / denom;
            const float f6 = __bfloat162float(__float2bfloat16_rn(v1.z)) / denom;
            const float f7 = __bfloat162float(__float2bfloat16_rn(v1.w)) / denom;
            op[0] = __float22bfloat162_rn(make_float2(f0, f1));
            op[1] = __float22bfloat162_rn(make_float2(f2, f3));
            op[2] = __float22bfloat162_rn(make_float2(f4, f5));
            op[3] = __float22bfloat162_rn(make_float2(f6, f7));
        }
        d8[i] = out_v;
    }
}

/* ============================================================================
 * 2. Single-Launch Fused Persistent Small-M Newton-Schulz (M <= 512, BK = 64)
 *    Optional Pass 0 fused normalize + lock-free per-batch barriers + aliased
 *    32 KB SMEM + tile-atomic Split-K on S1 + direct S2/S3.
 * ============================================================================ */
DEVICE_FORCEINLINE void batch_barrier(int* bar_cnt, int* bar_gen, int ctas, int& gen) {
    __syncthreads();
    if (ctas <= 1) return;
    if (threadIdx.x == 0) {
        __threadfence();
        const int target = gen + 1;
        const int arrived = atomicAdd(bar_cnt, 1);
        if (arrived == ctas - 1) {
            *bar_cnt = 0;
            __threadfence();
            asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(bar_gen), "r"(target)
                         : "memory");
        } else {
            int cur;
            do {
                asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
                             : "=r"(cur)
                             : "l"(bar_gen)
                             : "memory");
            } while (cur < target);
        }
        gen = target;
    }
    __syncthreads();
}

template <int BM, int BK, typename SrcT>
__global__ void ns_fused_small_m_kernel(const SrcT* __restrict__ Src,
                                        __nv_bfloat16* __restrict__ X_bf16,
                                        __nv_bfloat16* __restrict__ Work,
                                        __nv_bfloat16* __restrict__ Spare,
                                        __nv_bfloat16* __restrict__ G,
                                        __nv_bfloat16* __restrict__ P,
                                        float* __restrict__ TriPart,
                                        int* __restrict__ Sync,
                                        int M,
                                        int N,
                                        int steps,
                                        int sk1,
                                        float norm_eps,
                                        float a,
                                        float b,
                                        float c) {
    static_assert(BM == 64 && BK == 64);
    constexpr int kWarpsM = 2, kWarpsN = 2, kThreads = 128;
    constexpr int kWM = BM / kWarpsM; // 32
    constexpr int kWN = BM / kWarpsN; // 32
    constexpr int kMt = kWM / 16;     // 2
    constexpr int kNt = kWN / 8;      // 4
    constexpr int kKSegs = BK / 16;   // 4 (BK=64)

    const int cta = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x);
    const int batch = static_cast<int>(blockIdx.y);
    const int n_batches = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / kWarpsN, wn = warp % kWarpsN;

    const int tiles_m = M / BM, tiles_n = N / BM;
    const int tri_tiles = tiles_m * (tiles_m + 1) / 2;
    const int64_t mn = static_cast<int64_t>(M) * N;

    __nv_bfloat16* xb = X_bf16 + static_cast<int64_t>(batch) * mn;
    __nv_bfloat16* w_buf = Work + static_cast<int64_t>(batch) * mn;
    __nv_bfloat16* s_buf = Spare + static_cast<int64_t>(batch) * mn;
    __nv_bfloat16* Gb = G + static_cast<int64_t>(batch) * M * M;
    __nv_bfloat16* Pb = P + static_cast<int64_t>(batch) * M * M;

    float* part_b = TriPart + static_cast<int64_t>(batch) * sk1 * tri_tiles * BM * BM;
    int* tcnt_b = Sync + static_cast<int64_t>(batch) * tri_tiles;
    int* bcnt = Sync + static_cast<int64_t>(n_batches) * tri_tiles + batch;
    int* bgen = bcnt + n_batches;
    int gen = 0;
    if (tid == 0) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(gen) : "l"(bgen) : "memory");
    }

    // Aliased 32 KB SMEM (3 CTAs/SM): sF aliases sA [0..16KB), sO aliases sB [16..24KB).
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 sA[2 * BM * BK];
            alignas(16) __nv_bfloat16 sB[2 * BM * BK];
        } ab;
        struct {
            alignas(16) float sF[BM * BM];
            alignas(16) __nv_bfloat16 sO[BM * BM];
        } ep;
    } smem;
    __shared__ int sIsLast;
    __shared__ float sWarpNorm[4];

    // Optional fused Pass 0: deterministic vectorized Frobenius normalize (L2-hot handoff!)
    if (norm_eps >= 0.0f) {
        const SrcT* sb = Src + static_cast<int64_t>(batch) * mn;
        float s = 0.0f;
        if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
            const uint4* s8 = reinterpret_cast<const uint4*>(sb);
            const int64_t n8 = mn >> 3;
            for (int64_t i = static_cast<int64_t>(cta) * kThreads + tid; i < n8;
                 i += static_cast<int64_t>(n_ctas) * kThreads) {
                const uint4 v = s8[i];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(p2[j]);
                    s = fmaf(f.x, f.x, fmaf(f.y, f.y, s));
                }
            }
        } else {
            const float4* s4 = reinterpret_cast<const float4*>(sb);
            const int64_t n4 = mn >> 2;
            for (int64_t i = static_cast<int64_t>(cta) * kThreads + tid; i < n4;
                 i += static_cast<int64_t>(n_ctas) * kThreads) {
                const float4 v = s4[i];
                const float x0 = __bfloat162float(__float2bfloat16_rn(v.x));
                const float x1 = __bfloat162float(__float2bfloat16_rn(v.y));
                const float x2 = __bfloat162float(__float2bfloat16_rn(v.z));
                const float x3 = __bfloat162float(__float2bfloat16_rn(v.w));
                s = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, s))));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) sWarpNorm[warp] = s;
        __syncthreads();
        if (tid == 0) {
            part_b[cta] = sWarpNorm[0] + sWarpNorm[1] + sWarpNorm[2] + sWarpNorm[3];
        }
        batch_barrier(bcnt, bgen, n_ctas, gen);
        if (tid < 32) {
            float acc = 0.0f;
            for (int i = tid; i < n_ctas; i += 32) acc += part_b[i];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (tid == 0) {
                sWarpNorm[0] = __bfloat162float(__float2bfloat16_rn(fmaxf(sqrtf(acc), norm_eps)));
            }
        }
        __syncthreads();
        const float denom = sWarpNorm[0];
        uint4* d8 = reinterpret_cast<uint4*>(xb);
        const int64_t n8 = mn >> 3;
        for (int64_t i = static_cast<int64_t>(cta) * kThreads + tid; i < n8;
             i += static_cast<int64_t>(n_ctas) * kThreads) {
            uint4 out_v;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
            if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
                const uint4 in_v = reinterpret_cast<const uint4*>(sb)[i];
                const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&in_v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(ip[j]);
                    op[j] = __float22bfloat162_rn(make_float2(f.x / denom, f.y / denom));
                }
            } else {
                const float4* s4 = reinterpret_cast<const float4*>(sb) + (i << 1);
                const float4 v0 = s4[0], v1 = s4[1];
                const float f0 = __bfloat162float(__float2bfloat16_rn(v0.x)) / denom;
                const float f1 = __bfloat162float(__float2bfloat16_rn(v0.y)) / denom;
                const float f2 = __bfloat162float(__float2bfloat16_rn(v0.z)) / denom;
                const float f3 = __bfloat162float(__float2bfloat16_rn(v0.w)) / denom;
                const float f4 = __bfloat162float(__float2bfloat16_rn(v1.x)) / denom;
                const float f5 = __bfloat162float(__float2bfloat16_rn(v1.y)) / denom;
                const float f6 = __bfloat162float(__float2bfloat16_rn(v1.z)) / denom;
                const float f7 = __bfloat162float(__float2bfloat16_rn(v1.w)) / denom;
                op[0] = __float22bfloat162_rn(make_float2(f0, f1));
                op[1] = __float22bfloat162_rn(make_float2(f2, f3));
                op[2] = __float22bfloat162_rn(make_float2(f4, f5));
                op[3] = __float22bfloat162_rn(make_float2(f6, f7));
            }
            d8[i] = out_v;
        }
        batch_barrier(bcnt, bgen, n_ctas, gen);
    }

    const __nv_bfloat16* x_cur = xb;
    const int a_row_lane = wm * kWM + (lane & 15);
    const int b_row_lane = wn * kWN + (lane & 7) + ((lane >> 4) << 3);
    const int r_base = wm * kWM + (lane >> 2);
    const int c_base = wn * kWN + ((lane & 3) << 1);

    auto run_syrk_stage = [&](const __nv_bfloat16* src, const __nv_bfloat16* addend,
                              __nv_bfloat16* dst, int Kdim, int sk, float alpha_s, float beta_s) {
        const int total_jobs = tri_tiles * sk;
        const int total_kt = Kdim / BK;
        const int kt_per = (total_kt + sk - 1) / sk;
        const int64_t sstride = static_cast<int64_t>(tri_tiles) * BM * BM;

        for (int job = cta; job < total_jobs; job += n_ctas) {
            const int t_id = job % tri_tiles;
            const int s_id = job / tri_tiles;
            const int2 blk = tri_coords(t_id);
            const int bx = blk.x, by = blk.y;
            const bool is_diag = (bx == by);
            const int kt_b = s_id * kt_per;
            const int kt_e = min(total_kt, kt_b + kt_per);

            float acc[kMt][kNt][4];
#pragma unroll
            for (int m = 0; m < kMt; ++m)
#pragma unroll
                for (int n = 0; n < kNt; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[m][n][e] = 0.0f;

            auto load_k = [&](int kt, int stg) {
                const int k0 = kt * BK;
                __nv_bfloat16* dA = smem.ab.sA + stg * BM * BK;
                const __nv_bfloat16* gA = src + static_cast<int64_t>(bx * BM) * Kdim + k0;
#pragma unroll
                for (int i = tid * 8; i < BM * BK; i += kThreads * 8) {
                    const int r = i / BK, col = i - r * BK;
                    astrai::cp_async<16>(dA + r * BK + Swz<BK>::col(col, r),
                                         gA + static_cast<int64_t>(r) * Kdim + col);
                }
                if (!is_diag) {
                    __nv_bfloat16* dB = smem.ab.sB + stg * BM * BK;
                    const __nv_bfloat16* gB = src + static_cast<int64_t>(by * BM) * Kdim + k0;
#pragma unroll
                    for (int i = tid * 8; i < BM * BK; i += kThreads * 8) {
                        const int r = i / BK, col = i - r * BK;
                        astrai::cp_async<16>(dB + r * BK + Swz<BK>::col(col, r),
                                             gB + static_cast<int64_t>(r) * Kdim + col);
                    }
                }
                astrai::cp_async_commit_group();
            };

            const int nst = kt_e - kt_b;
            if (nst > 0) {
                load_k(kt_b, 0);
                for (int st = 0; st < nst; ++st) {
                    if (st + 1 < nst) {
                        load_k(kt_b + st + 1, (st + 1) & 1);
                        astrai::cp_async_wait_group<1>();
                    } else {
                        astrai::cp_async_wait_group<0>();
                    }
                    __syncthreads();
                    const __nv_bfloat16* cA = smem.ab.sA + (st & 1) * BM * BK;
                    const __nv_bfloat16* cB = is_diag ? cA : (smem.ab.sB + (st & 1) * BM * BK);
#pragma unroll
                    for (int ks = 0; ks < kKSegs; ++ks) {
                        unsigned fa[kMt][4];
                        const int a_col = ks * 16 + ((lane >> 4) << 3);
#pragma unroll
                        for (int m = 0; m < kMt; ++m) {
                            const int r = a_row_lane + m * 16;
                            astrai::ldmatrix_x4_lane<false>(
                                fa[m], smem_addr(cA + r * BK + Swz<BK>::col(a_col, r)));
                        }
                        const int b_col = ks * 16 + (lane & 8);
#pragma unroll
                        for (int n = 0; n < kNt; n += 2) {
                            unsigned fb[4];
                            const int r = b_row_lane + n * 8;
                            astrai::ldmatrix_x4_lane<false>(
                                fb, smem_addr(cB + r * BK + Swz<BK>::col(b_col, r)));
#pragma unroll
                            for (int m = 0; m < kMt; ++m) {
                                Bf16Atom::fma(acc[m][n], fa[m], fb, acc[m][n]);
                                Bf16Atom::fma(acc[m][n + 1], fa[m], fb + 2, acc[m][n + 1]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
#pragma unroll
            for (int m = 0; m < kMt; ++m) {
                const int r0 = r_base + m * 16;
#pragma unroll
                for (int n = 0; n < kNt; ++n) {
                    const int c0 = c_base + n * 8;
                    smem.ep.sF[r0 * BM + c0] = acc[m][n][0];
                    smem.ep.sF[r0 * BM + c0 + 1] = acc[m][n][1];
                    smem.ep.sF[(r0 + 8) * BM + c0] = acc[m][n][2];
                    smem.ep.sF[(r0 + 8) * BM + c0 + 1] = acc[m][n][3];
                }
            }
            __syncthreads();

            if (sk == 1) {
#pragma unroll
                for (int i = tid * 8; i < BM * BM; i += kThreads * 8) {
                    const int r = i / BM, col = i - r * BM;
                    __nv_bfloat16 res[8];
                    if (addend && beta_s != 0.0f) {
                        const uint4 av = *reinterpret_cast<const uint4*>(
                            addend + static_cast<int64_t>(bx * BM + r) * M + by * BM + col);
                        const __nv_bfloat16* ae = reinterpret_cast<const __nv_bfloat16*>(&av);
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            res[j] = __float2bfloat16_rn(
                                fmaf(beta_s, __bfloat162float(ae[j]), alpha_s * smem.ep.sF[i + j]));
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            res[j] = __float2bfloat16_rn(alpha_s * smem.ep.sF[i + j]);
                    }
                    *reinterpret_cast<uint4*>(smem.ep.sO + r * BM + Swz<BM>::col(col, r)) =
                        *reinterpret_cast<const uint4*>(res);
                }
                __syncthreads();
                store_symmetric_tile_u4<BM, kThreads>(dst, smem.ep.sO, M, bx, by, is_diag, tid);
                __syncthreads();
            } else {
                float* pbase = part_b + static_cast<int64_t>(t_id) * BM * BM;
                float4* dp = reinterpret_cast<float4*>(pbase + s_id * sstride);
                const float4* sp = reinterpret_cast<const float4*>(smem.ep.sF);
#pragma unroll
                for (int i = tid; i < (BM * BM) / 4; i += kThreads) dp[i] = sp[i];
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    const int prev = atomicAdd(tcnt_b + t_id, 1);
                    if (prev == sk - 1) {
                        tcnt_b[t_id] = 0;
                        sIsLast = 1;
                    } else {
                        sIsLast = 0;
                    }
                }
                __syncthreads();
                if (sIsLast) {
#pragma unroll
                    for (int i = tid * 8; i < BM * BM; i += kThreads * 8) {
                        const int r = i / BM, col = i - r * BM;
                        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        for (int s = 0; s < sk; ++s) {
                            const float4* src_p =
                                reinterpret_cast<const float4*>(pbase + s * sstride + i);
                            const float4 v0 = src_p[0], v1 = src_p[1];
                            s0.x += v0.x; s0.y += v0.y; s0.z += v0.z; s0.w += v0.w;
                            s1.x += v1.x; s1.y += v1.y; s1.z += v1.z; s1.w += v1.w;
                        }
                        const float vals[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                        __nv_bfloat16 res[8];
                        if (addend && beta_s != 0.0f) {
                            const uint4 av = *reinterpret_cast<const uint4*>(
                                addend + static_cast<int64_t>(bx * BM + r) * M + by * BM + col);
                            const __nv_bfloat16* ae = reinterpret_cast<const __nv_bfloat16*>(&av);
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                res[j] = __float2bfloat16_rn(
                                    fmaf(beta_s, __bfloat162float(ae[j]), alpha_s * vals[j]));
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                res[j] = __float2bfloat16_rn(alpha_s * vals[j]);
                        }
                        *reinterpret_cast<uint4*>(smem.ep.sO + r * BM + Swz<BM>::col(col, r)) =
                            *reinterpret_cast<const uint4*>(res);
                    }
                    __syncthreads();
                    store_symmetric_tile_u4<BM, kThreads>(dst, smem.ep.sO, M, bx, by, is_diag, tid);
                    __syncthreads();
                }
            }
        }
        batch_barrier(bcnt, bgen, n_ctas, gen);
    };

    for (int iter = 0; iter < steps; ++iter) {
        // Stage 1: G = X @ X^T (Split-K = sk1)
        run_syrk_stage(x_cur, nullptr, Gb, N, sk1, 1.0f, 0.0f);
        // Stage 2: P = c * G @ G + b * G (direct sk=1: M <= 512 has <= 8 K-steps)
        run_syrk_stage(Gb, Gb, Pb, M, 1, c, b);
        // Stage 3: X_next = P @ X + a * X
        __nv_bfloat16* x_nxt = (iter & 1) == 0 ? w_buf : s_buf;
        const int total_out_tiles = tiles_m * tiles_n;
        const int n_ksteps = M / BK;
        for (int job = cta; job < total_out_tiles; job += n_ctas) {
            const int bx = job / tiles_n;
            const int by = job - bx * tiles_n;
            float acc[kMt][kNt][4];
#pragma unroll
            for (int m = 0; m < kMt; ++m)
#pragma unroll
                for (int n = 0; n < kNt; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[m][n][e] = 0.0f;

            auto load_px = [&](int kt, int stg) {
                const int k0 = kt * BK;
                __nv_bfloat16* dA = smem.ab.sA + stg * BM * BK;
                __nv_bfloat16* dB = smem.ab.sB + stg * BK * BM;
                const __nv_bfloat16* gA = Pb + static_cast<int64_t>(bx * BM) * M + k0;
                const __nv_bfloat16* gB = x_cur + static_cast<int64_t>(k0) * N + by * BM;
#pragma unroll
                for (int i = tid * 8; i < BM * BK; i += kThreads * 8) {
                    const int r = i / BK, col = i - r * BK;
                    astrai::cp_async<16>(dA + r * BK + Swz<BK>::col(col, r),
                                         gA + static_cast<int64_t>(r) * M + col);
                }
#pragma unroll
                for (int i = tid * 8; i < BK * BM; i += kThreads * 8) {
                    const int r = i / BM, col = i - r * BM;
                    astrai::cp_async<16>(dB + r * BM + Swz<BM>::col(col, r),
                                         gB + static_cast<int64_t>(r) * N + col);
                }
                astrai::cp_async_commit_group();
            };

            load_px(0, 0);
            for (int st = 0; st < n_ksteps; ++st) {
                if (st + 1 < n_ksteps) {
                    load_px(st + 1, (st + 1) & 1);
                    astrai::cp_async_wait_group<1>();
                } else {
                    astrai::cp_async_wait_group<0>();
                }
                __syncthreads();
                const __nv_bfloat16* cA = smem.ab.sA + (st & 1) * BM * BK;
                const __nv_bfloat16* cB = smem.ab.sB + (st & 1) * BK * BM;
#pragma unroll
                for (int ks = 0; ks < kKSegs; ++ks) {
                    unsigned fa[kMt][4];
                    const int a_col = ks * 16 + ((lane >> 4) << 3);
#pragma unroll
                    for (int m = 0; m < kMt; ++m) {
                        const int r = a_row_lane + m * 16;
                        astrai::ldmatrix_x4_lane<false>(
                            fa[m], smem_addr(cA + r * BK + Swz<BK>::col(a_col, r)));
                    }
                    const int b_row = ks * 16 + (lane & 15);
#pragma unroll
                    for (int n = 0; n < kNt; n += 2) {
                        unsigned fb[4];
                        const int b_col = wn * kWN + (n + (lane >> 4)) * 8;
                        astrai::ldmatrix_x4_lane<true>(
                            fb, smem_addr(cB + b_row * BM + Swz<BM>::col(b_col, b_row)));
#pragma unroll
                        for (int m = 0; m < kMt; ++m) {
                            Bf16Atom::fma(acc[m][n], fa[m], fb, acc[m][n]);
                            Bf16Atom::fma(acc[m][n + 1], fa[m], fb + 2, acc[m][n + 1]);
                        }
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int m = 0; m < kMt; ++m) {
                const int r0 = r_base + m * 16;
#pragma unroll
                for (int n = 0; n < kNt; ++n) {
                    const int c0 = c_base + n * 8;
                    smem.ep.sF[r0 * BM + c0] = acc[m][n][0];
                    smem.ep.sF[r0 * BM + c0 + 1] = acc[m][n][1];
                    smem.ep.sF[(r0 + 8) * BM + c0] = acc[m][n][2];
                    smem.ep.sF[(r0 + 8) * BM + c0 + 1] = acc[m][n][3];
                }
            }
            __syncthreads();
#pragma unroll
            for (int i = tid * 8; i < BM * BM; i += kThreads * 8) {
                const int r = i / BM, col = i - r * BM;
                const int gr = bx * BM + r, gc = by * BM + col;
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(x_cur + static_cast<int64_t>(gr) * N + gc);
                const __nv_bfloat16* xe = reinterpret_cast<const __nv_bfloat16*>(&xv);
                __nv_bfloat16 res[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    res[j] = __float2bfloat16_rn(fmaf(a, __bfloat162float(xe[j]), smem.ep.sF[i + j]));
                *reinterpret_cast<uint4*>(x_nxt + static_cast<int64_t>(gr) * N + gc) =
                    *reinterpret_cast<const uint4*>(res);
            }
            __syncthreads();
        }
        if (iter + 1 < steps) batch_barrier(bcnt, bgen, n_ctas, gen);
        x_cur = x_nxt;
    }
}

} // namespace astrai::newton_schulz::detail
