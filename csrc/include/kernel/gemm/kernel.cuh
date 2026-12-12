#pragma once
/* GEMM device entry kernels: cp.async staging, TMA staging, and Split-K reduce. */
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <api/native/gemm.h>
#include <datatype/element.cuh>
#include <kernel/gemm/epilogue.cuh>
#include <kernel/gemm/mainloop.cuh>
#include <kernel/gemm/scheduler.cuh>
#include <memory/pipeline.cuh>
#include <policy/gemm.cuh>

namespace astrai {
namespace gemm {

namespace detail {

template <typename Policy>
DEVICE_FORCEINLINE void finish_gemm_cta(char* smem,
                                        const GemmParams& p,
                                        int2 blk,
                                        typename Policy::Traits::AccTensor& acc) {
    using OutT = typename Policy::OutT;
    GemmCollectiveEpilogue<Policy> epilogue(smem, p, blk.x, blk.y, threadIdx.x);
    if (p.split_k > 1) {
        epilogue.write_split_k(acc, p.split_k_buf + int64_t(blockIdx.z) * p.m * p.n);
    } else {
        auto* out = reinterpret_cast<OutT*>(p.out_ptr) + int64_t(blockIdx.z) * p.out_batch_stride;
        epilogue.run(acc, out);
    }
}

} // namespace detail

template <typename Policy, bool kMxScale = false>
__global__ void __launch_bounds__(Policy::kCtaThreads, Policy::kMinCtas) gemm_kernel(GemmParams p) {
    using Mainloop = GemmCollectiveMainloop<Policy, kMxScale>;
    static_assert(Mainloop::kOutputReclaimsRings,
                  "output tile must fit the reclaimed operand smem");
    extern __shared__ __align__(16) char gemm_smem[];

    const int batch_id =
        p.split_k > 1 ? static_cast<int>(blockIdx.z) / p.split_k : static_cast<int>(blockIdx.z);
    const int split_id = p.split_k > 1 ? static_cast<int>(blockIdx.z) % p.split_k : 0;
    const auto* a = reinterpret_cast<const typename Mainloop::ElemA*>(p.a_ptr) +
                    int64_t(batch_id) * p.a_batch_stride;
    const auto* b = reinterpret_cast<const typename Mainloop::ElemB*>(p.b_ptr) +
                    int64_t(batch_id) * p.b_batch_stride;
    const uint8_t* a_mx = (kMxScale && p.a_mx_scale)
                              ? (p.a_mx_scale + int64_t(batch_id) * p.a_mx_batch_stride)
                              : nullptr;
    const uint8_t* b_mx = (kMxScale && p.b_mx_scale)
                              ? (p.b_mx_scale + int64_t(batch_id) * p.b_mx_batch_stride)
                              : nullptr;

    const int2 blk = GemmTileScheduler::tile(blockIdx, gridDim, p.raster);
    Mainloop mainloop(gemm_smem, a, b, p.m, p.n, p.k, p.a_ld, p.b_ld, threadIdx.x, blk, a_mx, b_mx,
                      p.a_mx_scale_ld, p.b_mx_scale_ld, split_id, p.split_k);
    typename Mainloop::AccTensor acc = {};
    mainloop.prologue();
    mainloop.accumulate(acc);
    astrai::PipelineSync<Mainloop::kStages>{}.drain();
    detail::finish_gemm_cta<Policy>(gemm_smem, p, blk, acc);
}

/*
 * TMA orchestrator (sm_90+, dual-congruous staging): dynamic smem starts at
 * CTA offset 0 (1024B-aligned, zero static smem) with full/empty mbarriers past B.
 * Empty barriers track warp arrivals (1 arrival per warp) instead of per-thread.
 */
template <typename Policy, bool kRank3A, bool kRank3B, bool kMxScale = false>
__global__ void __launch_bounds__(Policy::kCtaThreads, Policy::kMinCtas)
    gemm_kernel_tma(GemmParams p,
                    const __grid_constant__ TmaMapParam tma_a,
                    const __grid_constant__ TmaMapParam tma_b) {
    using Mainloop = GemmTmaMainloop<Policy, kMxScale>;
    static_assert(Mainloop::kOutputReclaimsRings,
                  "output tile must fit the reclaimed operand smem");
    static_assert(!Policy::Smem::kDirectA && !Policy::Smem::kDirectB,
                  "TMA staging requires dual-congruous operands");
    static_assert(Mainloop::A::kStageBytes % 1024 == 0 && Mainloop::B::kStageBytes % 1024 == 0,
                  "TMA ring stages must keep 1024B alignment for 128B swizzle");
    extern __shared__ __align__(1024) char gemm_tma_smem[];

    const int batch_id =
        p.split_k > 1 ? static_cast<int>(blockIdx.z) / p.split_k : static_cast<int>(blockIdx.z);
    const int split_id = p.split_k > 1 ? static_cast<int>(blockIdx.z) % p.split_k : 0;
    GemmTmaContext<kRank3A, kRank3B> tma{
        tma_a.opaque,
        tma_b.opaque,
        reinterpret_cast<uint64_t*>(gemm_tma_smem + Mainloop::A::kBytes + Mainloop::B::kBytes),
        Mainloop::A::kDepth,
        batch_id,
    };
    if ((threadIdx.x >> 5) == 0 && astrai::elect_one_sync()) {
        constexpr uint32_t kNumWarps = static_cast<uint32_t>(Policy::kCtaThreads / 32);
#pragma unroll
        for (int s = 0; s < Mainloop::A::kDepth; ++s) {
            astrai::mbarrier_init(tma.full(s), 1);
            astrai::mbarrier_init(tma.empty(s), kNumWarps);
        }
        astrai::fence_mbarrier_init_release_cluster();
    }
    __syncthreads();

    const uint8_t* a_mx = (kMxScale && p.a_mx_scale)
                              ? (p.a_mx_scale + int64_t(batch_id) * p.a_mx_batch_stride)
                              : nullptr;
    const uint8_t* b_mx = (kMxScale && p.b_mx_scale)
                              ? (p.b_mx_scale + int64_t(batch_id) * p.b_mx_batch_stride)
                              : nullptr;
    const int2 blk = GemmTileScheduler::tile(blockIdx, gridDim, p.raster);
    Mainloop mainloop(gemm_tma_smem, p.m, p.n, p.k, threadIdx.x, blk, a_mx, b_mx, p.a_mx_scale_ld,
                      p.b_mx_scale_ld, split_id, p.split_k);
    typename Mainloop::AccTensor acc = {};
    mainloop.prologue(tma);
    mainloop.accumulate(acc, tma);
    __syncthreads();
    detail::finish_gemm_cta<Policy>(gemm_tma_smem, p, blk, acc);
}

template <typename OutT = __nv_bfloat16>
__global__ void split_k_reduce_kernel(const float* __restrict__ partials,
                                      const __nv_bfloat16* __restrict__ bias,
                                      OutT* __restrict__ out,
                                      int split_k,
                                      int64_t mn,
                                      int n) {
    const int b = blockIdx.y;
    const int64_t vec_idx = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (vec_idx >= mn) return;
    const float* batch_in = partials + int64_t(b) * split_k * mn;
    OutT* batch_out = out + int64_t(b) * mn;
    if (vec_idx + 4 <= mn && (mn & 3) == 0) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < split_k; ++s) {
            const float4 v = *reinterpret_cast<const float4*>(batch_in + int64_t(s) * mn + vec_idx);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        if (bias) {
            const int c = static_cast<int>(vec_idx % n);
            float* acc_f = &acc.x;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = (c + 4 <= n) ? (c + e) : static_cast<int>((vec_idx + e) % n);
                acc_f[e] += __bfloat162float(bias[col]);
            }
        }
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc.x, acc.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc.z, acc.w);
            *reinterpret_cast<uint2*>(batch_out + vec_idx) = make_uint2(
                *reinterpret_cast<const unsigned*>(&p0), *reinterpret_cast<const unsigned*>(&p1));
        } else {
            batch_out[vec_idx + 0] = ElemTrait<OutT>::from_float(acc.x);
            batch_out[vec_idx + 1] = ElemTrait<OutT>::from_float(acc.y);
            batch_out[vec_idx + 2] = ElemTrait<OutT>::from_float(acc.z);
            batch_out[vec_idx + 3] = ElemTrait<OutT>::from_float(acc.w);
        }
        return;
    }
    for (int e = 0; e < 4 && vec_idx + e < mn; ++e) {
        const int64_t idx = vec_idx + e;
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s)
            sum += batch_in[int64_t(s) * mn + idx];
        if (bias) sum += __bfloat162float(bias[idx % n]);
        batch_out[idx] = ElemTrait<OutT>::from_float(sum);
    }
}

} // namespace gemm
} // namespace astrai
