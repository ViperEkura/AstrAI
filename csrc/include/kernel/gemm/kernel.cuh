#pragma once
/* GEMM device entry kernels: cp.async staging, TMA staging, and Split-K reduce. */
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <api/native/gemm.h>
#include <datatype/element.cuh>
#include <epilogue/writer.cuh>
#include <kernel/gemm/mainloop.cuh>
#include <memory/pipeline.cuh>
#include <policy/gemm.cuh>
#include <scheduler.cuh>

namespace astrai {
namespace gemm {

namespace detail {

template <typename Policy, bool kUseTma, bool kRank3A = false, bool kRank3B = false>
DEVICE_FORCEINLINE void
run_gemm_cta(char* smem, const GemmParams& p, const GemmTmaContext<kRank3A, kRank3B>& tma = {}) {
    using Mainloop = GemmCollectiveMainloop<Policy>;
    using Epilogue = GemmCollectiveEpilogue<Policy>;
    using ElemA = typename Mainloop::ElemA;
    using ElemB = typename Mainloop::ElemB;
    using OutT = typename Policy::OutT;
    static_assert(Mainloop::kOutputReclaimsRings,
                  "output tile must fit the reclaimed operand smem");

    const int batch_id =
        p.split_k > 1 ? static_cast<int>(blockIdx.z) / p.split_k : static_cast<int>(blockIdx.z);
    const int split_id = p.split_k > 1 ? static_cast<int>(blockIdx.z) % p.split_k : 0;
    const ElemA* a = reinterpret_cast<const ElemA*>(p.a_ptr) +
                     (kUseTma ? int64_t{0} : int64_t(batch_id) * p.a_batch_stride);
    const ElemB* b = reinterpret_cast<const ElemB*>(p.b_ptr) +
                     (kUseTma ? int64_t{0} : int64_t(batch_id) * p.b_batch_stride);
    auto* out = reinterpret_cast<OutT*>(p.out_ptr) + int64_t(batch_id) * p.out_batch_stride;
    const uint8_t* a_mx =
        p.a_mx_scale ? p.a_mx_scale + int64_t(batch_id) * p.a_mx_batch_stride : nullptr;
    const uint8_t* b_mx =
        p.b_mx_scale ? p.b_mx_scale + int64_t(batch_id) * p.b_mx_batch_stride : nullptr;

    const int2 blk = GemmTileScheduler::tile(blockIdx, gridDim, p.raster);
    Mainloop mainloop(smem, a, b, p.m, p.n, p.k, p.a_ld, p.b_ld, threadIdx.x, blk, a_mx, b_mx,
                      p.a_mx_scale_ld, p.b_mx_scale_ld, split_id, p.split_k);
    typename Mainloop::AccTensor acc = {};
    if constexpr (kUseTma) {
        mainloop.prologue(tma);
        mainloop.accumulate(acc, tma);
        __syncthreads();
    } else {
        mainloop.prologue();
        mainloop.accumulate(acc);
        astrai::PipelineSync<Mainloop::kStages>{}.drain();
    }
    Epilogue epilogue(smem, p, blk.x, blk.y, threadIdx.x);
    if (p.split_k > 1) {
        epilogue.write_split_k(acc, p.split_k_buf + int64_t(blockIdx.z) * p.m * p.n);
    } else {
        epilogue.run(acc, out);
    }
}

} // namespace detail

template <typename Policy>
__global__ void __launch_bounds__(Policy::kCtaThreads, Policy::kMinCtas) gemm_kernel(GemmParams p) {
    extern __shared__ __align__(16) char gemm_smem[];
    detail::run_gemm_cta<Policy, false>(gemm_smem, p);
}

/*
 * TMA orchestrator (sm_90+, dual-congruous staging): rings sit on a 1024B-aligned
 * base (TMA swizzles the absolute smem address) with full/empty mbarriers past B.
 */
template <typename Policy, bool kRank3A, bool kRank3B>
__global__ void __launch_bounds__(Policy::kCtaThreads, Policy::kMinCtas)
    gemm_kernel_tma(GemmParams p,
                    const __grid_constant__ TmaMapParam tma_a,
                    const __grid_constant__ TmaMapParam tma_b) {
    using Mainloop = GemmCollectiveMainloop<Policy>;
    static_assert(!Policy::Smem::kDirectA && !Policy::Smem::kDirectB,
                  "TMA staging requires dual-congruous operands");
    extern __shared__ __align__(16) char gemm_smem[];
    char* smem = gemm_smem + ((-reinterpret_cast<uintptr_t>(gemm_smem)) & 1023u);
    const int batch_id =
        p.split_k > 1 ? static_cast<int>(blockIdx.z) / p.split_k : static_cast<int>(blockIdx.z);
    GemmTmaContext<kRank3A, kRank3B> tma{
        tma_a.opaque,
        tma_b.opaque,
        reinterpret_cast<uint64_t*>(smem + Mainloop::A::kBytes + Mainloop::B::kBytes),
        Mainloop::A::kDepth,
        batch_id,
    };
    if (threadIdx.x == 0) {
        for (int s = 0; s < Mainloop::A::kDepth; ++s) {
            astrai::mbarrier_init(tma.full(s), 1);
            astrai::mbarrier_init(tma.empty(s), Policy::kCtaThreads);
        }
    }
    __syncthreads();
    detail::run_gemm_cta<Policy, true>(smem, p, tma);
}

template <typename OutT = __nv_bfloat16>
__global__ void split_k_reduce_kernel(const float* __restrict__ partials,
                                      const __nv_bfloat16* __restrict__ bias,
                                      OutT* __restrict__ out,
                                      int split_k,
                                      int64_t mn,
                                      int n) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    const int b = blockIdx.y;
    const float* base = partials + int64_t(b) * split_k * mn + idx;
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s)
        sum += base[int64_t(s) * mn];
    if (bias) sum += __bfloat162float(bias[idx % n]);
    out[int64_t(b) * mn + idx] = ElemTrait<OutT>::from_float(sum);
}

} // namespace gemm
} // namespace astrai
