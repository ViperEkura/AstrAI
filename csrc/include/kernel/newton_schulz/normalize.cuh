#pragma once
/*
 * Deterministic vectorized Frobenius normalization kernels (pure CUDA, zero Torch):
 *   - BF16 in-place or FP32 -> BF16 conversion + norm + scale.
 *   - Fixed-order block-partial reduction (zero atomicAdd, zero memset for CUDA Graph replay).
 */

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace astrai::newton_schulz::detail {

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

} // namespace astrai::newton_schulz::detail
