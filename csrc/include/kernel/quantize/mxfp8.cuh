#pragma once
/*
 * OCP MXFP8 per-32-block quantizer (UE8M0 exponent-only scales).
 * 8 threads collaborate per 32-element block along K: each thread loads
 * 4 elements, reduces local amax across 8 lanes via butterfly shuffle,
 * computes ceiling power-of-2 UE8M0 scale, and stores 4 packed FP8 bytes.
 */
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace astrai::quant {

template <typename InT> __device__ __forceinline__ float to_float(InT v);
template <> __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
template <> __device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_float<float>(float v) { return v; }

template <typename OutT> __device__ __forceinline__ uint8_t to_fp8_byte(float v);
template <> __device__ __forceinline__ uint8_t to_fp8_byte<__nv_fp8_e4m3>(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}
template <> __device__ __forceinline__ uint8_t to_fp8_byte<__nv_fp8_e5m2>(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E5M2));
}

template <typename OutT> __device__ __forceinline__ float fp8_inv_max();
template <> __device__ __forceinline__ float fp8_inv_max<__nv_fp8_e4m3>() { return 1.0f / 448.0f; }
template <> __device__ __forceinline__ float fp8_inv_max<__nv_fp8_e5m2>() {
    return 1.0f / 57344.0f;
}

template <typename InT, typename OutT>
__global__ void mxfp8_quantize_kernel(const InT* __restrict__ x,
                                      OutT* __restrict__ q,
                                      uint8_t* __restrict__ scales,
                                      int64_t num_blocks) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = tid >> 3;
    if (blk >= num_blocks)
        return;

    const int sub_lane = threadIdx.x & 7;
    const int64_t elem0 = (blk << 5) + (sub_lane << 2);

    float v0 = to_float(x[elem0 + 0]);
    float v1 = to_float(x[elem0 + 1]);
    float v2 = to_float(x[elem0 + 2]);
    float v3 = to_float(x[elem0 + 3]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t s_u8 = 127u;
    float inv_scale = 1.0f;
    if (amax > 0.0f) {
        const float ratio = amax * fp8_inv_max<OutT>();
        const uint32_t bits = __float_as_uint(ratio);
        // Ceiling to next power of 2 in IEEE-754 biased exponent [1, 254].
        int exp = static_cast<int>((bits + 0x7fffffu) >> 23);
        if (exp < 1)
            exp = 1;
        if (exp > 254)
            exp = 254;
        s_u8 = static_cast<uint8_t>(exp);
        inv_scale = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
    }

    uint32_t packed = static_cast<uint32_t>(to_fp8_byte<OutT>(v0 * inv_scale)) |
                      (static_cast<uint32_t>(to_fp8_byte<OutT>(v1 * inv_scale)) << 8) |
                      (static_cast<uint32_t>(to_fp8_byte<OutT>(v2 * inv_scale)) << 16) |
                      (static_cast<uint32_t>(to_fp8_byte<OutT>(v3 * inv_scale)) << 24);
    reinterpret_cast<uint32_t*>(q)[elem0 >> 2] = packed;
    if (sub_lane == 0)
        scales[blk] = s_u8;
}

} // namespace astrai::quant
