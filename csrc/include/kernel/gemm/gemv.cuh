#pragma once
/*
 * Fast vectorized warp-reduce GEMM/GEMV for decode shapes (M <= 8, NT layout):
 * avoids 64-row MMA tile waste, Split-K FP32 workspace allocation, and second
 * reduce kernel launch. Each warp computes one output column across all M rows,
 * loading weight B once via 16B uint4 transactions and reusing it across M.
 */

#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <api/native/gemm.h>
#include <datatype/element.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai {
namespace gemm {

namespace detail {

DEVICE_FORCEINLINE float ue8m0_to_float(uint8_t e) {
    if (e == 0) return __uint_as_float(0x00400000u);
    if (e == 255) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

template <typename T> DEVICE_FORCEINLINE float4 unpack_4x1b(uint32_t w) {
    if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
        const __half2 h0 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w & 0xffffu), __NV_E4M3);
        const __half2 h1 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if constexpr (std::is_same_v<T, __nv_fp8_e5m2>) {
        const __half2 h0 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w & 0xffffu), __NV_E5M2);
        const __half2 h1 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w >> 16), __NV_E5M2);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        const int8_t b0 = static_cast<int8_t>(w & 0xffu);
        const int8_t b1 = static_cast<int8_t>((w >> 8) & 0xffu);
        const int8_t b2 = static_cast<int8_t>((w >> 16) & 0xffu);
        const int8_t b3 = static_cast<int8_t>((w >> 24) & 0xffu);
        return make_float4(static_cast<float>(b0), static_cast<float>(b1), static_cast<float>(b2),
                           static_cast<float>(b3));
    }
}

DEVICE_FORCEINLINE float dot_f4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

template <typename ElemA, typename ElemB, typename OutT, int kMaxM, bool kMxScale>
__global__ void __launch_bounds__(128) gemv_small_m_kernel(GemmParams p) {
    constexpr int kWarpsPerBlock = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    const int batch_id = static_cast<int>(blockIdx.y);
    if (col >= p.n) return;

    const ElemA* a_base =
        reinterpret_cast<const ElemA*>(p.a_ptr) + int64_t(batch_id) * p.a_batch_stride;
    const ElemB* b_row = reinterpret_cast<const ElemB*>(p.b_ptr) +
                         int64_t(batch_id) * p.b_batch_stride + int64_t(col) * p.b_ld;
    OutT* out_base = reinterpret_cast<OutT*>(p.out_ptr) + int64_t(batch_id) * p.out_batch_stride;

    const uint8_t* a_mx_base = (kMxScale && p.a_mx_scale)
                                   ? (p.a_mx_scale + int64_t(batch_id) * p.a_mx_batch_stride)
                                   : nullptr;
    const uint8_t* b_mx_row = (kMxScale && p.b_mx_scale)
                                  ? (p.b_mx_scale + int64_t(batch_id) * p.b_mx_batch_stride +
                                     int64_t(col) * p.b_mx_scale_ld)
                                  : nullptr;

    const int m = p.m;
    const int k = p.k;

    float acc[kMaxM];
#pragma unroll
    for (int r = 0; r < kMaxM; ++r)
        acc[r] = 0.0f;

    if constexpr (std::is_same_v<ElemA, __nv_bfloat16> && std::is_same_v<ElemB, __nv_bfloat16>) {
        // 8 BF16 elements (16B uint4) per lane -> 256 elements (512B) per warp step.
        constexpr int kVec = 8;
        for (int64_t k_off = int64_t(lane) * kVec; k_off < k; k_off += int64_t(32) * kVec) {
            const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b_row + k_off));
            const float2 b0 = ElemTrait<__nv_bfloat16>::unpack2(bv.x);
            const float2 b1 = ElemTrait<__nv_bfloat16>::unpack2(bv.y);
            const float2 b2 = ElemTrait<__nv_bfloat16>::unpack2(bv.z);
            const float2 b3 = ElemTrait<__nv_bfloat16>::unpack2(bv.w);
#pragma unroll
            for (int r = 0; r < kMaxM; ++r) {
                if (kMaxM == 1 || r < m) {
                    const uint4 av =
                        __ldg(reinterpret_cast<const uint4*>(a_base + int64_t(r) * p.a_ld + k_off));
                    const float2 a0 = ElemTrait<__nv_bfloat16>::unpack2(av.x);
                    const float2 a1 = ElemTrait<__nv_bfloat16>::unpack2(av.y);
                    const float2 a2 = ElemTrait<__nv_bfloat16>::unpack2(av.z);
                    const float2 a3 = ElemTrait<__nv_bfloat16>::unpack2(av.w);
                    acc[r] = fmaf(a0.x, b0.x, acc[r]);
                    acc[r] = fmaf(a0.y, b0.y, acc[r]);
                    acc[r] = fmaf(a1.x, b1.x, acc[r]);
                    acc[r] = fmaf(a1.y, b1.y, acc[r]);
                    acc[r] = fmaf(a2.x, b2.x, acc[r]);
                    acc[r] = fmaf(a2.y, b2.y, acc[r]);
                    acc[r] = fmaf(a3.x, b3.x, acc[r]);
                    acc[r] = fmaf(a3.y, b3.y, acc[r]);
                }
            }
        }
    } else if constexpr (std::is_same_v<ElemA, int8_t> && std::is_same_v<ElemB, int8_t>) {
        // 16 INT8 elements (16B uint4) per lane using native __dp4a.
        constexpr int kVec = 16;
        int iacc[kMaxM];
#pragma unroll
        for (int r = 0; r < kMaxM; ++r)
            iacc[r] = 0;
        for (int64_t k_off = int64_t(lane) * kVec; k_off < k; k_off += int64_t(32) * kVec) {
            const int4 bv = __ldg(reinterpret_cast<const int4*>(b_row + k_off));
#pragma unroll
            for (int r = 0; r < kMaxM; ++r) {
                if (kMaxM == 1 || r < m) {
                    const int4 av =
                        __ldg(reinterpret_cast<const int4*>(a_base + int64_t(r) * p.a_ld + k_off));
                    iacc[r] = __dp4a(av.x, bv.x, iacc[r]);
                    iacc[r] = __dp4a(av.y, bv.y, iacc[r]);
                    iacc[r] = __dp4a(av.z, bv.z, iacc[r]);
                    iacc[r] = __dp4a(av.w, bv.w, iacc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kMaxM; ++r)
            acc[r] = static_cast<float>(iacc[r]);
    } else if constexpr (sizeof(ElemA) == 1 && sizeof(ElemB) == 1) {
        // 16 FP8 elements (16B uint4) per lane; 2 lanes cover one 32-element MX block.
        constexpr int kVec = 16;
        for (int64_t k_off = int64_t(lane) * kVec; k_off < k; k_off += int64_t(32) * kVec) {
            const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b_row + k_off));
            const float4 b0 = unpack_4x1b<ElemB>(bv.x);
            const float4 b1 = unpack_4x1b<ElemB>(bv.y);
            const float4 b2 = unpack_4x1b<ElemB>(bv.z);
            const float4 b3 = unpack_4x1b<ElemB>(bv.w);
            float sb_mx = 1.0f;
            const int64_t k_blk = k_off >> 5;
            if constexpr (kMxScale) sb_mx = ue8m0_to_float(__ldg(b_mx_row + k_blk));
#pragma unroll
            for (int r = 0; r < kMaxM; ++r) {
                if (kMaxM == 1 || r < m) {
                    const uint4 av =
                        __ldg(reinterpret_cast<const uint4*>(a_base + int64_t(r) * p.a_ld + k_off));
                    float dot = dot_f4(unpack_4x1b<ElemA>(av.x), b0) +
                                dot_f4(unpack_4x1b<ElemA>(av.y), b1) +
                                dot_f4(unpack_4x1b<ElemA>(av.z), b2) +
                                dot_f4(unpack_4x1b<ElemA>(av.w), b3);
                    if constexpr (kMxScale) {
                        const float sa_mx =
                            ue8m0_to_float(__ldg(a_mx_base + int64_t(r) * p.a_mx_scale_ld + k_blk));
                        dot *= sa_mx * sb_mx;
                    }
                    acc[r] += dot;
                }
            }
        }
    } else {
        // W8A16: BF16 A x INT8 B, 16 elements per lane (1 uint4 of B, 2 uint4 of A).
        constexpr int kVec = 16;
        for (int64_t k_off = int64_t(lane) * kVec; k_off < k; k_off += int64_t(32) * kVec) {
            const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b_row + k_off));
            const float4 b0 = unpack_4x1b<ElemB>(bv.x);
            const float4 b1 = unpack_4x1b<ElemB>(bv.y);
            const float4 b2 = unpack_4x1b<ElemB>(bv.z);
            const float4 b3 = unpack_4x1b<ElemB>(bv.w);
#pragma unroll
            for (int r = 0; r < kMaxM; ++r) {
                if (kMaxM == 1 || r < m) {
                    const uint4 av0 =
                        __ldg(reinterpret_cast<const uint4*>(a_base + int64_t(r) * p.a_ld + k_off));
                    const uint4 av1 = __ldg(
                        reinterpret_cast<const uint4*>(a_base + int64_t(r) * p.a_ld + k_off + 8));
                    const float2 a0 = ElemTrait<__nv_bfloat16>::unpack2(av0.x);
                    const float2 a1 = ElemTrait<__nv_bfloat16>::unpack2(av0.y);
                    const float2 a2 = ElemTrait<__nv_bfloat16>::unpack2(av0.z);
                    const float2 a3 = ElemTrait<__nv_bfloat16>::unpack2(av0.w);
                    const float2 a4 = ElemTrait<__nv_bfloat16>::unpack2(av1.x);
                    const float2 a5 = ElemTrait<__nv_bfloat16>::unpack2(av1.y);
                    const float2 a6 = ElemTrait<__nv_bfloat16>::unpack2(av1.z);
                    const float2 a7 = ElemTrait<__nv_bfloat16>::unpack2(av1.w);
                    acc[r] += a0.x * b0.x + a0.y * b0.y + a1.x * b0.z + a1.y * b0.w + a2.x * b1.x +
                              a2.y * b1.y + a3.x * b1.z + a3.y * b1.w + a4.x * b2.x + a4.y * b2.y +
                              a5.x * b2.z + a5.y * b2.w + a6.x * b3.x + a6.y * b3.y + a7.x * b3.z +
                              a7.y * b3.w;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kMaxM; ++r) {
        if (kMaxM == 1 || r < m) {
            float v = acc[r];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, offset);
            acc[r] = v;
        }
    }

    if (lane == 0) {
        const float b_sc = p.b_scale ? (p.b_scale_n > 0 ? p.b_scale[col] : *p.b_scale) : 1.0f;
        const float bias_v =
            p.bias_ptr ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.bias_ptr)[col])
                       : 0.0f;
#pragma unroll
        for (int r = 0; r < kMaxM; ++r) {
            if (kMaxM == 1 || r < m) {
                const float a_sc = p.a_scale ? (p.a_scale_m > 0 ? p.a_scale[r] : *p.a_scale) : 1.0f;
                out_base[int64_t(r) * p.out_ld + col] =
                    ElemTrait<OutT>::from_float(acc[r] * (a_sc * b_sc) + bias_v);
            }
        }
    }
}

} // namespace detail

template <typename ElemA, typename ElemB, typename OutT, bool kAllowMx>
inline bool launch_gemv_small_m(const GemmParams& p, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    const dim3 grid(static_cast<unsigned>((p.n + kWarpsPerBlock - 1) / kWarpsPerBlock),
                    static_cast<unsigned>(p.batch));
    const dim3 block(kWarpsPerBlock * 32);
    auto dispatch_m = [&](auto mx_tag) {
        constexpr bool kMx = decltype(mx_tag)::value;
        if (p.m == 1) {
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 1, kMx><<<grid, block, 0, stream>>>(p);
        } else if (p.m <= 4) {
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 4, kMx><<<grid, block, 0, stream>>>(p);
        } else {
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 8, kMx><<<grid, block, 0, stream>>>(p);
        }
    };
    const bool has_mx = p.a_mx_scale != nullptr || p.b_mx_scale != nullptr;
    if (has_mx) {
        if constexpr (kAllowMx && (std::is_same_v<ElemA, __nv_fp8_e4m3> ||
                                   std::is_same_v<ElemA, __nv_fp8_e5m2>)) {
            dispatch_m(std::true_type{});
            ASTRAI_LAUNCH_CHECK();
            return true;
        }
        return false;
    }
    dispatch_m(std::false_type{});
    ASTRAI_LAUNCH_CHECK();
    return true;
}

} // namespace gemm
} // namespace astrai
