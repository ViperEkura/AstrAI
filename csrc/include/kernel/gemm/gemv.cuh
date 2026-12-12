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
    if constexpr (std::is_same_v<T, __nv_fp8_e4m3> || std::is_same_v<T, __nv_fp8_e5m2>) {
        constexpr auto kFmt = std::is_same_v<T, __nv_fp8_e4m3> ? __NV_E4M3 : __NV_E5M2;
        const __half2 h0 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w & 0xffffu), kFmt);
        const __half2 h1 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w >> 16), kFmt);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        return make_float4(static_cast<float>(static_cast<int8_t>(w)),
                           static_cast<float>(static_cast<int8_t>(w >> 8)),
                           static_cast<float>(static_cast<int8_t>(w >> 16)),
                           static_cast<float>(static_cast<int8_t>(w >> 24)));
    }
}

DEVICE_FORCEINLINE float dot_f4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

/* Per-dtype vectorized B-load and A·B dot policy (shared by the single decode loop). */
template <typename ElemA, typename ElemB> struct GemvDot;

template <> struct GemvDot<__nv_bfloat16, __nv_bfloat16> {
    static constexpr int kVec = 8;
    using AccT = float;
    struct BVec {
        float2 b0, b1, b2, b3;
    };

    static DEVICE_FORCEINLINE BVec load_b(const __nv_bfloat16* p) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
        return {ElemTrait<__nv_bfloat16>::unpack2(v.x), ElemTrait<__nv_bfloat16>::unpack2(v.y),
                ElemTrait<__nv_bfloat16>::unpack2(v.z), ElemTrait<__nv_bfloat16>::unpack2(v.w)};
    }

    static DEVICE_FORCEINLINE void fma(const __nv_bfloat16* p, const BVec& b, float& acc) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
        const float2 a0 = ElemTrait<__nv_bfloat16>::unpack2(v.x);
        const float2 a1 = ElemTrait<__nv_bfloat16>::unpack2(v.y);
        const float2 a2 = ElemTrait<__nv_bfloat16>::unpack2(v.z);
        const float2 a3 = ElemTrait<__nv_bfloat16>::unpack2(v.w);
        acc = fmaf(a0.x, b.b0.x, acc);
        acc = fmaf(a0.y, b.b0.y, acc);
        acc = fmaf(a1.x, b.b1.x, acc);
        acc = fmaf(a1.y, b.b1.y, acc);
        acc = fmaf(a2.x, b.b2.x, acc);
        acc = fmaf(a2.y, b.b2.y, acc);
        acc = fmaf(a3.x, b.b3.x, acc);
        acc = fmaf(a3.y, b.b3.y, acc);
    }
};

template <> struct GemvDot<int8_t, int8_t> {
    static constexpr int kVec = 16;
    using AccT = int;
    using BVec = int4;

    static DEVICE_FORCEINLINE BVec load_b(const int8_t* p) {
        return __ldg(reinterpret_cast<const int4*>(p));
    }

    static DEVICE_FORCEINLINE void fma(const int8_t* p, const BVec& b, int& acc) {
        const int4 a = __ldg(reinterpret_cast<const int4*>(p));
        acc = __dp4a(a.x, b.x, acc);
        acc = __dp4a(a.y, b.y, acc);
        acc = __dp4a(a.z, b.z, acc);
        acc = __dp4a(a.w, b.w, acc);
    }
};

template <typename Fp8> struct GemvDotFp8 {
    static constexpr int kVec = 16;
    using AccT = float;
    struct BVec {
        float4 b0, b1, b2, b3;
    };

    static DEVICE_FORCEINLINE BVec load_b(const Fp8* p) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
        return {unpack_4x1b<Fp8>(v.x), unpack_4x1b<Fp8>(v.y), unpack_4x1b<Fp8>(v.z),
                unpack_4x1b<Fp8>(v.w)};
    }

    static DEVICE_FORCEINLINE float dot(const Fp8* p, const BVec& b) {
        const uint4 a = __ldg(reinterpret_cast<const uint4*>(p));
        return dot_f4(unpack_4x1b<Fp8>(a.x), b.b0) + dot_f4(unpack_4x1b<Fp8>(a.y), b.b1) +
               dot_f4(unpack_4x1b<Fp8>(a.z), b.b2) + dot_f4(unpack_4x1b<Fp8>(a.w), b.b3);
    }

    static DEVICE_FORCEINLINE void fma(const Fp8* p, const BVec& b, float& acc) {
        acc += dot(p, b);
    }
};

template <> struct GemvDot<__nv_fp8_e4m3, __nv_fp8_e4m3> : GemvDotFp8<__nv_fp8_e4m3> {};
template <> struct GemvDot<__nv_fp8_e5m2, __nv_fp8_e5m2> : GemvDotFp8<__nv_fp8_e5m2> {};

template <> struct GemvDot<__nv_bfloat16, int8_t> {
    static constexpr int kVec = 16;
    using AccT = float;
    struct BVec {
        float4 b0, b1, b2, b3;
    };

    static DEVICE_FORCEINLINE BVec load_b(const int8_t* p) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
        return {unpack_4x1b<int8_t>(v.x), unpack_4x1b<int8_t>(v.y), unpack_4x1b<int8_t>(v.z),
                unpack_4x1b<int8_t>(v.w)};
    }

    static DEVICE_FORCEINLINE float dot4(uint32_t lo, uint32_t hi, float4 b) {
        const float2 a0 = ElemTrait<__nv_bfloat16>::unpack2(lo);
        const float2 a1 = ElemTrait<__nv_bfloat16>::unpack2(hi);
        return a0.x * b.x + a0.y * b.y + a1.x * b.z + a1.y * b.w;
    }

    static DEVICE_FORCEINLINE void fma(const __nv_bfloat16* p, const BVec& b, float& acc) {
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(p));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(p + 8));
        acc += dot4(a0.x, a0.y, b.b0) + dot4(a0.z, a0.w, b.b1) + dot4(a1.x, a1.y, b.b2) +
               dot4(a1.z, a1.w, b.b3);
    }
};

template <typename ElemA, typename ElemB, typename OutT, int kMaxM, bool kMxScale>
__global__ void __launch_bounds__(128) gemv_small_m_kernel(GemmParams p) {
    using Dot = GemvDot<ElemA, ElemB>;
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
    const uint8_t* a_mx_base =
        kMxScale ? (p.a_mx_scale + int64_t(batch_id) * p.a_mx_batch_stride) : nullptr;
    const uint8_t* b_mx_row = kMxScale ? (p.b_mx_scale + int64_t(batch_id) * p.b_mx_batch_stride +
                                          int64_t(col) * p.b_mx_scale_ld)
                                       : nullptr;

    typename Dot::AccT acc[kMaxM]{};
    const int m = p.m;
    for (int64_t k_off = int64_t(lane) * Dot::kVec; k_off < p.k; k_off += int64_t(32) * Dot::kVec) {
        const auto bv = Dot::load_b(b_row + k_off);
        const int64_t k_blk = k_off >> 5;
        const float sb_mx = kMxScale ? ue8m0_to_float(__ldg(b_mx_row + k_blk)) : 1.0f;
#pragma unroll
        for (int r = 0; r < kMaxM; ++r) {
            if (kMaxM == 1 || r < m) {
                const ElemA* ap = a_base + int64_t(r) * p.a_ld + k_off;
                if constexpr (kMxScale) {
                    const float sa_mx =
                        ue8m0_to_float(__ldg(a_mx_base + int64_t(r) * p.a_mx_scale_ld + k_blk));
                    acc[r] += Dot::dot(ap, bv) * (sa_mx * sb_mx);
                } else {
                    Dot::fma(ap, bv, acc[r]);
                }
            }
        }
    }

    float out_v[kMaxM];
#pragma unroll
    for (int r = 0; r < kMaxM; ++r) {
        if (kMaxM == 1 || r < m) {
            float v = static_cast<float>(acc[r]);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, offset);
            out_v[r] = v;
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
                    ElemTrait<OutT>::from_float(out_v[r] * (a_sc * b_sc) + bias_v);
            }
        }
    }
}

} // namespace detail

template <typename ElemA, typename ElemB, typename OutT, bool kAllowMx>
inline bool launch_gemv_small_m(const GemmParams& p, cudaStream_t stream) {
    constexpr bool kCanMx =
        kAllowMx && (std::is_same_v<ElemA, __nv_fp8_e4m3> || std::is_same_v<ElemA, __nv_fp8_e5m2>);
    const bool has_mx = p.a_mx_scale != nullptr || p.b_mx_scale != nullptr;
    if (has_mx && !kCanMx) return false;

    constexpr int kWarpsPerBlock = 4;
    const dim3 grid(static_cast<unsigned>((p.n + kWarpsPerBlock - 1) / kWarpsPerBlock),
                    static_cast<unsigned>(p.batch));
    const dim3 block(kWarpsPerBlock * 32);

    auto launch = [&](auto mx_tag) {
        constexpr bool kMx = decltype(mx_tag)::value;
        if (p.m == 1)
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 1, kMx><<<grid, block, 0, stream>>>(p);
        else if (p.m <= 4)
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 4, kMx><<<grid, block, 0, stream>>>(p);
        else
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 8, kMx><<<grid, block, 0, stream>>>(p);
        ASTRAI_LAUNCH_CHECK();
    };
    if constexpr (kCanMx) {
        if (has_mx) {
            launch(std::true_type{});
            return true;
        }
    }
    launch(std::false_type{});
    return true;
}

} // namespace gemm
} // namespace astrai
