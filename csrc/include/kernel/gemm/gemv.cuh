#pragma once
/*
 * Fast single-launch small-M decode kernels (NT layout, M <= 16):
 *   - gemv_small_m_kernel: vectorized 16B uint4 warp-reduce for M = 1..2 (1-byte),
 *     M = 1..4 (BF16), and M = 1..8 (mixed W8A16).
 *   - gemv_mma_kernel: coalesced 16B LDG.128 + 4-SHFL transpose direct 16x16
 *     warp-MMA with intra-CTA K-reduction (4-8 KiB static smem, zero Split-K
 *     workspace, zero second launch) for native MMA pairs at M = 3..16 / 5..16.
 */

#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <api/native/gemm.h>
#include <datatype/element.cuh>
#include <mma/mma.cuh>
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

template <typename ElemA, typename ElemB, typename OutT, int kMaxM, bool kMxScale, bool kExactM>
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
#pragma unroll 2
    for (int64_t k_off = int64_t(lane) * Dot::kVec; k_off < p.k; k_off += int64_t(32) * Dot::kVec) {
        const auto bv = Dot::load_b(b_row + k_off);
        const int64_t k_blk = k_off >> 5;
        const float sb_mx = kMxScale ? ue8m0_to_float(__ldg(b_mx_row + k_blk)) : 1.0f;
#pragma unroll
        for (int r = 0; r < kMaxM; ++r) {
            if (kExactM || r < m) {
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
        if (kExactM || r < m) {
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
            if (kExactM || r < m) {
                const float a_sc = p.a_scale ? (p.a_scale_m > 0 ? p.a_scale[r] : *p.a_scale) : 1.0f;
                out_base[int64_t(r) * p.out_ld + col] =
                    ElemTrait<OutT>::from_float(out_v[r] * (a_sc * b_sc) + bias_v);
            }
        }
    }
}

template <typename T, bool kUseMxOp> struct GemvMmaOp {
    using type = astrai::MmaOp<T, T, typename astrai::MmaShapeFor<T>::type>;
};

template <typename T> struct GemvMmaOp<T, true> {
    using type = astrai::MxMmaOp<T>;
};

DEVICE_FORCEINLINE unsigned ldg_u32_pred(const char* ptr, bool valid) {
    return valid ? __ldg(reinterpret_cast<const unsigned*>(ptr)) : 0u;
}

/*
 * 4-lane coalesced 16B load (64 contiguous bytes = 2 MMA K-steps) followed by
 * a 4-SHFL 4x4 butterfly transpose into per-lane MMA fragment words:
 *   out.x = step0 lo, out.y = step0 hi, out.z = step1 lo, out.w = step1 hi.
 */
DEVICE_FORCEINLINE uint4 ldg_u4_mma2(const char* row_base, int64_t off64, int t, bool valid) {
    const uint4 v = valid ? __ldg(reinterpret_cast<const uint4*>(row_base + off64 + t * 16))
                          : make_uint4(0, 0, 0, 0);
    const bool odd = (t & 1) != 0;
    const bool hi = (t & 2) != 0;
    const unsigned p0 = __shfl_xor_sync(0xffffffffu, odd ? v.x : v.y, 1);
    const unsigned p1 = __shfl_xor_sync(0xffffffffu, odd ? v.z : v.w, 1);
    const unsigned r0 = odd ? p0 : v.x;
    const unsigned r1 = odd ? v.y : p0;
    const unsigned r2 = odd ? p1 : v.z;
    const unsigned r3 = odd ? v.w : p1;
    const unsigned q0 = __shfl_xor_sync(0xffffffffu, hi ? r0 : r2, 2);
    const unsigned q1 = __shfl_xor_sync(0xffffffffu, hi ? r1 : r3, 2);
    return make_uint4(hi ? q0 : r0, hi ? q1 : r1, hi ? r2 : q0, hi ? r3 : q1);
}

template <typename Elem, typename OutT, bool kUseMxOp, bool kMxScale, bool kHalfM, int kWarps = 8>
__global__ void __launch_bounds__(kWarps * 32) gemv_mma_kernel(GemmParams p) {
    using MmaOp = typename GemvMmaOp<Elem, kUseMxOp>::type;
    constexpr int kElemBytes = static_cast<int>(sizeof(Elem));
    static_assert(MmaOp::Shape::kK * kElemBytes == 32,
                  "direct warp-MMA decode expects 32B K-step per MMA atom");

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col0 = static_cast<int>(blockIdx.x) * 16;
    const int row0 = static_cast<int>(blockIdx.y) * 16;
    const int batch_id = static_cast<int>(blockIdx.z);

    const int row_lo = row0 + g;
    const int row_hi = row0 + g + 8;
    const bool valid_a0 = row_lo < p.m;
    const bool valid_a1 = !kHalfM && (row_hi < p.m);
    const bool valid_b0 = (col0 + g) < p.n;
    const bool valid_b1 = (col0 + 8 + g) < p.n;

    const int64_t a_ld_b = int64_t(p.a_ld) * kElemBytes;
    const int64_t b_ld_b = int64_t(p.b_ld) * kElemBytes;
    const char* a_base = reinterpret_cast<const char*>(p.a_ptr) +
                         (int64_t(batch_id) * p.a_batch_stride) * kElemBytes;
    const char* b_base = reinterpret_cast<const char*>(p.b_ptr) +
                         (int64_t(batch_id) * p.b_batch_stride) * kElemBytes;
    const char* a_row0_base = a_base + int64_t(row_lo) * a_ld_b;
    const char* a_row1_base = a_base + int64_t(row_hi) * a_ld_b;
    const char* b_row0_base = b_base + int64_t(col0 + g) * b_ld_b;
    const char* b_row1_base = b_base + int64_t(col0 + 8 + g) * b_ld_b;

    const int mx_a_row = row0 + g + (t & 1) * 8;
    const bool valid_mx_a = kMxScale && (t < 2) && (mx_a_row < p.m);
    const bool valid_mx_b0 = kMxScale && (t == 0) && valid_b0;
    const bool valid_mx_b1 = kMxScale && (t == 0) && valid_b1;
    const uint8_t* a_mx_p = kMxScale ? (p.a_mx_scale + int64_t(batch_id) * p.a_mx_batch_stride +
                                        int64_t(mx_a_row) * p.a_mx_scale_ld)
                                     : nullptr;
    const uint8_t* b_mx_p0 = kMxScale ? (p.b_mx_scale + int64_t(batch_id) * p.b_mx_batch_stride +
                                         int64_t(col0 + g) * p.b_mx_scale_ld)
                                      : nullptr;
    const uint8_t* b_mx_p1 = kMxScale ? (p.b_mx_scale + int64_t(batch_id) * p.b_mx_batch_stride +
                                         int64_t(col0 + 8 + g) * p.b_mx_scale_ld)
                                      : nullptr;

    const int64_t total_steps = (int64_t(p.k) * kElemBytes) >> 5;
    int64_t steps_per_warp = (total_steps + kWarps - 1) / kWarps;
    if (total_steps >= kWarps * 4) steps_per_warp = (steps_per_warp + 3) & ~int64_t(3);
    const int64_t s_begin = min(int64_t(warp_id) * steps_per_warp, total_steps);
    const int64_t s_end = min(s_begin + steps_per_warp, total_steps);

    typename MmaOp::CFrag acc0{};
    typename MmaOp::CFrag acc1{};

    auto step2_mma = [&](int64_t s, unsigned sfa, unsigned sfb0, unsigned sfb1, auto bid0,
                         auto bid1) {
        const int64_t off64 = s << 5;
        const uint4 a0 = ldg_u4_mma2(a_row0_base, off64, t, valid_a0);
        const uint4 a1 =
            kHalfM ? make_uint4(0, 0, 0, 0) : ldg_u4_mma2(a_row1_base, off64, t, valid_a1);
        const uint4 b0 = ldg_u4_mma2(b_row0_base, off64, t, valid_b0);
        const uint4 b1 = ldg_u4_mma2(b_row1_base, off64, t, valid_b1);
        typename MmaOp::AFrag af0{a0.x, a1.x, a0.y, a1.y};
        typename MmaOp::AFrag af1{a0.z, a1.z, a0.w, a1.w};
        typename MmaOp::BFrag bf00{b0.x, b0.y}, bf10{b1.x, b1.y};
        typename MmaOp::BFrag bf01{b0.z, b0.w}, bf11{b1.z, b1.w};
        if constexpr (kMxScale) {
            MmaOp::fma(acc0, af0, bf00, acc0, sfa, sfb0, bid0);
            MmaOp::fma(acc1, af0, bf10, acc1, sfa, sfb1, bid0);
            MmaOp::fma(acc0, af1, bf01, acc0, sfa, sfb0, bid1);
            MmaOp::fma(acc1, af1, bf11, acc1, sfa, sfb1, bid1);
        } else {
            MmaOp::fma(acc0, af0, bf00, acc0);
            MmaOp::fma(acc1, af0, bf10, acc1);
            MmaOp::fma(acc0, af1, bf01, acc0);
            MmaOp::fma(acc1, af1, bf11, acc1);
        }
    };

    auto step1_mma = [&](int64_t s, unsigned sfa, unsigned sfb0, unsigned sfb1) {
        const int64_t off = (s << 5) + t * 4;
        typename MmaOp::AFrag af;
        af[0] = ldg_u32_pred(a_row0_base + off, valid_a0);
        af[1] = kHalfM ? 0u : ldg_u32_pred(a_row1_base + off, valid_a1);
        af[2] = ldg_u32_pred(a_row0_base + off + 16, valid_a0);
        af[3] = kHalfM ? 0u : ldg_u32_pred(a_row1_base + off + 16, valid_a1);
        typename MmaOp::BFrag bf0, bf1;
        bf0[0] = ldg_u32_pred(b_row0_base + off, valid_b0);
        bf0[1] = ldg_u32_pred(b_row0_base + off + 16, valid_b0);
        bf1[0] = ldg_u32_pred(b_row1_base + off, valid_b1);
        bf1[1] = ldg_u32_pred(b_row1_base + off + 16, valid_b1);
        if constexpr (kMxScale) {
            MmaOp::fma(acc0, af, bf0, acc0, sfa, sfb0, std::integral_constant<int, 0>{});
            MmaOp::fma(acc1, af, bf1, acc1, sfa, sfb1, std::integral_constant<int, 0>{});
        } else {
            MmaOp::fma(acc0, af, bf0, acc0);
            MmaOp::fma(acc1, af, bf1, acc1);
        }
    };

    const bool mx_aligned4 =
        !kMxScale ||
        (((p.a_mx_scale_ld & 3) == 0) && ((p.b_mx_scale_ld & 3) == 0) &&
         ((reinterpret_cast<uintptr_t>(p.a_mx_scale) & 3) == 0) &&
         ((reinterpret_cast<uintptr_t>(p.b_mx_scale) & 3) == 0) && ((s_begin & 3) == 0));

    int64_t s = s_begin;
    if (mx_aligned4) {
        for (; s + 4 <= s_end; s += 4) {
            unsigned sfa = 0x7f7f7f7fu, sfb0 = 0x7f7f7f7fu, sfb1 = 0x7f7f7f7fu;
            if constexpr (kMxScale) {
                if (valid_mx_a) sfa = __ldg(reinterpret_cast<const unsigned*>(a_mx_p + s));
                if (valid_mx_b0) sfb0 = __ldg(reinterpret_cast<const unsigned*>(b_mx_p0 + s));
                if (valid_mx_b1) sfb1 = __ldg(reinterpret_cast<const unsigned*>(b_mx_p1 + s));
            }
            step2_mma(s + 0, sfa, sfb0, sfb1, std::integral_constant<int, 0>{},
                      std::integral_constant<int, 1>{});
            step2_mma(s + 2, sfa, sfb0, sfb1, std::integral_constant<int, 2>{},
                      std::integral_constant<int, 3>{});
        }
    }
    for (; s < s_end; ++s) {
        unsigned sfa = 0x7f7f7f7fu, sfb0 = 0x7f7f7f7fu, sfb1 = 0x7f7f7f7fu;
        if constexpr (kMxScale) {
            if (valid_mx_a) sfa = static_cast<unsigned>(__ldg(a_mx_p + s));
            if (valid_mx_b0) sfb0 = static_cast<unsigned>(__ldg(b_mx_p0 + s));
            if (valid_mx_b1) sfb1 = static_cast<unsigned>(__ldg(b_mx_p1 + s));
        }
        step1_mma(s, sfa, sfb0, sfb1);
    }

    using AccT = typename MmaOp::AccT;
    __shared__ AccT smem[kWarps][kHalfM ? 8 : 16][16];
    smem[warp_id][g][t * 2 + 0] = acc0[0];
    smem[warp_id][g][t * 2 + 1] = acc0[1];
    smem[warp_id][g][8 + t * 2 + 0] = acc1[0];
    smem[warp_id][g][8 + t * 2 + 1] = acc1[1];
    if constexpr (!kHalfM) {
        smem[warp_id][g + 8][t * 2 + 0] = acc0[2];
        smem[warp_id][g + 8][t * 2 + 1] = acc0[3];
        smem[warp_id][g + 8][8 + t * 2 + 0] = acc1[2];
        smem[warp_id][g + 8][8 + t * 2 + 1] = acc1[3];
    }
    __syncthreads();

    OutT* out_base = reinterpret_cast<OutT*>(p.out_ptr) + int64_t(batch_id) * p.out_batch_stride;
    constexpr int kOutElems = (kHalfM ? 8 : 16) * 16;
    for (int idx = threadIdx.x; idx < kOutElems; idx += kWarps * 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int gr = row0 + r;
        const int gc = col0 + c;
        if (gr < p.m && gc < p.n) {
            AccT sum = AccT{0};
#pragma unroll
            for (int w = 0; w < kWarps; ++w)
                sum += smem[w][r][c];
            const float a_sc = p.a_scale ? (p.a_scale_m > 0 ? p.a_scale[gr] : *p.a_scale) : 1.0f;
            const float b_sc = p.b_scale ? (p.b_scale_n > 0 ? p.b_scale[gc] : *p.b_scale) : 1.0f;
            const float bias_v =
                p.bias_ptr
                    ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.bias_ptr)[gc])
                    : 0.0f;
            out_base[int64_t(gr) * p.out_ld + gc] =
                ElemTrait<OutT>::from_float(static_cast<float>(sum) * (a_sc * b_sc) + bias_v);
        }
    }
}

} // namespace detail

template <typename ElemA, typename ElemB, typename OutT, bool kAllowMx>
inline bool launch_gemv_small_m(const GemmParams& p, cudaStream_t stream) {
    constexpr bool kNativeMma = std::is_same_v<ElemA, ElemB>;
    constexpr bool kCanMx =
        kAllowMx && (std::is_same_v<ElemA, __nv_fp8_e4m3> || std::is_same_v<ElemA, __nv_fp8_e5m2>);
    const bool has_mx = p.a_mx_scale != nullptr || p.b_mx_scale != nullptr;
    if (has_mx && !kCanMx) return false;

    // Native MMA pairs switch to single-launch 16x16 direct warp-MMA above M=2 (1B) / M=4 (2B).
    if constexpr (kNativeMma) {
        constexpr int kScalarLimit = sizeof(ElemA) == 1 ? 2 : 4;
        if (p.m > kScalarLimit) {
            constexpr int kWarps = 8;
            const dim3 grid(static_cast<unsigned>((p.n + 15) / 16),
                            static_cast<unsigned>((p.m + 15) / 16), static_cast<unsigned>(p.batch));
            const dim3 block(kWarps * 32);
            auto launch_mma = [&](auto mx_tag, auto half_tag) {
                constexpr bool kMx = decltype(mx_tag)::value;
                constexpr bool kHalf = decltype(half_tag)::value;
                detail::gemv_mma_kernel<ElemA, OutT, kCanMx, kMx, kHalf, kWarps>
                    <<<grid, block, 0, stream>>>(p);
                ASTRAI_LAUNCH_CHECK();
            };
            auto dispatch_half = [&](auto mx_tag) {
                if (p.m <= 8)
                    launch_mma(mx_tag, std::true_type{});
                else
                    launch_mma(mx_tag, std::false_type{});
            };
            if constexpr (kCanMx) {
                if (has_mx) {
                    dispatch_half(std::true_type{});
                    return true;
                }
            }
            dispatch_half(std::false_type{});
            return true;
        }
    }

    constexpr int kWarpsPerBlock = 4;
    const dim3 grid(static_cast<unsigned>((p.n + kWarpsPerBlock - 1) / kWarpsPerBlock),
                    static_cast<unsigned>(p.batch));
    const dim3 block(kWarpsPerBlock * 32);

    auto launch_scalar = [&](auto mx_tag) {
        constexpr bool kMx = decltype(mx_tag)::value;
        if (p.m == 1)
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 1, kMx, true>
                <<<grid, block, 0, stream>>>(p);
        else if (p.m == 2)
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 2, kMx, true>
                <<<grid, block, 0, stream>>>(p);
        else if (p.m == 4)
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 4, kMx, true>
                <<<grid, block, 0, stream>>>(p);
        else if (p.m < 4)
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 4, kMx, false>
                <<<grid, block, 0, stream>>>(p);
        else if (p.m == 8)
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 8, kMx, true>
                <<<grid, block, 0, stream>>>(p);
        else
            detail::gemv_small_m_kernel<ElemA, ElemB, OutT, 8, kMx, false>
                <<<grid, block, 0, stream>>>(p);
        ASTRAI_LAUNCH_CHECK();
    };
    if constexpr (kCanMx) {
        if (has_mx) {
            launch_scalar(std::true_type{});
            return true;
        }
    }
    launch_scalar(std::false_type{});
    return true;
}

} // namespace gemm
} // namespace astrai
