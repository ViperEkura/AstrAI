#pragma once

#include <cstdint>
#include <cuda_fp8.h>
#include <type_traits>
#include <utils/define.cuh>

namespace astrai::mma {

#if (defined(__CUDA_ARCH_FEAT_SM120_ALL) ||                                                        \
     (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200))
inline constexpr bool kSm120BlockScaled = true;
#else
inline constexpr bool kSm120BlockScaled = false;
#endif

template <typename T> struct BlockScaledMma;

/* Block-scaled MXFP8 MMA (UE8M0); unit scales preserve ordinary FP8 semantics. */
#define ASTRAI_MX_MMA(Type, Format)                                                                \
    template <> struct BlockScaledMma<Type> {                                                      \
        template <int kByteId = 0>                                                                 \
        static DEVICE_FORCEINLINE void fma(float d[4],                                             \
                                           const unsigned a[4],                                    \
                                           const unsigned b[2],                                    \
                                           const float c[4],                                       \
                                           unsigned sfa,                                           \
                                           unsigned sfb,                                           \
                                           std::integral_constant<int, kByteId> = {}) {            \
            static_assert(kByteId >= 0 && kByteId < 4, "UE8M0 byte selector must be in [0, 3]");   \
            constexpr unsigned short byte_id = static_cast<unsigned short>(kByteId);               \
            constexpr unsigned short tid_id = 0;                                                   \
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale."                            \
                         "scale_vec::1X.m16n8k32.row.col.f32." Format "." Format                   \
                         ".f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "                      \
                         "{%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};"                  \
                         : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])                          \
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),       \
                           "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(sfa), "h"(byte_id),     \
                           "h"(tid_id), "r"(sfb), "h"(byte_id), "h"(tid_id));                      \
        }                                                                                          \
        static DEVICE_FORCEINLINE void                                                             \
        fma(float d[4], const unsigned a[4], const unsigned b[2], const float c[4]) {              \
            constexpr unsigned one = 0x7f7f7f7fu;                                                  \
            fma(d, a, b, c, one, one);                                                             \
        }                                                                                          \
    };

ASTRAI_MX_MMA(__nv_fp8_e4m3, "e4m3")
ASTRAI_MX_MMA(__nv_fp8_e5m2, "e5m2")
#undef ASTRAI_MX_MMA

/* UE8M0 block-scale tensor descriptors and SM120 m16n8k32 warp scale feeder. */
struct MxScaleArgs {
    const uint8_t* a = nullptr;
    const uint8_t* b = nullptr;
    int64_t a_ld = 0;
    int64_t b_ld = 0;
};

template <int kBlockM, int kBlockN, int kSegs>
DEVICE_FORCEINLINE bool mx_interior_ok(const MxScaleArgs& s,
                                       int64_t bm,
                                       int64_t bn,
                                       int64_t m,
                                       int64_t n,
                                       int64_t tile_begin,
                                       int64_t tile_count) {
    constexpr int kAlign = kSegs == 2 ? 4 : kSegs;
    return (bm * kBlockM + kBlockM <= m) && (bn * kBlockN + kBlockN <= n) &&
           ((tile_begin + tile_count) * kSegs <= s.a_ld) &&
           ((tile_begin + tile_count) * kSegs <= s.b_ld) &&
           (kSegs != 2 || ((tile_begin & 1) == 0 && (tile_count & 1) == 0)) &&
           ((s.a_ld & (kAlign - 1)) == 0) && ((s.b_ld & (kAlign - 1)) == 0) &&
           ((reinterpret_cast<uintptr_t>(s.a) & (kAlign - 1)) == 0) &&
           ((reinterpret_cast<uintptr_t>(s.b) & (kAlign - 1)) == 0);
}

namespace detail {

template <int kSegs> DEVICE_FORCEINLINE unsigned load_mx_fast(const uint8_t* p) {
    if constexpr (kSegs == 2 || kSegs == 4) return __ldg(reinterpret_cast<const uint32_t*>(p));
    return static_cast<unsigned>(__ldg(p));
}

template <int kSegs> DEVICE_FORCEINLINE unsigned load_mx_tail(const uint8_t* p, int64_t rem) {
    unsigned packed = 0x7f7f7f7fu;
#pragma unroll
    for (int s = 0; s < kSegs; ++s) {
        if (s < rem) packed = (packed & ~(0xffu << (s * 8))) | (unsigned(__ldg(p + s)) << (s * 8));
    }
    return packed;
}

template <bool kInterior> struct MxTailBounds {
    const int64_t a_row0, b_col0, kblk0, m, n, a_ld, b_ld;
    DEVICE_FORCEINLINE
    MxTailBounds(int64_t ar, int64_t bc, int64_t kb, int64_t m, int64_t n, int64_t al, int64_t bl)
        : a_row0(ar), b_col0(bc), kblk0(kb), m(m), n(n), a_ld(al), b_ld(bl) {}
};

template <> struct MxTailBounds<true> {
    DEVICE_FORCEINLINE MxTailBounds(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {
    }
};

} // namespace detail

template <typename MmaOp, int kMt, int kNt, int kSegs, bool kEnabled, bool kInterior>
struct MxScalePipe;

template <typename MmaOp, int kMt, int kNt, int kSegs, bool kInterior>
struct MxScalePipe<MmaOp, kMt, kNt, kSegs, false, kInterior> {
    struct PrefetchMask {};
    DEVICE_FORCEINLINE MxScalePipe() = default;
    DEVICE_FORCEINLINE void prologue(int64_t) {}
    DEVICE_FORCEINLINE void load_tile(int64_t) {}
    DEVICE_FORCEINLINE PrefetchMask prepare_prefetch(int64_t, int64_t) const { return {}; }
    template <typename C, typename A, typename B, typename Mt, typename Nt, typename Ks>
    DEVICE_FORCEINLINE void fma(C& c, const A& af, const B& bf, Mt, Nt, Ks) const {
        MmaOp::fma(c, af, bf, c);
    }
    template <typename Ks, typename Mt, typename Nt>
    DEVICE_FORCEINLINE void prefetch_b(PrefetchMask, Ks, Mt, Nt) {}
    template <typename Ks, typename Mt> DEVICE_FORCEINLINE void prefetch_a(PrefetchMask, Ks, Mt) {}
    DEVICE_FORCEINLINE void step(int64_t) {}
};

template <typename MmaOp, int kMt, int kNt, int kSegs, bool kInterior>
struct MxScalePipe<MmaOp, kMt, kNt, kSegs, true, kInterior>
    : private detail::MxTailBounds<kInterior> {
    using Bounds = detail::MxTailBounds<kInterior>;
    struct PrefetchMask {
        bool a, b;
    };

    const bool a_lane, b_lane;
    const int64_t a_step, b_step;
    const uint8_t* a_cur;
    const uint8_t* b_cur;
    unsigned sfa[kMt], sfb[kNt];

    DEVICE_FORCEINLINE MxScalePipe(const MxScaleArgs& s,
                                   int lane,
                                   int64_t a_row0,
                                   int64_t b_col0,
                                   int64_t kblk0,
                                   int64_t m,
                                   int64_t n)
        : Bounds(a_row0, b_col0, kblk0, m, n, s.a_ld, s.b_ld), a_lane((lane & 3) < 2),
          b_lane((lane & 3) == 0), a_step(int64_t(16) * s.a_ld), b_step(int64_t(8) * s.b_ld),
          a_cur(s.a + a_row0 * s.a_ld + kblk0), b_cur(s.b + b_col0 * s.b_ld + kblk0) {}

    DEVICE_FORCEINLINE void prologue(int64_t tile_count) {
        if constexpr (kInterior) {
            if (tile_count > 0) {
                load_fast(sfa, a_cur, a_step, a_lane);
                load_fast(sfb, b_cur, b_step, b_lane);
                constexpr int kStride = kSegs == 2 ? 4 : kSegs;
                a_cur += kStride;
                b_cur += kStride;
            }
        }
    }

    DEVICE_FORCEINLINE void load_tile(int64_t tile_index) {
        if constexpr (!kInterior) {
            const int64_t kblk = this->kblk0 + tile_index * kSegs;
            load_tail<16>(sfa, a_cur, a_step, a_lane, this->a_row0, this->m, this->a_ld - kblk);
            load_tail<8>(sfb, b_cur, b_step, b_lane, this->b_col0, this->n, this->b_ld - kblk);
            a_cur += kSegs;
            b_cur += kSegs;
        }
    }

    DEVICE_FORCEINLINE PrefetchMask prepare_prefetch(int64_t tile_index, int64_t tile_count) const {
        if constexpr (!kInterior) return {false, false};
        const bool next = (tile_index + 1 < tile_count) && (kSegs != 2 || (tile_index & 1) == 1);
        return {a_lane && next, b_lane && next};
    }

    template <typename C, typename A, typename B, typename Mt, typename Nt, typename Ks>
    DEVICE_FORCEINLINE void fma(C& c, const A& af, const B& bf, Mt, Nt, Ks ks) const {
        MmaOp::fma(c, af, bf, c, sfa[Mt::value], sfb[Nt::value], ks);
    }

    template <typename Ks, typename Mt, typename Nt>
    DEVICE_FORCEINLINE void prefetch_b(PrefetchMask mask, Ks, Mt, Nt) {
        if constexpr (kInterior && Ks::value == kSegs - 1 && Mt::value == kMt - 1)
            if (mask.b) sfb[Nt::value] = detail::load_mx_fast<kSegs>(b_cur + Nt::value * b_step);
    }

    template <typename Ks, typename Mt>
    DEVICE_FORCEINLINE void prefetch_a(PrefetchMask mask, Ks, Mt) {
        if constexpr (kInterior && Ks::value == kSegs - 1)
            if (mask.a) sfa[Mt::value] = detail::load_mx_fast<kSegs>(a_cur + Mt::value * a_step);
    }

    DEVICE_FORCEINLINE void step(int64_t tile_index) {
        if constexpr (kInterior) {
            if constexpr (kSegs == 2) {
                if ((tile_index & 1) == 0) {
#pragma unroll
                    for (int i = 0; i < kMt; ++i)
                        sfa[i] >>= 16;
#pragma unroll
                    for (int i = 0; i < kNt; ++i)
                        sfb[i] >>= 16;
                    return;
                }
            }
            constexpr int kStride = kSegs == 2 ? 4 : kSegs;
            a_cur += kStride;
            b_cur += kStride;
        }
    }

  private:
    template <int N>
    static DEVICE_FORCEINLINE void
    load_fast(unsigned (&dst)[N], const uint8_t* cur, int64_t step, bool ok) {
        if (!ok) return;
#pragma unroll
        for (int i = 0; i < N; ++i)
            dst[i] = detail::load_mx_fast<kSegs>(cur + int64_t(i) * step);
    }

    template <int kRowStride, int N>
    static DEVICE_FORCEINLINE void load_tail(unsigned (&dst)[N],
                                             const uint8_t* cur,
                                             int64_t step,
                                             bool ok,
                                             int64_t g0,
                                             int64_t ext,
                                             int64_t rem) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            dst[i] = (ok && g0 + i * kRowStride < ext)
                         ? detail::load_mx_tail<kSegs>(cur + int64_t(i) * step, rem)
                         : 0x7f7f7f7fu;
    }
};

} // namespace astrai::mma
