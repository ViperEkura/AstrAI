/*
 * Interleaved (2n, 2n+1) and half-split (n, n + d/2) rotary embedding CUDA
 * kernels (pure CUDA, zero Torch headers).
 *
 * Maps a 3D thread block (chunk, head, token) directly onto [B, S, H, D] with
 * zero integer divisions, vectorizes to 128-bit transactions (falling back to
 * 64-bit and scalar for unaligned or odd-half shapes), and keeps freqs_cis in
 * registers while streaming across heads. Inverse rotation negates sin(theta).
 */

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <api/native/rotary_emb.h>
#include <datatype/element.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::rotary {
namespace {

constexpr int kTargetThreads = 128;
constexpr int kMaxBlockZ = 64;
constexpr int64_t kMaxGridYZ = 65535;
constexpr int64_t kMinGridBlocks = 512;

template <int Words> struct alignas(4 * Words) BitsPack {
    unsigned w[Words];
};

template <int Count> struct alignas(4 * Count) FloatPack {
    float v[Count];
};

template <bool Inverse> DEVICE_FORCEINLINE float2 rotate_pair(float2 v, float c, float s) {
    if constexpr (Inverse) {
        s = -s;
    }
    return make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

template <int Pairs> struct FreqPack {
    static constexpr int kFloat4s = Pairs / 2;
    float4 f[kFloat4s];

    static DEVICE_FORCEINLINE FreqPack load(const float* __restrict__ freqs_tok,
                                            int64_t pair_base) {
        FreqPack out;
        const float* base = freqs_tok + (pair_base << 1);
#pragma unroll
        for (int k = 0; k < kFloat4s; ++k) {
            out.f[k] = *reinterpret_cast<const float4*>(base + (k << 2));
        }
        return out;
    }
};

template <> struct FreqPack<1> {
    float c;
    float s;

    static DEVICE_FORCEINLINE FreqPack load(const float* __restrict__ freqs_tok,
                                            int64_t pair_base) {
        const int64_t off = pair_base << 1;
        return {freqs_tok[off], freqs_tok[off + 1]};
    }
};

template <typename T, bool Inverse, bool Interleaved, int Pairs>
DEVICE_FORCEINLINE void rotate_chunk(const T* __restrict__ x_h,
                                     T* __restrict__ out_h,
                                     int64_t half,
                                     int64_t pair_base,
                                     const FreqPack<Pairs>& freqs) {
    if constexpr (Pairs == 1) {
        const int64_t i0 = Interleaved ? (pair_base << 1) : pair_base;
        const int64_t i1 = Interleaved ? (i0 + 1) : (pair_base + half);
        const float2 r = rotate_pair<Inverse>(
            make_float2(ElemTrait<T>::to_float(x_h[i0]), ElemTrait<T>::to_float(x_h[i1])), freqs.c,
            freqs.s);
        out_h[i0] = ElemTrait<T>::from_float(r.x);
        out_h[i1] = ElemTrait<T>::from_float(r.y);
    } else if constexpr (ElemTrait<T>::kBytes == 2) {
        if constexpr (Interleaved) {
            const int64_t base = pair_base << 1;
            const BitsPack<Pairs> raw = *reinterpret_cast<const BitsPack<Pairs>*>(x_h + base);
            BitsPack<Pairs> out_pack;
#pragma unroll
            for (int k = 0; k < Pairs / 2; ++k) {
                const float4 fk = freqs.f[k];
                const float2 r0 =
                    rotate_pair<Inverse>(ElemTrait<T>::unpack2(raw.w[2 * k]), fk.x, fk.y);
                const float2 r1 =
                    rotate_pair<Inverse>(ElemTrait<T>::unpack2(raw.w[2 * k + 1]), fk.z, fk.w);
                out_pack.w[2 * k] = ElemTrait<T>::pack2(r0.x, r0.y);
                out_pack.w[2 * k + 1] = ElemTrait<T>::pack2(r1.x, r1.y);
            }
            *reinterpret_cast<BitsPack<Pairs>*>(out_h + base) = out_pack;
        } else {
            constexpr int kWords = Pairs / 2;
            const BitsPack<kWords> lo = *reinterpret_cast<const BitsPack<kWords>*>(x_h + pair_base);
            const BitsPack<kWords> hi =
                *reinterpret_cast<const BitsPack<kWords>*>(x_h + half + pair_base);
            BitsPack<kWords> out_lo, out_hi;
#pragma unroll
            for (int k = 0; k < kWords; ++k) {
                const float4 fk = freqs.f[k];
                const float2 a = ElemTrait<T>::unpack2(lo.w[k]);
                const float2 b = ElemTrait<T>::unpack2(hi.w[k]);
                const float2 r0 = rotate_pair<Inverse>(make_float2(a.x, b.x), fk.x, fk.y);
                const float2 r1 = rotate_pair<Inverse>(make_float2(a.y, b.y), fk.z, fk.w);
                out_lo.w[k] = ElemTrait<T>::pack2(r0.x, r1.x);
                out_hi.w[k] = ElemTrait<T>::pack2(r0.y, r1.y);
            }
            *reinterpret_cast<BitsPack<kWords>*>(out_h + pair_base) = out_lo;
            *reinterpret_cast<BitsPack<kWords>*>(out_h + half + pair_base) = out_hi;
        }
    } else {
        if constexpr (Interleaved) {
            constexpr int kElems = 2 * Pairs;
            const int64_t base = pair_base << 1;
            const FloatPack<kElems> raw = *reinterpret_cast<const FloatPack<kElems>*>(x_h + base);
            FloatPack<kElems> out_pack;
#pragma unroll
            for (int k = 0; k < Pairs / 2; ++k) {
                const float4 fk = freqs.f[k];
                const float2 r0 =
                    rotate_pair<Inverse>(make_float2(raw.v[4 * k], raw.v[4 * k + 1]), fk.x, fk.y);
                const float2 r1 = rotate_pair<Inverse>(
                    make_float2(raw.v[4 * k + 2], raw.v[4 * k + 3]), fk.z, fk.w);
                out_pack.v[4 * k] = r0.x;
                out_pack.v[4 * k + 1] = r0.y;
                out_pack.v[4 * k + 2] = r1.x;
                out_pack.v[4 * k + 3] = r1.y;
            }
            *reinterpret_cast<FloatPack<kElems>*>(out_h + base) = out_pack;
        } else {
            const FloatPack<Pairs> lo = *reinterpret_cast<const FloatPack<Pairs>*>(x_h + pair_base);
            const FloatPack<Pairs> hi =
                *reinterpret_cast<const FloatPack<Pairs>*>(x_h + half + pair_base);
            FloatPack<Pairs> out_lo, out_hi;
#pragma unroll
            for (int k = 0; k < Pairs / 2; ++k) {
                const float4 fk = freqs.f[k];
                const float2 r0 =
                    rotate_pair<Inverse>(make_float2(lo.v[2 * k], hi.v[2 * k]), fk.x, fk.y);
                const float2 r1 =
                    rotate_pair<Inverse>(make_float2(lo.v[2 * k + 1], hi.v[2 * k + 1]), fk.z, fk.w);
                out_lo.v[2 * k] = r0.x;
                out_lo.v[2 * k + 1] = r1.x;
                out_hi.v[2 * k] = r0.y;
                out_hi.v[2 * k + 1] = r1.y;
            }
            *reinterpret_cast<FloatPack<Pairs>*>(out_h + pair_base) = out_lo;
            *reinterpret_cast<FloatPack<Pairs>*>(out_h + half + pair_base) = out_hi;
        }
    }
}

template <typename T, bool Inverse, bool Interleaved, int Pairs>
__global__ void rotary_emb_kernel(const T* __restrict__ x,
                                  const float* __restrict__ freqs_cis,
                                  T* __restrict__ out,
                                  int64_t batch,
                                  int64_t seq_len,
                                  int64_t heads,
                                  int64_t dim,
                                  int64_t stride0,
                                  int64_t stride1,
                                  int64_t head_stride,
                                  int64_t freqs_stride0,
                                  int64_t freqs_stride1,
                                  int64_t heads_per_tile) {
    const int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.z + threadIdx.z;
    if (s >= seq_len) {
        return;
    }

    const int64_t half = dim >> 1;
    const int64_t chunks = half / Pairs;
    const int64_t h_start = static_cast<int64_t>(blockIdx.z) * heads_per_tile;
    const int64_t h_end = h_start + heads_per_tile < heads ? h_start + heads_per_tile : heads;
    const int64_t h0 = h_start + threadIdx.y;
    if (h0 >= h_end) {
        return;
    }

    const int64_t x_h_step = static_cast<int64_t>(blockDim.y) * head_stride;
    const int64_t out_h_step = static_cast<int64_t>(blockDim.y) * dim;
    const int64_t out_tok_stride = heads * dim;

    for (int64_t b = blockIdx.y; b < batch; b += gridDim.y) {
        const T* x_tok = x + b * stride0 + s * stride1;
        const float* freqs_tok = freqs_cis + b * freqs_stride0 + s * freqs_stride1;
        T* out_tok = out + (b * seq_len + s) * out_tok_stride;

        for (int64_t chunk = threadIdx.x; chunk < chunks; chunk += blockDim.x) {
            const int64_t pair_base = chunk * Pairs;
            const FreqPack<Pairs> freqs = FreqPack<Pairs>::load(freqs_tok, pair_base);

            const T* x_h = x_tok + h0 * head_stride;
            T* out_h = out_tok + h0 * dim;
            for (int64_t h = h0; h < h_end; h += blockDim.y, x_h += x_h_step, out_h += out_h_step) {
                rotate_chunk<T, Inverse, Interleaved, Pairs>(x_h, out_h, half, pair_base, freqs);
            }
        }
    }
}

bool ptr_aligned(const void* ptr, uintptr_t align_bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) & (align_bytes - 1)) == 0;
}

template <typename T, bool Interleaved, int Pairs> bool can_vectorize(const RotaryParams& p) {
    constexpr int kVecElems = Interleaved ? (2 * Pairs) : Pairs;
    constexpr uintptr_t kVecBytes = static_cast<uintptr_t>(kVecElems) * sizeof(T);
    const int64_t half = p.dim >> 1;
    if (half % Pairs != 0) {
        return false;
    }
    if (!ptr_aligned(p.x, kVecBytes) || !ptr_aligned(p.out, kVecBytes)) {
        return false;
    }
    if ((p.batch > 1 && p.stride0 % kVecElems != 0) ||
        (p.seq_len > 1 && p.stride1 % kVecElems != 0) ||
        (p.heads > 1 && p.head_stride % kVecElems != 0)) {
        return false;
    }
    return ptr_aligned(p.freqs_cis, 16) && (p.batch == 1 || (p.freqs_stride0 & 3) == 0) &&
           (p.seq_len == 1 || (p.freqs_stride1 & 3) == 0);
}

template <typename T, bool Inverse, bool Interleaved, int Pairs>
void launch_typed(const RotaryParams& p, cudaStream_t stream) {
    const int64_t chunks = (p.dim >> 1) / Pairs;
    const int bx = static_cast<int>(std::min<int64_t>(chunks, kTargetThreads));
    const int max_by = std::max(1, kTargetThreads / bx);
    const int by = static_cast<int>(std::min<int64_t>(p.heads, max_by));
    const int max_bz = std::min(kMaxBlockZ, std::max(1, kTargetThreads / (bx * by)));
    const int bz = static_cast<int>(std::min<int64_t>(p.seq_len, max_bz));

    const int64_t gx = (p.seq_len + bz - 1) / bz;
    const int64_t gy = std::min<int64_t>(p.batch, kMaxGridYZ);
    int64_t gz = 1;
    int64_t heads_per_tile = p.heads;
    if (gx * gy < kMinGridBlocks && p.heads > by) {
        const int64_t max_tiles = (p.heads + by - 1) / by;
        const int64_t desired_tiles = (kMinGridBlocks + gx * gy - 1) / (gx * gy);
        gz = std::min(std::min(max_tiles, desired_tiles), kMaxGridYZ);
        heads_per_tile = (p.heads + gz - 1) / gz;
    }

    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy),
                    static_cast<unsigned>(gz));
    const dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by),
                     static_cast<unsigned>(bz));
    rotary_emb_kernel<T, Inverse, Interleaved, Pairs><<<grid, block, 0, stream>>>(
        static_cast<const T*>(p.x), p.freqs_cis, static_cast<T*>(p.out), p.batch, p.seq_len,
        p.heads, p.dim, p.stride0, p.stride1, p.head_stride, p.freqs_stride0, p.freqs_stride1,
        heads_per_tile);
}

template <typename T, bool Inverse, bool Interleaved>
void dispatch_vec(const RotaryParams& p, cudaStream_t stream) {
    constexpr int kWidePairs =
        Interleaved ? (16 / static_cast<int>(sizeof(T)) / 2) : (16 / static_cast<int>(sizeof(T)));
    constexpr int kMidPairs = kWidePairs / 2;
    if (can_vectorize<T, Interleaved, kWidePairs>(p)) {
        launch_typed<T, Inverse, Interleaved, kWidePairs>(p, stream);
    } else if constexpr (kMidPairs >= 2) {
        if (can_vectorize<T, Interleaved, kMidPairs>(p)) {
            launch_typed<T, Inverse, Interleaved, kMidPairs>(p, stream);
            return;
        }
        launch_typed<T, Inverse, Interleaved, 1>(p, stream);
    } else {
        launch_typed<T, Inverse, Interleaved, 1>(p, stream);
    }
}

template <typename T, bool Inverse> void dispatch_mode(const RotaryParams& p, cudaStream_t stream) {
    if (p.interleaved) {
        dispatch_vec<T, Inverse, true>(p, stream);
    } else {
        dispatch_vec<T, Inverse, false>(p, stream);
    }
}

template <bool Inverse> void launch_rotary(const RotaryParams& p, cudaStream_t stream) {
    if (p.batch == 0 || p.seq_len == 0 || p.heads == 0 || p.dim == 0) {
        return;
    }
    switch (p.dtype) {
    case DType::kBFloat16:
        dispatch_mode<bf16, Inverse>(p, stream);
        break;
    case DType::kFloat16:
        dispatch_mode<fp16, Inverse>(p, stream);
        break;
    case DType::kFloat32:
        dispatch_mode<float, Inverse>(p, stream);
        break;
    default:
        throw std::invalid_argument("ASTRAI: rotary_emb supports BF16, FP16, and FP32");
    }
    ASTRAI_LAUNCH_CHECK();
}

} // namespace

void launch_rotary_forward(const RotaryParams& p, cudaStream_t stream) {
    launch_rotary<false>(p, stream);
}

void launch_rotary_backward(const RotaryParams& p, cudaStream_t stream) {
    launch_rotary<true>(p, stream);
}

} // namespace astrai::rotary
