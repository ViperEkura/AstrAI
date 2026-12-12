/*
 * Interleaved BF16 rotary embedding CUDA kernels (pure CUDA, zero Torch headers).
 *
 * Processes 4 elements (2 complex pairs) per thread step using hardware bfloat162
 * pack/unpack and 64-bit vectorized loads/stores when strides are 4-element aligned.
 * Inverse rotation simply negates sin(theta).
 */

#include <algorithm>
#include <cstdint>

#include <api/native/rotary_emb.h>
#include <datatype/element.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::rotary {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 2048;

template <bool Inverse> DEVICE_FORCEINLINE float2 rotate_pair(float2 v, float c, float s) {
    if constexpr (Inverse) {
        s = -s;
    }
    return make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

template <bool Inverse, bool AlignedInput>
__global__ void rotary_emb_kernel(const bf16* __restrict__ x,
                                  const float* __restrict__ freqs_cis,
                                  bf16* __restrict__ out,
                                  int tokens,
                                  int heads,
                                  int dim,
                                  int seq_len,
                                  int64_t stride0,
                                  int64_t stride1,
                                  int64_t head_stride) {
    const int chunks = dim >> 2;
    const int total = tokens * heads * chunks;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < total; c += gridDim.x * blockDim.x) {
        const int chunk = c % chunks;
        const int tmp = c / chunks;
        const int token = tmp / heads;
        const int64_t x_off = (seq_len ? (token / seq_len) * stride0 + (token % seq_len) * stride1
                                       : token * stride0) +
                              (tmp % heads) * head_stride + (chunk << 2);
        const int out_off = tmp * dim + (chunk << 2);
        const int f_off = ((token * chunks) + chunk) << 2;

        const float4 f = *reinterpret_cast<const float4*>(freqs_cis + f_off);
        float2 p0, p1;
        if constexpr (AlignedInput) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x + x_off);
            p0 = ElemTrait<bf16>::unpack2(raw.x);
            p1 = ElemTrait<bf16>::unpack2(raw.y);
        } else {
            p0 = make_float2(ElemTrait<bf16>::to_float(x[x_off]),
                             ElemTrait<bf16>::to_float(x[x_off + 1]));
            p1 = make_float2(ElemTrait<bf16>::to_float(x[x_off + 2]),
                             ElemTrait<bf16>::to_float(x[x_off + 3]));
        }

        const float2 r0 = rotate_pair<Inverse>(p0, f.x, f.y);
        const float2 r1 = rotate_pair<Inverse>(p1, f.z, f.w);
        *reinterpret_cast<uint2*>(out + out_off) =
            make_uint2(ElemTrait<bf16>::pack2(r0.x, r0.y), ElemTrait<bf16>::pack2(r1.x, r1.y));
    }
}

template <bool Inverse> void launch_rotary(const RotaryParams& p, cudaStream_t stream) {
    const int work = p.tokens * p.heads * (p.dim >> 2);
    if (work == 0) {
        return;
    }
    const int grid = std::min((work + kThreads - 1) / kThreads, kMaxBlocks);
    const bool aligned = ((reinterpret_cast<uintptr_t>(p.x) & 7u) == 0u) &&
                         ((p.stride0 & 3) == 0) && ((p.stride1 & 3) == 0) &&
                         ((p.head_stride & 3) == 0);
    const auto* x_ptr = static_cast<const bf16*>(p.x);
    auto* out_ptr = static_cast<bf16*>(p.out);
    if (aligned) {
        rotary_emb_kernel<Inverse, true>
            <<<grid, kThreads, 0, stream>>>(x_ptr, p.freqs_cis, out_ptr, p.tokens, p.heads, p.dim,
                                            p.seq_len, p.stride0, p.stride1, p.head_stride);
    } else {
        rotary_emb_kernel<Inverse, false>
            <<<grid, kThreads, 0, stream>>>(x_ptr, p.freqs_cis, out_ptr, p.tokens, p.heads, p.dim,
                                            p.seq_len, p.stride0, p.stride1, p.head_stride);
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
