/*
 * Fused SwiGLU CUDA kernels (pure CUDA, zero Torch headers).
 *
 * Vectorizes to 128-bit transactions (8 elements for BF16/FP16, 4 for FP32)
 * whenever the element count and base pointers satisfy alignment, falling back
 * to scalar loads for unaligned contiguous views.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include <api/native/swiglu.h>
#include <datatype/element.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::swiglu {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 4096;

template <typename T, int Width> struct alignas(sizeof(T) * Width) Pack {
    T values[Width];
};

DEVICE_FORCEINLINE float silu_fwd(float u, float g) {
    const float s = 1.0f / (1.0f + expf(-g));
    return u * g * s;
}

DEVICE_FORCEINLINE float2 silu_bwd(float dy, float u, float g) {
    const float s = 1.0f / (1.0f + expf(-g));
    const float du = dy * g * s;
    const float dg = dy * u * s * (1.0f + g * (1.0f - s));
    return make_float2(du, dg);
}

template <typename T, int Width>
__global__ void swiglu_forward_kernel(const T* __restrict__ up,
                                      const T* __restrict__ gate,
                                      T* __restrict__ out,
                                      int64_t n) {
    using Packed = Pack<T, Width>;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * Width;
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * Width; i < n;
         i += stride) {
        const Packed u = *reinterpret_cast<const Packed*>(up + i);
        const Packed g = *reinterpret_cast<const Packed*>(gate + i);
        Packed result;
#pragma unroll
        for (int j = 0; j < Width; ++j) {
            result.values[j] = ElemTrait<T>::from_float(
                silu_fwd(ElemTrait<T>::to_float(u.values[j]), ElemTrait<T>::to_float(g.values[j])));
        }
        *reinterpret_cast<Packed*>(out + i) = result;
    }
}

template <typename T, int Width>
__global__ void swiglu_backward_kernel(const T* __restrict__ grad,
                                       const T* __restrict__ up,
                                       const T* __restrict__ gate,
                                       T* __restrict__ grad_up,
                                       T* __restrict__ grad_gate,
                                       int64_t n) {
    using Packed = Pack<T, Width>;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * Width;
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * Width; i < n;
         i += stride) {
        const Packed dy = *reinterpret_cast<const Packed*>(grad + i);
        const Packed u = *reinterpret_cast<const Packed*>(up + i);
        const Packed g = *reinterpret_cast<const Packed*>(gate + i);
        Packed du, dg;
#pragma unroll
        for (int j = 0; j < Width; ++j) {
            const float2 grads =
                silu_bwd(ElemTrait<T>::to_float(dy.values[j]), ElemTrait<T>::to_float(u.values[j]),
                         ElemTrait<T>::to_float(g.values[j]));
            du.values[j] = ElemTrait<T>::from_float(grads.x);
            dg.values[j] = ElemTrait<T>::from_float(grads.y);
        }
        *reinterpret_cast<Packed*>(grad_up + i) = du;
        *reinterpret_cast<Packed*>(grad_gate + i) = dg;
    }
}

int grid_size(int64_t n, int width) {
    return static_cast<int>(
        std::min<int64_t>((n + kThreads * width - 1) / (kThreads * width), kMaxBlocks));
}

template <int Align, typename... Ptrs> bool all_aligned(Ptrs... ptrs) {
    constexpr uintptr_t kMask = Align - 1;
    return (((reinterpret_cast<uintptr_t>(ptrs)) | ...) & kMask) == 0;
}

template <typename T> void dispatch_fwd(const SwiGLUForwardParams& p, cudaStream_t stream) {
    constexpr int kVec = 16 / static_cast<int>(sizeof(T));
    const auto* up = static_cast<const T*>(p.up);
    const auto* gate = static_cast<const T*>(p.gate);
    auto* out = static_cast<T*>(p.out);
    if (p.numel >= 1024 && p.numel % kVec == 0 && all_aligned<16>(up, gate, out)) {
        swiglu_forward_kernel<T, kVec>
            <<<grid_size(p.numel, kVec), kThreads, 0, stream>>>(up, gate, out, p.numel);
    } else {
        swiglu_forward_kernel<T, 1>
            <<<grid_size(p.numel, 1), kThreads, 0, stream>>>(up, gate, out, p.numel);
    }
}

template <typename T> void dispatch_bwd(const SwiGLUBackwardParams& p, cudaStream_t stream) {
    constexpr int kVec = 16 / static_cast<int>(sizeof(T));
    const auto* grad = static_cast<const T*>(p.grad);
    const auto* up = static_cast<const T*>(p.up);
    const auto* gate = static_cast<const T*>(p.gate);
    auto* grad_up = static_cast<T*>(p.grad_up);
    auto* grad_gate = static_cast<T*>(p.grad_gate);
    if (p.numel >= 1024 && p.numel % kVec == 0 &&
        all_aligned<16>(grad, up, gate, grad_up, grad_gate)) {
        swiglu_backward_kernel<T, kVec><<<grid_size(p.numel, kVec), kThreads, 0, stream>>>(
            grad, up, gate, grad_up, grad_gate, p.numel);
    } else {
        swiglu_backward_kernel<T, 1><<<grid_size(p.numel, 1), kThreads, 0, stream>>>(
            grad, up, gate, grad_up, grad_gate, p.numel);
    }
}

} // namespace

void launch_swiglu_forward(const SwiGLUForwardParams& p, cudaStream_t stream) {
    if (p.numel == 0) {
        return;
    }
    switch (p.dtype) {
    case DType::kBFloat16:
        dispatch_fwd<bf16>(p, stream);
        break;
    case DType::kFloat16:
        dispatch_fwd<fp16>(p, stream);
        break;
    case DType::kFloat32:
        dispatch_fwd<float>(p, stream);
        break;
    default:
        throw std::invalid_argument("ASTRAI: swiglu supports BF16, FP16, and FP32");
    }
    ASTRAI_LAUNCH_CHECK();
}

void launch_swiglu_backward(const SwiGLUBackwardParams& p, cudaStream_t stream) {
    if (p.numel == 0) {
        return;
    }
    switch (p.dtype) {
    case DType::kBFloat16:
        dispatch_bwd<bf16>(p, stream);
        break;
    case DType::kFloat16:
        dispatch_bwd<fp16>(p, stream);
        break;
    case DType::kFloat32:
        dispatch_bwd<float>(p, stream);
        break;
    default:
        throw std::invalid_argument("ASTRAI: swiglu supports BF16, FP16, and FP32");
    }
    ASTRAI_LAUNCH_CHECK();
}

} // namespace astrai::swiglu
