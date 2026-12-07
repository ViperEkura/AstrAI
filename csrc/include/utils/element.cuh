/*
 * Element access shared by the GDN and MLA kernels.
 *
 * The dispatched element type is at::Half / at::BFloat16, not the CUDA struct:
 * the two are layout-compatible but distinct C++ types, and their conversions
 * are what round-trips through float with the reference implementations'
 * rounding (both round to nearest, as ``Tensor.to(dtype)`` does).
 */
#pragma once

#include <torch/types.h>

namespace astrai {
namespace detail {

__device__ __forceinline__ float to_float(float value) { return value; }
__device__ __forceinline__ float to_float(at::Half value) { return static_cast<float>(value); }
__device__ __forceinline__ float to_float(at::BFloat16 value) { return static_cast<float>(value); }

__device__ __forceinline__ void from_float(float* out, float value) { *out = value; }
__device__ __forceinline__ void from_float(at::Half* out, float value) {
    *out = static_cast<at::Half>(value);
}
__device__ __forceinline__ void from_float(at::BFloat16* out, float value) {
    *out = static_cast<at::BFloat16>(value);
}

} // namespace detail
} // namespace astrai
