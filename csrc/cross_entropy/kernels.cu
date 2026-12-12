/*
 * Online cross-entropy and per-token logprobs CUDA kernels (pure CUDA, zero Torch headers).
 *
 * Shares astrai::block_reduce and astrai::ElemTrait with the rest of csrc/include,
 * instantiating only BF16/FP16/FP32 (no unused FP64 kernels).
 */

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <api/native/cross_entropy.h>
#include <arith/reduce.cuh>
#include <datatype/element.cuh>
#include <utils/define.cuh>
#include <utils/launch.cuh>

namespace astrai::cross_entropy {
namespace {

constexpr int kThreads = 256;

template <typename T>
constexpr float projection_scale_v = std::is_same_v<T, fp16> ? 32768.0f : 1.0f;

template <typename T, bool ComputeGradient>
__global__ void ce_forward_rows_kernel(T* __restrict__ logits,
                                       const int64_t* __restrict__ targets,
                                       float* __restrict__ maxima,
                                       float* __restrict__ log_sums,
                                       float* __restrict__ losses,
                                       int64_t vocab,
                                       int64_t ignore_index,
                                       float smoothing) {
    const int64_t row = blockIdx.x;
    const int64_t target = targets[row];
    assert(target == ignore_index || (target >= 0 && target < vocab));
    T* values = logits + row * vocab;
    if (target == ignore_index) {
        if (threadIdx.x == 0) {
            losses[row] = maxima[row] = log_sums[row] = 0.0f;
        }
        if constexpr (ComputeGradient) {
            for (int64_t col = threadIdx.x; col < vocab; col += kThreads) {
                values[col] = ElemTrait<T>::from_float(0.0f);
            }
        }
        return;
    }

    float lane_maximum = -INFINITY;
    float lane_sum = 0.0f;
    float lane_shifted_sum = 0.0f;
    int64_t lane_count = 0;
    if (threadIdx.x < vocab) {
        lane_maximum = ElemTrait<T>::to_float(values[threadIdx.x]);
        lane_sum = 1.0f;
        lane_count = 1;
    }
    for (int64_t col = threadIdx.x + kThreads; col < vocab; col += kThreads) {
        const float value = ElemTrait<T>::to_float(values[col]);
        const float difference = value - lane_maximum;
        const float factor = expf(-fabsf(difference));
        const bool higher = value > lane_maximum;
        lane_sum = higher ? fmaf(lane_sum, factor, 1.0f) : lane_sum + factor;
        if (smoothing != 0.0f) {
            lane_shifted_sum += higher ? -float(lane_count) * difference : difference;
        }
        lane_maximum = maximum_nan<float>{}(lane_maximum, value);
        ++lane_count;
    }

    const float maximum = block_reduce<kThreads, maximum_nan<float>>(lane_maximum, -INFINITY);
    const float sum = lane_count ? lane_sum * expf(lane_maximum - maximum) : 0.0f;
    const float log_sum = logf(block_reduce<kThreads, plus<float>>(sum, 0.0f));
    float shifted_sum = 0.0f;
    if (smoothing != 0.0f) {
        if (lane_count) {
            shifted_sum = lane_shifted_sum + float(lane_count) * (lane_maximum - maximum);
        }
        shifted_sum = block_reduce<kThreads, plus<float>>(shifted_sum, 0.0f);
    }

    if (threadIdx.x == 0) {
        maxima[row] = maximum;
        log_sums[row] = log_sum;
        losses[row] = (1.0f - smoothing) * (maximum - ElemTrait<T>::to_float(values[target])) +
                      log_sum - smoothing * shifted_sum / float(vocab);
    }
    if constexpr (ComputeGradient) {
        // Loss reads the target logit before any thread overwrites the row.
        __syncthreads();
        constexpr float kProjScale = projection_scale_v<T>;
        for (int64_t col = threadIdx.x; col < vocab; col += kThreads) {
            const float probability =
                expf((ElemTrait<T>::to_float(values[col]) - maximum) - log_sum);
            values[col] = ElemTrait<T>::from_float((probability - smoothing / float(vocab) -
                                                    (col == target ? 1.0f - smoothing : 0.0f)) *
                                                   kProjScale);
        }
    }
}

template <typename T>
__global__ void scale_precomputed_kernel(const float* __restrict__ raw,
                                         const float* __restrict__ scale,
                                         T* __restrict__ output,
                                         int64_t elements) {
    const float factor = scale[0] / projection_scale_v<T>;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += stride) {
        output[i] = ElemTrait<T>::from_float(raw[i] * factor);
    }
}

template <typename T>
__global__ void logprobs_forward_rows_kernel(const T* __restrict__ logits,
                                             const int64_t* __restrict__ targets,
                                             float* __restrict__ logprobs,
                                             float* __restrict__ lse,
                                             int64_t vocab,
                                             float inv_temp) {
    const int64_t row = blockIdx.x;
    const int64_t target = targets[row];
    assert(target >= 0 && target < vocab);
    const T* values = logits + row * vocab;
    float lane_maximum = -INFINITY;
    float lane_sum = 0.0f;
    int64_t lane_count = 0;
    if (threadIdx.x < vocab) {
        lane_maximum = ElemTrait<T>::to_float(values[threadIdx.x]) * inv_temp;
        lane_sum = 1.0f;
        lane_count = 1;
    }
    for (int64_t col = threadIdx.x + kThreads; col < vocab; col += kThreads) {
        const float value = ElemTrait<T>::to_float(values[col]) * inv_temp;
        const float difference = value - lane_maximum;
        const float factor = expf(-fabsf(difference));
        const bool higher = value > lane_maximum;
        lane_sum = higher ? fmaf(lane_sum, factor, 1.0f) : lane_sum + factor;
        lane_maximum = maximum_nan<float>{}(lane_maximum, value);
        ++lane_count;
    }
    const float maximum = block_reduce<kThreads, maximum_nan<float>>(lane_maximum, -INFINITY);
    const float sum = lane_count ? lane_sum * expf(lane_maximum - maximum) : 0.0f;
    const float row_lse = maximum + logf(block_reduce<kThreads, plus<float>>(sum, 0.0f));
    if (threadIdx.x == 0) {
        lse[row] = row_lse;
        logprobs[row] = ElemTrait<T>::to_float(values[target]) * inv_temp - row_lse;
    }
}

template <typename T>
__global__ void logprobs_backward_rows_kernel(T* __restrict__ logits,
                                              const int64_t* __restrict__ targets,
                                              const float* __restrict__ lse,
                                              const float* __restrict__ grad_logprobs,
                                              const float* __restrict__ max_abs_grad,
                                              int64_t vocab,
                                              float inv_temp) {
    const int64_t row = blockIdx.x;
    const int64_t target = targets[row];
    assert(target >= 0 && target < vocab);
    T* values = logits + row * vocab;
    const float max_abs = max_abs_grad[0];
    const float g_row = grad_logprobs[row];
    if (max_abs == 0.0f || g_row == 0.0f) {
        for (int64_t col = threadIdx.x; col < vocab; col += kThreads) {
            values[col] = ElemTrait<T>::from_float(0.0f);
        }
        return;
    }
    const float row_scale = (g_row / max_abs) * projection_scale_v<T>;
    const float row_lse = lse[row];
    for (int64_t col = threadIdx.x; col < vocab; col += kThreads) {
        const float probability = expf(ElemTrait<T>::to_float(values[col]) * inv_temp - row_lse);
        values[col] =
            ElemTrait<T>::from_float(((col == target ? 1.0f : 0.0f) - probability) * row_scale);
    }
}

template <typename Fn> void dispatch_float_dtype(DType dtype, Fn&& fn) {
    switch (dtype) {
    case DType::kBFloat16:
        fn(static_cast<bf16*>(nullptr));
        break;
    case DType::kFloat16:
        fn(static_cast<fp16*>(nullptr));
        break;
    case DType::kFloat32:
        fn(static_cast<float*>(nullptr));
        break;
    default:
        throw std::invalid_argument("ASTRAI: cross_entropy supports BF16, FP16, and FP32");
    }
}

} // namespace

void launch_ce_forward_rows(const CeRowsParams& p, cudaStream_t stream) {
    if (p.rows == 0) {
        return;
    }
    dispatch_float_dtype(p.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        auto* logits = static_cast<T*>(p.logits);
        if (p.compute_gradient) {
            ce_forward_rows_kernel<T, true>
                <<<p.rows, kThreads, 0, stream>>>(logits, p.targets, p.maxima, p.log_sums, p.losses,
                                                  p.vocab, p.ignore_index, p.smoothing);
        } else {
            ce_forward_rows_kernel<T, false>
                <<<p.rows, kThreads, 0, stream>>>(logits, p.targets, p.maxima, p.log_sums, p.losses,
                                                  p.vocab, p.ignore_index, p.smoothing);
        }
    });
    ASTRAI_LAUNCH_CHECK();
}

void launch_scale_precomputed(const ScalePrecomputedParams& p, cudaStream_t stream) {
    if (p.elements == 0) {
        return;
    }
    const int blocks =
        static_cast<int>(std::min<int64_t>(65535, (p.elements + kThreads - 1) / kThreads));
    dispatch_float_dtype(p.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        scale_precomputed_kernel<T><<<blocks, kThreads, 0, stream>>>(
            p.raw, p.scale, static_cast<T*>(p.output), p.elements);
    });
    ASTRAI_LAUNCH_CHECK();
}

void launch_logprobs_forward_rows(const LogprobsForwardRowsParams& p, cudaStream_t stream) {
    if (p.rows == 0) {
        return;
    }
    dispatch_float_dtype(p.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        logprobs_forward_rows_kernel<T><<<p.rows, kThreads, 0, stream>>>(
            static_cast<const T*>(p.logits), p.targets, p.logprobs, p.lse, p.vocab, p.inv_temp);
    });
    ASTRAI_LAUNCH_CHECK();
}

void launch_logprobs_backward_rows(const LogprobsBackwardRowsParams& p, cudaStream_t stream) {
    if (p.rows == 0) {
        return;
    }
    dispatch_float_dtype(p.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        logprobs_backward_rows_kernel<T>
            <<<p.rows, kThreads, 0, stream>>>(static_cast<T*>(p.logits), p.targets, p.lse,
                                              p.grad_logprobs, p.max_abs_grad, p.vocab, p.inv_temp);
    });
    ASTRAI_LAUNCH_CHECK();
}

} // namespace astrai::cross_entropy
