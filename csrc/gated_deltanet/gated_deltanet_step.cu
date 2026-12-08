/*
 * Fused Gated DeltaNet decode step.
 *
 * One token of the delta rule is five small tensor passes in torch:
 * normalize q/k, decay the state, predict the current value, write the error
 * back, read the new state out. Every one of those materializes a [B, H, K, V]
 * temporary, so a decode token moves several times the state through HBM for
 * arithmetic that touches each element twice.
 *
 * The state columns are independent: the decay, the prediction and the write
 * all act on one column of S, and neither the gate nor the write gate couples
 * columns. A tile of columns is therefore a whole problem: one block owns a
 * 32-column tile, stages its decayed state columns into shared memory once from
 * HBM, computes prediction and delta, and writes the updated state back once.
 *
 * Row-major layout [B, H, K, V] keeps every access coalesced: the threads of a
 * block differ only in the column, so one step of the row loop is one
 * contiguous 128B transaction.
 */

#include <c10/cuda/CUDAGuard.h>
#include <ATen/ATen.h>
#include <torch/types.h>

#include <cmath>
#include <limits>

#include <api/torch/dispatch.cuh>
#include <api/torch/gated_deltanet.h>
#include <datatype/element.cuh>
#include <utils/launch.cuh>

namespace {

constexpr int kTileColumns = 32;
constexpr float kNormEps = 1e-6f;
constexpr int kMaxKeyDim = 128;

using astrai::ElemTrait;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = kTileColumns / 2; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <typename T>
__global__ void gated_deltanet_step_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                           const T* __restrict__ v, const float* __restrict__ g,
                                           const float* __restrict__ beta,
                                           const float* __restrict__ state, T* __restrict__ out,
                                           float* __restrict__ next_state, int heads,
                                           int key_dim, int value_dim, float scale) {
    extern __shared__ float smem[];
    float* s_q = smem;              // key_dim
    float* s_k = s_q + key_dim;     // key_dim
    float* s_tile = s_k + key_dim;  // key_dim * kTileColumns

    const int bh = blockIdx.y;
    const int column = blockIdx.x * kTileColumns + threadIdx.x;
    const bool live = column < value_dim;

    float q_square = 0.0f;
    float k_square = 0.0f;
    for (int r = threadIdx.x; r < key_dim; r += kTileColumns) {
        const float qv = ElemTrait<T>::to_float(q[bh * key_dim + r]);
        const float kv = ElemTrait<T>::to_float(k[bh * key_dim + r]);
        q_square = fmaf(qv, qv, q_square);
        k_square = fmaf(kv, kv, k_square);
    }
    const float q_scale = rsqrtf(warp_sum(q_square) + kNormEps) * scale;
    const float k_scale = rsqrtf(warp_sum(k_square) + kNormEps);
    for (int r = threadIdx.x; r < key_dim; r += kTileColumns) {
        s_q[r] = ElemTrait<T>::to_float(q[bh * key_dim + r]) * q_scale;
        s_k[r] = ElemTrait<T>::to_float(k[bh * key_dim + r]) * k_scale;
    }
    __syncwarp();

    const int base = bh * key_dim * value_dim;
    const float decay = expf(g[bh]);
    const float write = beta[bh];

    float prediction = 0.0f;
    for (int r = 0; r < key_dim; ++r) {
        const float decayed = live ? state[base + r * value_dim + column] * decay : 0.0f;
        s_tile[r * kTileColumns + threadIdx.x] = decayed;
        prediction = fmaf(decayed, s_k[r], prediction);
    }

    const float value = live ? ElemTrait<T>::to_float(v[bh * value_dim + column]) : 0.0f;
    const float delta = (value - prediction) * write;

    float output = 0.0f;
    for (int r = 0; r < key_dim; ++r) {
        const float updated = fmaf(s_k[r], delta, s_tile[r * kTileColumns + threadIdx.x]);
        if (live) {
            next_state[base + r * value_dim + column] = updated;
        }
        output = fmaf(updated, s_q[r], output);
    }
    if (live) {
        out[bh * value_dim + column] = ElemTrait<T>::from_float(output);
    }
}

} // namespace

namespace astrai {
namespace gdn {

std::vector<torch::Tensor> gated_deltanet_step(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                               torch::Tensor g, torch::Tensor beta,
                                               torch::Tensor state, double scale) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && g.is_cuda() && beta.is_cuda() &&
                    state.is_cuda(),
                "q/k/v/g/beta/state must be on CUDA");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.device() == g.device() &&
                    q.device() == beta.device() && q.device() == state.device(),
                "all step inputs must be on the same CUDA device");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
                "a decode step takes q/k/v as [B, H, D] (the sequence axis is absent)");
    TORCH_CHECK(g.dim() == 2 && beta.dim() == 2, "g/beta must be [B, H]");
    TORCH_CHECK(q.sizes() == k.sizes(), "q and k must share [B, H, K]");
    TORCH_CHECK(q.size(0) == v.size(0) && q.size(1) == v.size(1),
                "q/k/v must share batch and head count");
    TORCH_CHECK(g.sizes() == beta.sizes() && g.size(0) == q.size(0) && g.size(1) == q.size(1),
                "g/beta must be [B, H] matching q");
    TORCH_CHECK(state.dim() == 4 && state.size(0) == q.size(0) && state.size(1) == q.size(1) &&
                    state.size(2) == q.size(2) && state.size(3) == v.size(2),
                "state must be [B, H, K, V] matching q and v");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "q/k/v must share a dtype");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 || q.scalar_type() == torch::kBFloat16 ||
                    q.scalar_type() == torch::kFloat16,
                "q/k/v must be fp32, bf16 or fp16");
    TORCH_CHECK(g.scalar_type() == torch::kFloat32, "g must be fp32 (log decay)");
    TORCH_CHECK(beta.scalar_type() == torch::kFloat32, "beta must be fp32");
    TORCH_CHECK(state.scalar_type() == torch::kFloat32, "state must be fp32");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "q/k/v must be contiguous");
    TORCH_CHECK(g.is_contiguous() && beta.is_contiguous(), "g/beta must be contiguous");
    TORCH_CHECK(state.is_contiguous(), "state must be contiguous");
    TORCH_CHECK(q.size(2) > 0 && q.size(2) <= kMaxKeyDim && v.size(2) > 0,
                "key dim must be in [1, ", kMaxKeyDim, "]");
    TORCH_CHECK(std::isfinite(scale) && scale > 0.0, "scale must be finite and positive");
    TORCH_CHECK(state.numel() <= std::numeric_limits<int>::max(),
                "state exceeds int32 kernel indexing");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    auto stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::empty_like(v);
    auto next_state = torch::empty_like(state);

    const int batch_heads = static_cast<int>(q.size(0) * q.size(1));
    if (batch_heads == 0) {
        return {out, next_state};
    }

    const int key_dim = static_cast<int>(q.size(2));
    const int value_dim = static_cast<int>(v.size(2));
    const int tiles = (value_dim + kTileColumns - 1) / kTileColumns;
    const dim3 grid(tiles, batch_heads);
    const size_t smem_bytes = (2 * key_dim + key_dim * kTileColumns) * sizeof(float);

    using Supported = TypeList<float, bf16, fp16>;
    visit_dtype<Supported>(
        q.scalar_type(),
        [&](auto tag) {
            using T = typename decltype(tag)::Type;
            gated_deltanet_step_kernel<T><<<grid, kTileColumns, smem_bytes, stream>>>(
                reinterpret_cast<const T*>(q.data_ptr()),
                reinterpret_cast<const T*>(k.data_ptr()),
                reinterpret_cast<const T*>(v.data_ptr()),
                g.data_ptr<float>(),
                beta.data_ptr<float>(),
                state.data_ptr<float>(),
                reinterpret_cast<T*>(out.data_ptr()),
                next_state.data_ptr<float>(),
                static_cast<int>(q.size(1)),
                key_dim,
                value_dim,
                static_cast<float>(scale));
        },
        [](at::ScalarType dt) {
            return unsupported_dtype_message<Supported>("gated_deltanet_step", dt);
        });
    ASTRAI_LAUNCH_CHECK();

    return {out, next_state};
}

} // namespace gdn
} // namespace astrai
