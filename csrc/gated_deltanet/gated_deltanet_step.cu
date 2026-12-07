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
 * columns. A tile of columns is therefore a whole problem, which is what makes
 * this a single kernel: one block owns a tile, reads its state columns from HBM
 * once into shared memory, and writes the new state back once.
 *
 * Row-major layout [B, H, K, V] keeps every access coalesced: the threads of a
 * block differ only in the column, so one step of the row loop is one
 * contiguous 128B transaction.
 */

#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cmath>
#include <limits>

#include <api/torch/gated_deltanet.h>
#include <utils/launch.cuh>

namespace {

//: State columns per block, and the block's thread count: one column per lane.
constexpr int kTileColumns = 32;
//: The L2 norms use the same epsilon as the torch reference (inside the sqrt).
constexpr float kNormEps = 1e-6f;
constexpr int kTileRows = 32;
//: Head widths the kernel accepts: the two vector rows and the tile stage it in.
constexpr int kMaxKeyDim = 128;

// The dispatched element type is at::Half / at::BFloat16, not the CUDA struct:
// the two are layout-compatible but distinct C++ types, and their conversions
// are what round-trips through float with the reference's rounding.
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
    float* s_q = smem;                  // key_dim
    float* s_k = s_q + key_dim;         // key_dim
    float* s_tile = s_k + key_dim;      // kTileRows * kTileColumns

    const int bh = blockIdx.y;          // batch * heads, the sequence-free index
    const int column = blockIdx.x * kTileColumns + threadIdx.x;
    const bool live = column < value_dim;

    /*
     * Normalize q and k once per block, in the same order as the reference:
     * L2 with eps inside the sqrt, then the 1/sqrt(K) scale on q only. Lanes
     * split the row, so one warp reduction covers it.
     */
    float q_square = 0.0f;
    float k_square = 0.0f;
    for (int r = threadIdx.x; r < key_dim; r += kTileColumns) {
        const float qv = to_float(q[bh * key_dim + r]);
        const float kv = to_float(k[bh * key_dim + r]);
        q_square = fmaf(qv, qv, q_square);
        k_square = fmaf(kv, kv, k_square);
    }
    const float q_scale = rsqrtf(warp_sum(q_square) + kNormEps) * scale;
    const float k_scale = rsqrtf(warp_sum(k_square) + kNormEps);
    for (int r = threadIdx.x; r < key_dim; r += kTileColumns) {
        s_q[r] = to_float(q[bh * key_dim + r]) * q_scale;
        s_k[r] = to_float(k[bh * key_dim + r]) * k_scale;
    }

    /*
     * The block's column tile, staged one row block at a time. A lane owns one
     * column, so every staged row is one coalesced transaction; streaming the
     * rows instead of holding the whole matrix keeps the shared footprint at a
     * few KB, which is what lets several blocks share an SM and reach the
     * bandwidth this operator is bound by.
     */
    const int base = bh * key_dim * value_dim;
    const float decay = __expf(g[bh]);
    const float write = beta[bh];

    auto stage = [&](int row, int slot) {
        s_tile[slot * kTileColumns + threadIdx.x] =
            live ? state[base + row * value_dim + column] : 0.0f;
    };

    // prediction = (decay * S) . k, the error the token writes back.
    float prediction = 0.0f;
    for (int row0 = 0; row0 < key_dim; row0 += kTileRows) {
        const int rows = min(kTileRows, key_dim - row0);
        for (int r = 0; r < rows; ++r) {
            stage(row0 + r, r);
        }
        __syncwarp();
        for (int r = 0; r < rows; ++r) {
            prediction =
                fmaf(s_tile[r * kTileColumns + threadIdx.x] * decay, s_k[row0 + r], prediction);
        }
        __syncwarp();
    }
    const float value = live ? to_float(v[bh * value_dim + column]) : 0.0f;
    const float delta = (value - prediction) * write;

    /*
     * dst = decay * S + k (x) delta, and the output is the new state read with q:
     * the write and the read share one pass over the state.
     */
    float output = 0.0f;
    for (int row0 = 0; row0 < key_dim; row0 += kTileRows) {
        const int rows = min(kTileRows, key_dim - row0);
        for (int r = 0; r < rows; ++r) {
            stage(row0 + r, r);
        }
        __syncwarp();
        for (int r = 0; r < rows; ++r) {
            const float updated =
                fmaf(s_k[row0 + r], delta, s_tile[r * kTileColumns + threadIdx.x] * decay);
            if (live) {
                next_state[base + (row0 + r) * value_dim + column] = updated;
            }
            output = fmaf(updated, s_q[row0 + r], output);
        }
        __syncwarp();
    }
    if (live) {
        from_float(out + bh * value_dim + column, output);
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
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "q/k/v must be contiguous");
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
    const int key_dim = static_cast<int>(q.size(2));
    const int value_dim = static_cast<int>(v.size(2));
    const int tiles = (value_dim + kTileColumns - 1) / kTileColumns;
    const dim3 grid(tiles, batch_heads);
    const size_t smem_bytes =
        (2 * key_dim + kTileRows * kTileColumns) * sizeof(float);

    // Explicit dispatch: the step supports exactly these three, and a double
    // instantiation would only pull in a conversion the operator never needs.
    auto launch = [&](auto element) {
        using element_t = decltype(element);
        gated_deltanet_step_kernel<element_t><<<grid, kTileColumns, smem_bytes, stream>>>(
            q.data_ptr<element_t>(), k.data_ptr<element_t>(), v.data_ptr<element_t>(),
            g.data_ptr<float>(), beta.data_ptr<float>(), state.data_ptr<float>(),
            out.data_ptr<element_t>(), next_state.data_ptr<float>(),
            static_cast<int>(q.size(1)), key_dim, value_dim, static_cast<float>(scale));
    };
    if (q.scalar_type() == torch::kFloat32) {
        launch(float{});
    } else if (q.scalar_type() == torch::kBFloat16) {
        launch(at::BFloat16{});
    } else {
        launch(at::Half{});
    }
    ASTRAI_LAUNCH_CHECK();

    return {out, next_state};
}

} // namespace gdn
} // namespace astrai
