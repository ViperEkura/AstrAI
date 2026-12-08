/*
 * Fused MLA decode preparation.
 *
 * Three pieces have to happen before an absorbed decode step can attend, and in
 * torch each is its own launch on a tensor that is far too small to pay for one:
 *
 *  - ``q_nope @ W_UK`` per head, a ``[nope] x [nope, lora]`` GEMV whose only
 *    real cost is streaming the weight;
 *  - ``rope(q_rope)`` and ``rope(k_rope)``, two rotations of a single token;
 *  - the ``[c_kv | rope(k_rope)]`` row the cache stores, built by two cats.
 *
 * One block owns (batch, head, 32 latent columns) and a lane owns one column, so
 * the weight row for 32 neighbouring columns is one coalesced transaction per
 * key row. The rotary slices and the latent row carry no latent column axis, so
 * the first tile of each head handles them instead of extra launches.
 */

#include <c10/cuda/CUDAGuard.h>
#include <ATen/ATen.h>
#include <torch/types.h>

#include <cmath>
#include <limits>

#include <api/torch/dispatch.cuh>
#include <api/torch/mla.h>
#include <datatype/element.cuh>
#include <utils/launch.cuh>

namespace {

constexpr int kTileColumns = 32;

using astrai::ElemTrait;

struct AbsorbStrides {
    int q_nope_batch;
    int q_nope_head;
    int q_rope_batch;
    int q_rope_head;
    int k_rope_batch;
    int c_kv_batch;
};

template <typename T>
__global__ void mla_absorb_step_kernel(const T* __restrict__ q_nope,
                                       const T* __restrict__ w_uk,
                                       const T* __restrict__ q_rope,
                                       const T* __restrict__ k_rope,
                                       const T* __restrict__ c_kv,
                                       const float* __restrict__ cos_sin,
                                       T* __restrict__ q_absorbed, T* __restrict__ latent,
                                       int heads, int nope, int lora, int rope, float scale,
                                       AbsorbStrides strides) {
    const int bh = blockIdx.y;
    const int batch = bh / heads;
    const int head = bh % heads;
    const int column = blockIdx.x * kTileColumns + threadIdx.x;
    const bool live = column < lora;
    const int absorbed_width = lora + rope;

    const T* q_nope_row = q_nope + batch * strides.q_nope_batch + head * strides.q_nope_head;
    const T* q_rope_row = q_rope + batch * strides.q_rope_batch + head * strides.q_rope_head;

    if (live) {
        const T* weight = w_uk + (head * nope) * lora + column;
        float sum = 0.0f;
        for (int r = 0; r < nope; ++r) {
            sum = fmaf(ElemTrait<T>::to_float(q_nope_row[r]),
                       ElemTrait<T>::to_float(weight[r * lora]), sum);
        }
        q_absorbed[bh * absorbed_width + column] = ElemTrait<T>::from_float(sum * scale);
    }

    const int half = rope / 2;
    const float* table = cos_sin + batch * half * 2;
    if (blockIdx.x == 0) {
        T* dst = q_absorbed + bh * absorbed_width + lora;
        for (int i = threadIdx.x; i < half; i += kTileColumns) {
            const float c = table[i * 2];
            const float s = table[i * 2 + 1];
            const float x0 = ElemTrait<T>::to_float(q_rope_row[i * 2]);
            const float x1 = ElemTrait<T>::to_float(q_rope_row[i * 2 + 1]);
            dst[i * 2] = ElemTrait<T>::from_float(x0 * c - x1 * s);
            dst[i * 2 + 1] = ElemTrait<T>::from_float(x0 * s + x1 * c);
        }
    }

    const T* k_rope_row = k_rope + batch * strides.k_rope_batch;
    const T* c_kv_row = c_kv + batch * strides.c_kv_batch;
    if (head == 0) {
        if (live) {
            latent[batch * absorbed_width + column] = c_kv_row[column];
        }
        if (blockIdx.x == 0) {
            T* dst = latent + batch * absorbed_width + lora;
            for (int i = threadIdx.x; i < half; i += kTileColumns) {
                const float c = table[i * 2];
                const float s = table[i * 2 + 1];
                const float x0 = ElemTrait<T>::to_float(k_rope_row[i * 2]);
                const float x1 = ElemTrait<T>::to_float(k_rope_row[i * 2 + 1]);
                dst[i * 2] = ElemTrait<T>::from_float(x0 * c - x1 * s);
                dst[i * 2 + 1] = ElemTrait<T>::from_float(x0 * s + x1 * c);
            }
        }
    }
}

} // namespace

namespace astrai {
namespace mla {

std::vector<torch::Tensor> mla_absorb_step(torch::Tensor q_nope, torch::Tensor w_uk,
                                           torch::Tensor q_rope, torch::Tensor k_rope,
                                           torch::Tensor c_kv, torch::Tensor cos_sin, double scale,
                                           int64_t rope_dim) {
    TORCH_CHECK(q_nope.is_cuda() && w_uk.is_cuda() && q_rope.is_cuda() && k_rope.is_cuda() &&
                    c_kv.is_cuda() && cos_sin.is_cuda(),
                "q_nope/w_uk/q_rope/k_rope/c_kv/cos_sin must be on CUDA");
    TORCH_CHECK(q_nope.dim() == 3 && q_rope.dim() == 3,
                "q_nope and q_rope must be [B, H, D] (the sequence axis is absent)");
    TORCH_CHECK(w_uk.dim() == 3, "w_uk must be [heads, nope, lora]");
    TORCH_CHECK(k_rope.dim() == 2 && c_kv.dim() == 2, "k_rope and c_kv must be [B, D]");
    TORCH_CHECK(q_nope.device() == w_uk.device() && q_nope.device() == q_rope.device() &&
                    q_nope.device() == k_rope.device() && q_nope.device() == c_kv.device() &&
                    q_nope.device() == cos_sin.device(),
                "all absorb inputs must be on the same CUDA device");

    const int64_t batch = q_nope.size(0);
    const int64_t heads = q_nope.size(1);
    const int64_t nope = q_nope.size(2);
    const int64_t rope = q_rope.size(2);
    const int64_t lora = w_uk.size(2);
    TORCH_CHECK(rope_dim == rope, "rope_dim must match the q_rope width");
    TORCH_CHECK(heads > 0 && nope > 0 && lora > 0, "heads, nope, and lora must be positive");
    TORCH_CHECK(rope > 0 && rope % 2 == 0, "the rotary width must be even and positive");
    TORCH_CHECK(w_uk.size(0) == heads && w_uk.size(1) == nope,
                "w_uk must be [heads, nope, lora] matching the query");
    TORCH_CHECK(q_rope.size(0) == batch && q_rope.size(1) == heads,
                "q_rope must share batch and heads with q_nope");
    TORCH_CHECK(k_rope.size(0) == batch && k_rope.size(1) == rope, "k_rope must be [B, rope]");
    TORCH_CHECK(c_kv.size(0) == batch && c_kv.size(1) == lora, "c_kv must be [B, lora]");
    TORCH_CHECK(cos_sin.dim() == 3 && cos_sin.size(0) == batch && cos_sin.size(1) == rope / 2 &&
                    cos_sin.size(2) == 2,
                "cos_sin must be [B, rope/2, 2]");
    TORCH_CHECK(q_nope.scalar_type() == w_uk.scalar_type() &&
                    q_nope.scalar_type() == q_rope.scalar_type() &&
                    q_nope.scalar_type() == k_rope.scalar_type() &&
                    q_nope.scalar_type() == c_kv.scalar_type(),
                "q_nope/w_uk/q_rope/k_rope/c_kv must share a dtype");
    TORCH_CHECK(q_nope.scalar_type() == torch::kFloat32 ||
                    q_nope.scalar_type() == torch::kBFloat16 ||
                    q_nope.scalar_type() == torch::kFloat16,
                "the absorb inputs must be fp32, bf16 or fp16");
    TORCH_CHECK(cos_sin.scalar_type() == torch::kFloat32, "cos_sin must be fp32");
    for (const auto* named : {&q_nope, &q_rope, &k_rope, &c_kv}) {
        TORCH_CHECK(named->stride(-1) == 1, "the innermost axis must be contiguous");
    }
    TORCH_CHECK(w_uk.is_contiguous() && cos_sin.is_contiguous(),
                "w_uk and cos_sin must be contiguous");
    TORCH_CHECK(std::isfinite(scale), "scale must be finite");
    TORCH_CHECK(batch * heads * (lora + rope) <= std::numeric_limits<int>::max(),
                "the absorb outputs exceed int32 kernel indexing");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(q_nope));
    auto stream = at::cuda::getCurrentCUDAStream();

    auto q_absorbed = torch::empty({batch, heads, lora + rope}, q_nope.options());
    auto latent = torch::empty({batch, 1, 1, lora + rope}, q_nope.options());

    if (batch == 0) {
        return {q_absorbed, latent};
    }

    const AbsorbStrides strides{
        static_cast<int>(q_nope.stride(0)),
        static_cast<int>(q_nope.stride(1)),
        static_cast<int>(q_rope.stride(0)),
        static_cast<int>(q_rope.stride(1)),
        static_cast<int>(k_rope.stride(0)),
        static_cast<int>(c_kv.stride(0)),
    };

    const int tiles = static_cast<int>((lora + kTileColumns - 1) / kTileColumns);
    const dim3 grid(tiles, static_cast<int>(batch * heads));

    using Supported = TypeList<float, bf16, fp16>;
    visit_dtype<Supported>(
        q_nope.scalar_type(),
        [&](auto tag) {
            using T = typename decltype(tag)::Type;
            mla_absorb_step_kernel<T><<<grid, kTileColumns, 0, stream>>>(
                reinterpret_cast<const T*>(q_nope.data_ptr()),
                reinterpret_cast<const T*>(w_uk.data_ptr()),
                reinterpret_cast<const T*>(q_rope.data_ptr()),
                reinterpret_cast<const T*>(k_rope.data_ptr()),
                reinterpret_cast<const T*>(c_kv.data_ptr()),
                cos_sin.data_ptr<float>(),
                reinterpret_cast<T*>(q_absorbed.data_ptr()),
                reinterpret_cast<T*>(latent.data_ptr()),
                static_cast<int>(heads),
                static_cast<int>(nope),
                static_cast<int>(lora),
                static_cast<int>(rope),
                static_cast<float>(scale),
                strides);
        },
        [](at::ScalarType dt) {
            return unsupported_dtype_message<Supported>("mla_absorb_step", dt);
        });
    ASTRAI_LAUNCH_CHECK();

    return {q_absorbed, latent};
}

} // namespace mla
} // namespace astrai
