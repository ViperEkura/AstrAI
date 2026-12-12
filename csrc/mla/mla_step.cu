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

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cmath>
#include <limits>

#include <api/torch/check.h>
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
__device__ __forceinline__ void rotate_rope_tile(const T* __restrict__ src,
                                                 const float* __restrict__ table,
                                                 T* __restrict__ dst,
                                                 int half) {
    for (int i = threadIdx.x; i < half; i += kTileColumns) {
        const float c = table[i * 2];
        const float s = table[i * 2 + 1];
        const float x0 = ElemTrait<T>::to_float(src[i * 2]);
        const float x1 = ElemTrait<T>::to_float(src[i * 2 + 1]);
        dst[i * 2] = ElemTrait<T>::from_float(x0 * c - x1 * s);
        dst[i * 2 + 1] = ElemTrait<T>::from_float(x0 * s + x1 * c);
    }
}

template <typename T>
__global__ void mla_absorb_step_kernel(const T* __restrict__ q_nope,
                                       const T* __restrict__ w_uk,
                                       const T* __restrict__ q_rope,
                                       const T* __restrict__ k_rope,
                                       const T* __restrict__ c_kv,
                                       const float* __restrict__ cos_sin,
                                       T* __restrict__ q_absorbed,
                                       T* __restrict__ latent,
                                       int heads,
                                       int nope,
                                       int lora,
                                       int rope,
                                       float scale,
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
        rotate_rope_tile(q_rope_row, table, q_absorbed + bh * absorbed_width + lora, half);
    }
    if (head == 0) {
        if (live)
            latent[batch * absorbed_width + column] = c_kv[batch * strides.c_kv_batch + column];
        if (blockIdx.x == 0) {
            rotate_rope_tile(k_rope + batch * strides.k_rope_batch, table,
                             latent + batch * absorbed_width + lora, half);
        }
    }
}

} // namespace

namespace astrai {
namespace mla {

std::tuple<torch::Tensor, torch::Tensor> mla_absorb_step(torch::Tensor q_nope,
                                                         torch::Tensor w_uk,
                                                         torch::Tensor q_rope,
                                                         torch::Tensor k_rope,
                                                         torch::Tensor c_kv,
                                                         torch::Tensor cos_sin,
                                                         double scale,
                                                         int64_t rope_dim) {
    TensorCheck(q_nope, "q_nope").cuda().dim(3).inner_contiguous();
    const DType dtype = to_float_dtype(q_nope.scalar_type(), "mla_absorb_step");
    TensorCheck(q_rope, "q_rope").same_device(q_nope).same_dtype(q_nope).dim(3).inner_contiguous();
    TensorCheck(w_uk, "w_uk").same_device(q_nope).same_dtype(q_nope).dim(3).contiguous();
    TensorCheck(k_rope, "k_rope").same_device(q_nope).same_dtype(q_nope).dim(2).inner_contiguous();
    TensorCheck(c_kv, "c_kv").same_device(q_nope).same_dtype(q_nope).dim(2).inner_contiguous();
    TensorCheck(cos_sin, "cos_sin").same_device(q_nope).dtype(at::kFloat).dim(3).contiguous();

    const int64_t batch = q_nope.size(0);
    const int64_t heads = q_nope.size(1);
    const int64_t nope = q_nope.size(2);
    const int64_t rope = q_rope.size(2);
    const int64_t lora = w_uk.size(2);
    TORCH_CHECK(rope_dim == rope && heads > 0 && nope > 0 && lora > 0 && rope > 0 && rope % 2 == 0,
                "invalid MLA absorb dimensions");
    TORCH_CHECK(w_uk.size(0) == heads && w_uk.size(1) == nope && q_rope.size(0) == batch &&
                    q_rope.size(1) == heads && k_rope.size(0) == batch && k_rope.size(1) == rope &&
                    c_kv.size(0) == batch && c_kv.size(1) == lora && cos_sin.size(0) == batch &&
                    cos_sin.size(1) == rope / 2 && cos_sin.size(2) == 2,
                "MLA absorb tensor shape mismatch");
    TORCH_CHECK(std::isfinite(scale), "scale must be finite");
    TORCH_CHECK(batch * heads * (lora + rope) <= std::numeric_limits<int>::max(),
                "the absorb outputs exceed int32 kernel indexing");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(q_nope));
    auto stream = at::cuda::getCurrentCUDAStream();

    auto q_absorbed = torch::empty({batch, heads, lora + rope}, q_nope.options());
    auto latent = torch::empty({batch, 1, 1, lora + rope}, q_nope.options());
    if (batch == 0) return {q_absorbed, latent};

    const AbsorbStrides strides{
        static_cast<int>(q_nope.stride(0)), static_cast<int>(q_nope.stride(1)),
        static_cast<int>(q_rope.stride(0)), static_cast<int>(q_rope.stride(1)),
        static_cast<int>(k_rope.stride(0)), static_cast<int>(c_kv.stride(0)),
    };
    const dim3 grid(static_cast<int>((lora + kTileColumns - 1) / kTileColumns),
                    static_cast<int>(batch * heads));
    auto launch = [&]<typename T>() {
        mla_absorb_step_kernel<T><<<grid, kTileColumns, 0, stream>>>(
            reinterpret_cast<const T*>(q_nope.data_ptr()),
            reinterpret_cast<const T*>(w_uk.data_ptr()),
            reinterpret_cast<const T*>(q_rope.data_ptr()),
            reinterpret_cast<const T*>(k_rope.data_ptr()),
            reinterpret_cast<const T*>(c_kv.data_ptr()), cos_sin.data_ptr<float>(),
            reinterpret_cast<T*>(q_absorbed.data_ptr()), reinterpret_cast<T*>(latent.data_ptr()),
            static_cast<int>(heads), static_cast<int>(nope), static_cast<int>(lora),
            static_cast<int>(rope), static_cast<float>(scale), strides);
    };
    if (dtype == DType::kFloat32)
        launch.template operator()<float>();
    else if (dtype == DType::kBFloat16)
        launch.template operator()<bf16>();
    else
        launch.template operator()<fp16>();
    ASTRAI_LAUNCH_CHECK();

    return {q_absorbed, latent};
}

} // namespace mla
} // namespace astrai
