#pragma once
/* Torch contracts shared by quantize and GEMM; no Python binding types. */
#include <c10/util/Optional.h>
#include <cstdint>
#include <torch/types.h>

namespace astrai {
namespace quant {

/* Undefined tensors represent unrequested outputs; amax is a ring view. */
struct QuantizeOutputs {
    torch::Tensor out;
    torch::Tensor out_t;
    torch::Tensor amax;
};

/* Multiply by inv_scale broadcast over flattened [rows, cols] and convert each
 * requested orientation. A non-scalar 1D multiplier selects columns; a 2D
 * [rows, 1] multiplier selects rows. Storage strides need not be contiguous.
 */
QuantizeOutputs quantize(const torch::Tensor& x,
                         const torch::Tensor& inv_scale,
                         c10::optional<at::ScalarType> dtype,
                         c10::optional<at::ScalarType> tdtype);

/* With a scalar multiplier, fold raw amax and publish the next scale and reciprocal. No cursor
 * advance; undefined publication tensors select pair zero in ring_state.
 */
QuantizeOutputs quantize_scaled(const torch::Tensor& x,
                                const torch::Tensor& inv_scale,
                                const torch::Tensor& ring_state,
                                int64_t hist_len,
                                int64_t hist_idx,
                                c10::optional<at::ScalarType> dtype,
                                c10::optional<at::ScalarType> tdtype,
                                int64_t margin,
                                double quant_max,
                                const torch::Tensor& next_scale,
                                const torch::Tensor& next_inv_scale);
/* OCP MXFP8 per-32-element block quantization along the last dim (K % 32 == 0).
 * Returns (q, scales) where q has x's shape in FP8 and scales is uint8 UE8M0
 * with shape (*x.shape[:-1], K / 32).
 */
std::pair<torch::Tensor, torch::Tensor> quantize_mxfp8(const torch::Tensor& x,
                                                       at::ScalarType dtype);
} // namespace quant
} // namespace astrai
