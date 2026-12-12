/*
 * MLA entry points: the absorbed decode step's preparation, fused into one
 * launch. The attention that follows stays torch's SDPA — a fused kernel for it
 * was measured slower than SDPA and is not in the tree.
 */

#pragma once

#include <torch/types.h>

#include <tuple>

namespace astrai::mla {

std::tuple<torch::Tensor, torch::Tensor> mla_absorb_step(torch::Tensor q_nope,
                                                         torch::Tensor w_uk,
                                                         torch::Tensor q_rope,
                                                         torch::Tensor k_rope,
                                                         torch::Tensor c_kv,
                                                         torch::Tensor cos_sin,
                                                         double scale,
                                                         int64_t rope_dim);

} // namespace astrai::mla
