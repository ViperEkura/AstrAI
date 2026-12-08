#include <api/torch/mla.h>
#include <torch/library.h>

#include <tuple>

namespace {

using T2 = std::tuple<torch::Tensor, torch::Tensor>;

T2 mla_absorb_step_op(torch::Tensor q_nope,
                      torch::Tensor w_uk,
                      torch::Tensor q_rope,
                      torch::Tensor k_rope,
                      torch::Tensor c_kv,
                      torch::Tensor cos_sin,
                      double scale,
                      int64_t rope_dim) {
    auto out = astrai::mla::mla_absorb_step(q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, scale,
                                            rope_dim);
    return {std::move(out[0]), std::move(out[1])};
}

} // namespace

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("mla_absorb_step(Tensor q_nope, Tensor w_uk, Tensor q_rope, Tensor k_rope, "
          "Tensor c_kv, Tensor cos_sin, float scale, int rope_dim) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("mla_absorb_step", &mla_absorb_step_op);
}
