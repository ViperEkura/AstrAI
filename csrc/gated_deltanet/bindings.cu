#include <api/torch/gated_deltanet.h>
#include <torch/library.h>

#include <tuple>

namespace {

using T5 = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;
using T2 = std::tuple<torch::Tensor, torch::Tensor>;

T5 gated_deltanet_fwd_op(torch::Tensor q,
                         torch::Tensor k,
                         torch::Tensor v,
                         torch::Tensor g,
                         torch::Tensor beta,
                         double eps,
                         int64_t chunk) {
    auto out = astrai::gdn::gated_deltanet_fwd(q, k, v, g, beta, eps, chunk);
    return {std::move(out[0]), std::move(out[1]), std::move(out[2]), std::move(out[3]),
            std::move(out[4])};
}

T2 gated_deltanet_step_op(torch::Tensor q,
                          torch::Tensor k,
                          torch::Tensor v,
                          torch::Tensor g,
                          torch::Tensor beta,
                          torch::Tensor state,
                          double scale) {
    auto out = astrai::gdn::gated_deltanet_step(q, k, v, g, beta, state, scale);
    return {std::move(out[0]), std::move(out[1])};
}

T5 gated_deltanet_bwd_op(torch::Tensor q,
                         torch::Tensor k,
                         torch::Tensor v_new,
                         torch::Tensor h,
                         torch::Tensor g,
                         torch::Tensor do_grad,
                         double scale) {
    auto out = astrai::gdn::gated_deltanet_bwd(q, k, v_new, h, g, do_grad, scale);
    return {std::move(out[0]), std::move(out[1]), std::move(out[2]), std::move(out[3]),
            std::move(out[4])};
}

} // namespace

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("gated_deltanet_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
          "float eps=1e-6, int chunk=64) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("gated_deltanet_step(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
          "Tensor state, float scale) -> (Tensor, Tensor)");
    m.def("gated_deltanet_bwd(Tensor q, Tensor k, Tensor v_new, Tensor h, Tensor g, "
          "Tensor do, float scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("gated_deltanet_fwd", &gated_deltanet_fwd_op);
    m.impl("gated_deltanet_step", &gated_deltanet_step_op);
    m.impl("gated_deltanet_bwd", &gated_deltanet_bwd_op);
}
