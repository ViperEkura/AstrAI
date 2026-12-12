#include <api/torch/gated_deltanet.h>
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("gated_deltanet_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
          "float eps=1e-6, int chunk=64) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("gated_deltanet_step(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
          "Tensor state, float scale) -> (Tensor, Tensor)");
    m.def("gated_deltanet_bwd(Tensor q, Tensor k, Tensor v_new, Tensor h, Tensor g, "
          "Tensor do, float scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("gated_deltanet_fwd", &astrai::gdn::gated_deltanet_fwd);
    m.impl("gated_deltanet_step", &astrai::gdn::gated_deltanet_step);
    m.impl("gated_deltanet_bwd", &astrai::gdn::gated_deltanet_bwd);
}
