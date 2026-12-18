#include <api/torch/gated_deltanet.h>
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("gated_deltanet_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
          "float eps=1e-6, int chunk=64, Tensor? initial_state=None, "
          "bool output_final_state=False, float scale=0.0, int mode=0, "
          "Tensor? cu_seqlens=None) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("gated_deltanet_bwd(Tensor q, Tensor k, Tensor v_new, Tensor h, Tensor g, "
          "Tensor do, float scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("gated_deltanet_fwd", &astrai::gdn::gated_deltanet_fwd_cuda);
    m.impl("gated_deltanet_bwd", &astrai::gdn::gated_deltanet_bwd);
}

TORCH_LIBRARY_IMPL(astrai, Autograd, m) {
    m.impl("gated_deltanet_fwd", &astrai::gdn::gated_deltanet_fwd_autograd);
}
