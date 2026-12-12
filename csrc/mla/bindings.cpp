#include <api/torch/mla.h>
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("mla_absorb_step(Tensor q_nope, Tensor w_uk, Tensor q_rope, Tensor k_rope, "
          "Tensor c_kv, Tensor cos_sin, float scale, int rope_dim) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("mla_absorb_step", &astrai::mla::mla_absorb_step);
}
