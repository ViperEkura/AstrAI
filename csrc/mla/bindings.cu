#include <torch/extension.h>

#include <api/torch/mla.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mla_absorb_step", &astrai::mla::mla_absorb_step, py::arg("q_nope"), py::arg("w_uk"),
          py::arg("q_rope"), py::arg("k_rope"), py::arg("c_kv"), py::arg("cos_sin"),
          py::arg("scale"), py::arg("rope_dim"),
          "Absorb the query, rotate both rotary slices and assemble the latent row");
}
