#include "entry.h"
#include <torch/library.h>

namespace {

torch::Tensor ns_newton_schulz_op(torch::Tensor matrix,
                                  int64_t steps,
                                  double a,
                                  double b,
                                  double c,
                                  double eps) {
    return astrai::newton_schulz::newton_schulz(
        std::move(matrix), static_cast<int>(steps), static_cast<float>(a), static_cast<float>(b),
        static_cast<float>(c), static_cast<float>(eps));
}

torch::Tensor ns_normalize_op(torch::Tensor x, double eps) {
    return astrai::newton_schulz::normalize(std::move(x), static_cast<float>(eps));
}

void ns_syrk_out_op(torch::Tensor x,
                    torch::Tensor output,
                    c10::optional<torch::Tensor> addend,
                    double alpha,
                    double beta,
                    std::string tile) {
    astrai::newton_schulz::syrk_out(std::move(x), std::move(output), std::move(addend),
                                    static_cast<float>(alpha), static_cast<float>(beta),
                                    std::move(tile));
}

} // namespace

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("newton_schulz(Tensor(a!) x, int steps=5, float a=3.4445, float b=-4.775, "
          "float c=2.0315, float eps=1e-7) -> Tensor");
    m.def("ns_normalize(Tensor(a!) x, float eps=1e-7) -> Tensor");
    m.def("ns_syrk_out(Tensor x, Tensor(a!) output, Tensor? addend=None, float alpha=1.0, "
          "float beta=0.0, str tile=\"\") -> ()");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("newton_schulz", &ns_newton_schulz_op);
    m.impl("ns_normalize", &ns_normalize_op);
    m.impl("ns_syrk_out", &ns_syrk_out_op);
}
