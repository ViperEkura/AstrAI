#include "entry.h"
#include <torch/library.h>

namespace {

torch::Tensor ns_iterate_op(torch::Tensor x,
                            torch::Tensor gram,
                            torch::Tensor polynomial,
                            torch::Tensor work,
                            torch::Tensor spare,
                            c10::optional<torch::Tensor> final_buf,
                            int64_t steps,
                            double a,
                            double b,
                            double c,
                            std::vector<int64_t> choice_trans,
                            std::vector<std::string> choice_tiles,
                            std::vector<int64_t> choice_rasters,
                            bool fused,
                            double norm_eps) {
    TORCH_CHECK(choice_trans.size() == choice_tiles.size() &&
                    choice_trans.size() == choice_rasters.size(),
                "Newton-Schulz choice arrays must have matching lengths");
    std::vector<astrai::newton_schulz::Choice> choices;
    choices.reserve(choice_trans.size());
    for (size_t i = 0; i < choice_trans.size(); ++i) {
        choices.emplace_back(choice_trans[i] != 0, choice_tiles[i],
                             static_cast<int>(choice_rasters[i]));
    }
    return astrai::newton_schulz::iterate(
        x, gram, polynomial, work, spare, final_buf, static_cast<int>(steps), static_cast<float>(a),
        static_cast<float>(b), static_cast<float>(c), std::move(choices), fused,
        static_cast<float>(norm_eps));
}

void ns_syrk_out_op(torch::Tensor x,
                    torch::Tensor output,
                    c10::optional<torch::Tensor> addend,
                    double alpha,
                    double beta,
                    std::string tile) {
    astrai::newton_schulz::symmetric::syrk_out(x, output, addend, static_cast<float>(alpha),
                                               static_cast<float>(beta), std::move(tile));
}

void ns_symm_out_op(torch::Tensor symmetric,
                    torch::Tensor x,
                    torch::Tensor output,
                    c10::optional<torch::Tensor> addend,
                    double alpha,
                    double beta,
                    std::string tile,
                    int64_t raster) {
    astrai::newton_schulz::symmetric::symm_out(symmetric, x, output, addend,
                                               static_cast<float>(alpha), static_cast<float>(beta),
                                               std::move(tile), static_cast<int>(raster));
}

std::tuple<std::vector<std::string>,
           std::vector<std::string>,
           c10::List<c10::List<int64_t>>,
           c10::List<c10::List<double>>>
ns_plan_op(std::string operation,
           int64_t rows,
           int64_t cols,
           int64_t batch_size,
           std::string input_layout,
           std::string output_layout,
           bool addend,
           int64_t device,
           std::string mode) {
    return astrai::newton_schulz::symmetric::plan_rows(
        std::move(operation), rows, cols, batch_size, std::move(input_layout),
        std::move(output_layout), addend, static_cast<int>(device), std::move(mode));
}

torch::Tensor ns_normalize_op(torch::Tensor x, double eps) {
    return astrai::newton_schulz::normalize(std::move(x), static_cast<float>(eps));
}

} // namespace

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("ns_normalize(Tensor(a!) x, float eps=1e-7) -> Tensor");
    m.def("ns_iterate(Tensor(f!) x, Tensor(a!) gram, Tensor(b!) polynomial, Tensor(c!) work, "
          "Tensor(d!) spare, Tensor(e!)? final_buf, int steps, float a, float b, float c, "
          "int[] choice_trans, str[] choice_tiles, int[] choice_rasters, "
          "bool fused=False, float norm_eps=-1.0) -> Tensor");
    m.def("ns_syrk_out(Tensor x, Tensor(a!) output, Tensor? addend=None, float alpha=1.0, "
          "float beta=0.0, str tile=\"64x64x32_W16x32_S2\") -> ()");
    m.def("ns_symm_out(Tensor symmetric, Tensor x, Tensor(a!) output, Tensor? addend=None, "
          "float alpha=1.0, float beta=0.0, str tile=\"64x64x32_W16x32_S2\", int raster=1) -> ()");
    m.def("ns_tiles(str operation) -> (str[], str[][], int[][])",
          &astrai::newton_schulz::symmetric::tiles_list);
    m.def("ns_plan(str operation, int rows, int cols, int batch_size=1, "
          "str input_layout=\"row\", str output_layout=\"row\", bool addend=False, "
          "int device=0, str mode=\"model\") -> (str[], str[], int[][], float[][])",
          &ns_plan_op);
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("ns_normalize", &ns_normalize_op);
    m.impl("ns_iterate", &ns_iterate_op);
    m.impl("ns_syrk_out", &ns_syrk_out_op);
    m.impl("ns_symm_out", &ns_symm_out_op);
}
