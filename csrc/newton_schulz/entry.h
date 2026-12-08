#pragma once

#include <api/native/gemm.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace astrai::newton_schulz {

using Choice = std::tuple<bool, std::string, int>;

torch::Tensor iterate(torch::Tensor x,
                      torch::Tensor gram,
                      torch::Tensor polynomial,
                      torch::Tensor work,
                      torch::Tensor spare,
                      c10::optional<torch::Tensor> final,
                      int steps,
                      float a,
                      float b,
                      float c,
                      std::vector<Choice> choices);

} // namespace astrai::newton_schulz

namespace astrai::newton_schulz::symmetric {

using TilesResult =
    std::tuple<std::vector<std::string>, c10::List<c10::List<std::string>>, c10::List<c10::List<int64_t>>>;

using PlanResult = std::tuple<std::vector<std::string>,
                              std::vector<std::string>,
                              c10::List<c10::List<int64_t>>,
                              c10::List<c10::List<double>>>;

void syrk_out(torch::Tensor x,
              torch::Tensor output,
              c10::optional<torch::Tensor> addend,
              float alpha,
              float beta,
              std::string tile);
void symm_out(torch::Tensor symmetric,
              torch::Tensor x,
              torch::Tensor output,
              c10::optional<torch::Tensor> addend,
              float alpha,
              float beta,
              std::string tile,
              int raster);
PlanResult plan_rows(std::string operation,
                     int64_t rows,
                     int64_t cols,
                     int64_t batch_size,
                     std::string input_layout,
                     std::string output_layout,
                     bool addend,
                     int device,
                     std::string mode);
TilesResult tiles_list(std::string operation);

// Private launch boundary. Tensor validation and parameter packing stay in entry.cu.
void launch_syrk(gemm::GemmParams p,
                 const c10::optional<torch::Tensor>& addend,
                 float alpha,
                 float beta,
                 const std::string& tile,
                 bool column_input,
                 cudaStream_t stream);
void launch_symm(gemm::GemmParams p,
                 const c10::optional<torch::Tensor>& addend,
                 float alpha,
                 float beta,
                 const std::string& tile,
                 bool column_input,
                 bool column_output,
                 cudaStream_t stream);

} // namespace astrai::newton_schulz::symmetric
