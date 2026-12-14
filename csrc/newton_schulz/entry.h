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

torch::Tensor normalize(torch::Tensor x, float eps);

} // namespace astrai::newton_schulz

namespace astrai::newton_schulz::symmetric {

std::tuple<std::vector<std::string>,
           c10::List<c10::List<std::string>>,
           c10::List<c10::List<int64_t>>>
tiles_list(std::string operation);

std::tuple<std::vector<std::string>,
           std::vector<std::string>,
           c10::List<c10::List<int64_t>>,
           c10::List<c10::List<double>>>
plan_rows(std::string operation,
          int64_t rows,
          int64_t cols,
          int64_t batch_size,
          std::string input_layout,
          std::string output_layout,
          bool addend,
          int device,
          std::string mode);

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

// Private launch boundary: validation and packing live in entry.cpp.
void launch_symmetric(bool rank_k,
                      gemm::GemmParams p,
                      const void* addend,
                      int64_t stride0,
                      int64_t stride1,
                      float alpha,
                      float beta,
                      const std::string& tile,
                      bool column_input,
                      bool column_output,
                      cudaStream_t stream);

void launch_ns_normalize(const void* src,
                         void* dst,
                         float* partial,
                         int num_partial_blocks,
                         int batch,
                         int64_t elems_per_batch,
                         float eps,
                         bool src_is_fp32,
                         cudaStream_t stream);

void launch_ns_fused_small_m(const void* x_in,
                             void* work,
                             void* spare,
                             void* gram,
                             void* poly,
                             float* tri_part,
                             int* tile_cnt,
                             int* bar_cnt,
                             int* bar_gen,
                             int batch,
                             int m,
                             int n,
                             int steps,
                             int sk1,
                             float a,
                             float b,
                             float c,
                             int ctas_per_batch,
                             cudaStream_t stream);

int ns_device_sms();
int ns_fused_small_m_max_concurrent_ctas();

} // namespace astrai::newton_schulz::symmetric
