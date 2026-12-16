#pragma once

#include <api/native/gemm.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <cstdint>
#include <string>

namespace astrai::newton_schulz {

torch::Tensor newton_schulz(torch::Tensor matrix,
                            int steps,
                            float a,
                            float b,
                            float c,
                            float eps);

torch::Tensor normalize(torch::Tensor x, float eps);

void syrk_out(torch::Tensor x,
              torch::Tensor output,
              c10::optional<torch::Tensor> addend,
              float alpha,
              float beta,
              std::string tile);

// Private CUDA launch boundary (implemented in kernels.cu).
std::string select_syrk_tile(int m, int k, int batch, bool col_in, bool has_addend, int device);

void launch_syrk(gemm::GemmParams p,
                 const void* addend,
                 int64_t stride0,
                 int64_t stride1,
                 float alpha,
                 float beta,
                 const std::string& tile,
                 bool col_in,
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

void launch_ns_fused_small_m(const void* src,
                             void* x_bf16,
                             void* work,
                             void* spare,
                             void* gram,
                             void* poly,
                             float* tri_part,
                             int* sync,
                             int batch,
                             int m,
                             int n,
                             int steps,
                             int sk1,
                             float norm_eps,
                             float a,
                             float b,
                             float c,
                             int ctas_per_batch,
                             bool src_is_fp32,
                             cudaStream_t stream);

int ns_device_sms();
int ns_fused_small_m_max_concurrent_ctas(bool src_is_fp32);

} // namespace astrai::newton_schulz
