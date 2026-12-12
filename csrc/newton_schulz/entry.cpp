/* Pure host C++ validation, iteration loop, and packing for Newton-Schulz ops. */
#include "entry.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/baddbmm.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/mm.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <api/torch/check.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace astrai::newton_schulz {
namespace {

void syrk(const Choice& choice,
          const torch::Tensor& x,
          torch::Tensor& output,
          const c10::optional<torch::Tensor>& addend = c10::nullopt,
          float alpha = 1.0f,
          float beta = 0.0f) {
    if (std::get<0>(choice)) {
        symmetric::syrk_out(x, output, addend, alpha, beta, std::get<1>(choice));
        return;
    }
    const auto transposed = x.transpose(-2, -1);
    if (beta == 0.0f) {
        if (x.dim() == 2)
            at::mm_out(output, x, transposed);
        else
            at::bmm_out(output, x, transposed);
        if (alpha != 1.0f) output.mul_(alpha);
    } else if (x.dim() == 2) {
        at::addmm_out(output, *addend, x, transposed, beta, alpha);
    } else {
        at::baddbmm_out(output, *addend, x, transposed, beta, alpha);
    }
}

void symm(const Choice& choice,
          const torch::Tensor& symmetric_matrix,
          const torch::Tensor& x,
          torch::Tensor& output,
          float beta) {
    if (std::get<0>(choice)) {
        symmetric::symm_out(symmetric_matrix, x, output, x, 1.0f, beta, std::get<1>(choice),
                            std::get<2>(choice));
    } else if (x.dim() == 2) {
        at::addmm_out(output, x, symmetric_matrix, x, beta, 1.0f);
    } else {
        at::baddbmm_out(output, x, symmetric_matrix, x, beta, 1.0f);
    }
}

} // namespace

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
                      std::vector<Choice> choices) {
    TORCH_CHECK(steps > 0 && steps < 100 && choices.size() == 6,
                "invalid Newton-Schulz iteration plan");
    TORCH_CHECK(std::isfinite(a) && std::isfinite(b) && std::isfinite(c),
                "Newton-Schulz coefficients must be finite");
    for (int iteration = 0; iteration < steps; ++iteration) {
        syrk(choices[iteration == 0 ? 0 : 1], x, gram);
        syrk(choices[2], gram, polynomial, gram, c, b);
        auto output = final.has_value() && iteration == steps - 1 ? *final
                      : iteration % 2 == 0                        ? work
                                                                  : spare;
        const auto& choice = choices[iteration == 0                                ? 3
                                     : final.has_value() && iteration == steps - 1 ? 5
                                                                                   : 4];
        symm(choice, polynomial, x, output, a);
        x = output;
    }
    return x;
}

} // namespace astrai::newton_schulz

namespace astrai::newton_schulz::symmetric {
namespace {

bool dense_matrix(const torch::Tensor& x) {
    if (x.dim() != 2 && x.dim() != 3) return false;
    if (x.dim() == 3 &&
        (x.size(0) < 1 || x.size(0) > 65535 || x.stride(0) != x.size(-2) * x.size(-1)))
        return false;
    return (x.stride(-1) == 1 && x.stride(-2) == x.size(-1)) ||
           (x.stride(-2) == 1 && x.stride(-1) == x.size(-2));
}

void check_bf16_matrix(const torch::Tensor& t,
                       const torch::Tensor& ref,
                       const char* name,
                       bool require_aligned) {
    TensorCheck(t, name).cuda().same_device(ref).dtype(at::kBFloat16);
    TORCH_CHECK((t.dim() == 2 || t.dim() == 3) && t.dim() == ref.dim(), name,
                " must be a matching 2D or 3D matrix");
    TORCH_CHECK(t.dim() == 2 || t.size(0) == ref.size(0), "batch size mismatch");
    TORCH_CHECK(dense_matrix(t), name, " must be dense row/column-major");
    if (require_aligned) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name,
                    " must be 16-byte aligned");
    }
}

void check_dims(int64_t rows, int64_t cols) {
    TORCH_CHECK(rows >= 64 && cols >= 64 && rows % 64 == 0 && cols % 64 == 0,
                "matrix dimensions must be positive multiples of 64");
    TORCH_CHECK(rows * cols <= std::numeric_limits<int>::max() &&
                    rows * rows <= std::numeric_limits<int>::max(),
                "matrix dimensions exceed the kernel limit");
}

void resolve_addend(const torch::Tensor& output,
                    const c10::optional<torch::Tensor>& addend,
                    float alpha,
                    float beta,
                    const void*& ptr,
                    int64_t& s0,
                    int64_t& s1) {
    TORCH_CHECK(std::isfinite(alpha) && std::isfinite(beta), "coefficients must be finite");
    TORCH_CHECK(beta == 0.0f || addend.has_value(), "nonzero beta requires an addend");
    ptr = nullptr;
    s0 = s1 = 0;
    if (!addend.has_value() || beta == 0.0f) return;
    TORCH_CHECK(addend->device() == output.device() &&
                    addend->scalar_type() == output.scalar_type() &&
                    addend->sizes() == output.sizes() && dense_matrix(*addend),
                "addend must match output device, dtype, shape and layout");
    TORCH_CHECK(!output.is_alias_of(*addend), "output must not alias addend");
    ptr = addend->data_ptr();
    s0 = addend->stride(-2);
    s1 = addend->stride(-1);
}

} // namespace

void syrk_out(torch::Tensor x,
              torch::Tensor output,
              c10::optional<torch::Tensor> addend,
              float alpha,
              float beta,
              std::string tile) {
    check_bf16_matrix(x, x, "x", true);
    check_bf16_matrix(output, x, "output", false);
    const int64_t rows = x.size(-2), cols = x.size(-1);
    check_dims(rows, cols);
    TORCH_CHECK(output.size(-2) == rows && output.size(-1) == rows,
                "output must have matching square matrix shape");
    TORCH_CHECK(!x.is_alias_of(output), "input and output must not alias");
    const void* add_ptr;
    int64_t s0, s1;
    resolve_addend(output, addend, alpha, beta, add_ptr, s0, s1);
    const at::cuda::OptionalCUDAGuard guard(device_of(x));
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "BF16 tensor cores required");
    gemm::GemmParams p{};
    p.a_ptr = p.b_ptr = x.data_ptr();
    p.out_ptr = output.data_ptr();
    p.m = p.n = static_cast<int>(rows);
    p.k = static_cast<int>(cols);
    p.batch = x.dim() == 3 ? static_cast<int>(x.size(0)) : 1;
    p.a_batch_stride = p.b_batch_stride = rows * cols;
    p.out_batch_stride = rows * rows;
    p.a_ld = p.b_ld = static_cast<int>(x.stride(-1) == 1 ? cols : rows);
    p.out_ld = static_cast<int>(rows);
    launch_symmetric(true, p, add_ptr, s0, s1, alpha, beta, tile, !x.is_contiguous(), false,
                     at::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void symm_out(torch::Tensor symmetric,
              torch::Tensor x,
              torch::Tensor output,
              c10::optional<torch::Tensor> addend,
              float alpha,
              float beta,
              std::string tile,
              int raster) {
    check_bf16_matrix(x, x, "x", true);
    check_bf16_matrix(symmetric, x, "symmetric", true);
    check_bf16_matrix(output, x, "output", false);
    const int64_t rows = x.size(-2), cols = x.size(-1);
    check_dims(rows, cols);
    TORCH_CHECK(symmetric.size(-2) == rows && symmetric.size(-1) == rows &&
                    output.sizes() == x.sizes(),
                "matrix shape mismatch");
    TORCH_CHECK(!output.is_alias_of(x) && !output.is_alias_of(symmetric),
                "output must not alias inputs");
    TORCH_CHECK(raster >= -32 && raster <= 32, "raster must be in [-32, 32]");
    const void* add_ptr;
    int64_t s0, s1;
    resolve_addend(output, addend, alpha, beta, add_ptr, s0, s1);
    const at::cuda::OptionalCUDAGuard guard(device_of(x));
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "BF16 tensor cores required");
    gemm::GemmParams p{};
    // (S X)^T = X^T S: no materialized transpose, epilogue restores orientation.
    p.a_ptr = x.data_ptr();
    p.b_ptr = symmetric.data_ptr();
    p.out_ptr = output.data_ptr();
    p.m = static_cast<int>(cols);
    p.n = p.k = static_cast<int>(rows);
    p.batch = x.dim() == 3 ? static_cast<int>(x.size(0)) : 1;
    p.a_batch_stride = p.out_batch_stride = rows * cols;
    p.b_batch_stride = rows * rows;
    p.a_ld = static_cast<int>(x.is_contiguous() ? cols : rows);
    p.b_ld = static_cast<int>(rows);
    p.out_ld = static_cast<int>(output.is_contiguous() ? cols : rows);
    p.raster = raster;
    launch_symmetric(false, p, add_ptr, s0, s1, alpha, beta, tile, !x.is_contiguous(),
                     !output.is_contiguous(), at::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace astrai::newton_schulz::symmetric
