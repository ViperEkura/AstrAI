/*
 * Pure host C++ strategy router, validation, and recurrence for Newton-Schulz ops.
 *
 * Single source of truth for execution strategy:
 *   - FusedSmallM:   M <= 512 row-major -> 1 launch (Pass 0 norm + all steps, zero cuBLAS).
 *   - SyrkHybrid:    M > 512 or tall    -> vectorized norm + triangular SYRK (S1/S2) + cuBLAS (S3).
 *   - TorchFallback: CPU / non-multiple-of-64 / unaligned / unsupported -> ATen BF16 recurrence.
 */

#include "entry.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/baddbmm.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/mm.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <api/torch/check.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace astrai::newton_schulz {
namespace {

enum class Strategy { FusedSmallM, SyrkHybrid, TorchFallback };

bool dense_matrix(const torch::Tensor& x) {
    if (x.dim() != 2 && x.dim() != 3) return false;
    if (x.dim() == 3 &&
        (x.size(0) < 1 || x.size(0) > 65535 || x.stride(0) != x.size(-2) * x.size(-1)))
        return false;
    return (x.stride(-1) == 1 && x.stride(-2) == x.size(-1)) ||
           (x.stride(-2) == 1 && x.stride(-1) == x.size(-2));
}

bool ptr_aligned_16(const torch::Tensor& t) {
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0;
}

void cublas_addmm(const torch::Tensor& poly,
                  const torch::Tensor& x,
                  torch::Tensor& output,
                  float beta) {
    if (x.dim() == 2) {
        at::addmm_out(output, x, poly, x, beta, 1.0f);
    } else {
        at::baddbmm_out(output, x, poly, x, beta, 1.0f);
    }
}

torch::Tensor torch_recurrence(torch::Tensor matrix,
                               int steps,
                               float a,
                               float b,
                               float c,
                               float eps) {
    auto x = matrix.to(at::kBFloat16);
    const bool tall = x.size(-2) > x.size(-1);
    if (tall) x = x.transpose(-2, -1);
    auto norm = x.dim() == 2 ? x.norm() : x.norm(2, {-2, -1}, true);
    x.div_(norm.clamp_min(eps));
    if (steps == 0) return tall ? x.transpose(-2, -1) : x;

    auto gshape = x.sizes().vec();
    gshape.back() = x.size(-2);
    auto gram = torch::empty(gshape, x.options());
    auto poly = torch::empty_like(gram);
    auto work = torch::empty_like(x);
    auto spare = steps > 1 ? torch::empty_like(work) : work;
    for (int i = 0; i < steps; ++i) {
        const auto xt = x.transpose(-2, -1);
        if (x.dim() == 2) {
            at::mm_out(gram, x, xt);
            at::addmm_out(poly, gram, gram, gram, b, c);
        } else {
            at::bmm_out(gram, x, xt);
            at::baddbmm_out(poly, gram, gram, gram, b, c);
        }
        auto& out = (i % 2 == 0) ? work : spare;
        cublas_addmm(poly, x, out, a);
        x = out;
    }
    return tall ? x.transpose(-2, -1) : x;
}

Strategy select_strategy(const torch::Tensor& matrix,
                         int steps,
                         bool tall,
                         int sms,
                         int max_ctas) {
    if (steps <= 0 || !matrix.is_cuda() || !dense_matrix(matrix) || !ptr_aligned_16(matrix))
        return Strategy::TorchFallback;
    if (matrix.scalar_type() != at::kBFloat16 && matrix.scalar_type() != at::kFloat)
        return Strategy::TorchFallback;
    const int64_t m = tall ? matrix.size(-1) : matrix.size(-2);
    const int64_t n = tall ? matrix.size(-2) : matrix.size(-1);
    const int64_t batch = matrix.dim() == 3 ? matrix.size(0) : 1;
    const int64_t limit = std::numeric_limits<int>::max();
    if (m < 64 || n < 64 || (m % 64) != 0 || (n % 64) != 0 || batch > 65535 || m * n > limit ||
        m * m > limit)
        return Strategy::TorchFallback;
    if (at::cuda::getCurrentDeviceProperties()->major < 8) return Strategy::TorchFallback;

    if (!tall && matrix.is_contiguous() && m <= 512) {
        const int tri = static_cast<int>((m / 64) * (m / 64 + 1) / 2);
        const int safe_ctas = max_ctas > sms ? (max_ctas - sms) : max_ctas;
        if (safe_ctas / static_cast<int>(batch) >= tri) return Strategy::FusedSmallM;
    }
    return Strategy::SyrkHybrid;
}

void run_syrk_checked(const torch::Tensor& x,
                      torch::Tensor& output,
                      const c10::optional<torch::Tensor>& addend,
                      float alpha,
                      float beta,
                      const std::string& tile,
                      cudaStream_t stream) {
    const int64_t rows = x.size(-2), cols = x.size(-1);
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
    const void* add_ptr = (addend.has_value() && beta != 0.0f) ? addend->data_ptr() : nullptr;
    const int64_t s0 = add_ptr ? addend->stride(-2) : 0;
    const int64_t s1 = add_ptr ? addend->stride(-1) : 0;
    launch_syrk(p, add_ptr, s0, s1, alpha, beta, tile, !x.is_contiguous(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

torch::Tensor normalize(torch::Tensor x, float eps) {
    TORCH_CHECK(std::isfinite(eps) && eps >= 0.0f, "eps must be finite and non-negative");
    TORCH_CHECK(x.dim() == 2 || x.dim() == 3, "normalize expects a 2D or 3D tensor");
    const int64_t batch = x.dim() == 3 ? x.size(0) : 1;
    const int64_t elems_per_batch = x.size(-2) * x.size(-1);
    const bool fast_dtype =
        x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat;
    if (x.is_cuda() && fast_dtype && x.is_contiguous() && batch >= 1 && batch <= 65535 &&
        elems_per_batch >= 8 && (elems_per_batch % 8 == 0) && ptr_aligned_16(x)) {
        const at::cuda::OptionalCUDAGuard guard(device_of(x));
        const bool src_is_fp32 = x.scalar_type() == at::kFloat;
        torch::Tensor dst =
            src_is_fp32 ? torch::empty(x.sizes(), x.options().dtype(at::kBFloat16)) : x;
        constexpr int kThreads = 256;
        const int64_t vec_blocks = (elems_per_batch + kThreads * 8 - 1) / (kThreads * 8);
        const int num_partial_blocks =
            static_cast<int>(std::clamp<int64_t>(vec_blocks, 1, 256));
        auto partial = torch::empty({batch, num_partial_blocks}, x.options().dtype(at::kFloat));
        launch_ns_normalize(x.data_ptr(), dst.data_ptr(), partial.data_ptr<float>(),
                            num_partial_blocks, static_cast<int>(batch), elems_per_batch, eps,
                            src_is_fp32, at::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return dst;
    }
    auto out = x.to(at::kBFloat16);
    auto norm = out.dim() == 2 ? out.norm() : out.norm(2, {-2, -1}, true);
    out.div_(norm.clamp_min(eps));
    return out;
}

torch::Tensor newton_schulz(torch::Tensor matrix,
                            int steps,
                            float a,
                            float b,
                            float c,
                            float eps) {
    TORCH_CHECK(matrix.dim() == 2 || matrix.dim() == 3,
                "newton_schulz expects a 2D or 3D matrix");
    TORCH_CHECK(steps >= 0 && steps < 100, "invalid Newton-Schulz steps");
    TORCH_CHECK(std::isfinite(a) && std::isfinite(b) && std::isfinite(c) && std::isfinite(eps),
                "Newton-Schulz coefficients and eps must be finite");
    if (steps == 0) return normalize(matrix, eps);
    if (!matrix.is_cuda()) return torch_recurrence(matrix, steps, a, b, c, eps);

    const at::cuda::OptionalCUDAGuard guard(device_of(matrix));
    const bool tall = matrix.size(-2) > matrix.size(-1);
    const bool src_is_fp32 = matrix.scalar_type() == at::kFloat;
    const int sms = ns_device_sms();
    const int max_ctas = ns_fused_small_m_max_concurrent_ctas(src_is_fp32);
    const Strategy strategy = select_strategy(matrix, steps, tall, sms, max_ctas);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    switch (strategy) {
    case Strategy::FusedSmallM: {
        const int64_t batch = matrix.dim() == 3 ? matrix.size(0) : 1;
        const int64_t m = matrix.size(-2), n = matrix.size(-1);
        const int tiles_m = static_cast<int>(m / 64), tiles_n = static_cast<int>(n / 64);
        const int tri_tiles = tiles_m * (tiles_m + 1) / 2;
        const int safe_ctas = max_ctas > sms ? (max_ctas - sms) : max_ctas;
        const int desired = std::min(std::max(tiles_m * tiles_n, tri_tiles * 4), 256);
        const int ctas_per_batch = std::min(desired, safe_ctas / static_cast<int>(batch));
        const int sk1 =
            std::max(1, std::min(static_cast<int>(n / (64 * 4)), ctas_per_batch / tri_tiles));

        const auto bf16_opts = matrix.options().dtype(at::kBFloat16);
        auto gshape = matrix.sizes().vec();
        gshape.back() = m;
        auto gram = torch::empty(gshape, bf16_opts);
        auto poly = torch::empty_like(gram);
        auto work = torch::empty(matrix.sizes(), bf16_opts);
        auto spare = (steps > 1 || src_is_fp32) ? torch::empty_like(work) : work;
        auto tri_part = torch::empty({batch, sk1, tri_tiles, 64 * 64},
                                     matrix.options().dtype(at::kFloat));
        auto sync = torch::zeros({batch * (tri_tiles + 2)}, matrix.options().dtype(at::kInt));
        void* x_bf16_ptr = src_is_fp32 ? spare.data_ptr() : matrix.data_ptr();
        launch_ns_fused_small_m(matrix.data_ptr(), x_bf16_ptr, work.data_ptr(), spare.data_ptr(),
                                gram.data_ptr(), poly.data_ptr(), tri_part.data_ptr<float>(),
                                sync.data_ptr<int>(), static_cast<int>(batch), static_cast<int>(m),
                                static_cast<int>(n), steps, sk1, eps, a, b, c, ctas_per_batch,
                                src_is_fp32, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return (steps & 1) == 1 ? work : spare;
    }

    case Strategy::SyrkHybrid: {
        auto x = normalize(matrix, eps);
        if (tall) x = x.transpose(-2, -1);
        const int64_t m = x.size(-2), n = x.size(-1);
        const int batch = x.dim() == 3 ? static_cast<int>(x.size(0)) : 1;
        const int dev = x.device().index();
        const std::string s1_tile =
            select_syrk_tile(static_cast<int>(m), static_cast<int>(n), batch, !x.is_contiguous(),
                             false, dev);
        const std::string s2_tile =
            select_syrk_tile(static_cast<int>(m), static_cast<int>(m), batch, false, true, dev);
        if (s1_tile.empty() || s2_tile.empty()) {
            return torch_recurrence(matrix, steps, a, b, c, eps);
        }
        auto gshape = x.sizes().vec();
        gshape.back() = m;
        auto gram = torch::empty(gshape, x.options());
        auto poly = torch::empty_like(gram);
        auto work = torch::empty_like(x);
        auto spare = steps > 1 ? torch::empty_like(work) : work;
        for (int i = 0; i < steps; ++i) {
            run_syrk_checked(x, gram, c10::nullopt, 1.0f, 0.0f, s1_tile, stream);
            run_syrk_checked(gram, poly, gram, c, b, s2_tile, stream);
            auto& out = (i % 2 == 0) ? work : spare;
            cublas_addmm(poly, x, out, a);
            x = out;
        }
        return tall ? x.transpose(-2, -1) : x;
    }

    case Strategy::TorchFallback:
        return torch_recurrence(matrix, steps, a, b, c, eps);
    }
    return torch_recurrence(matrix, steps, a, b, c, eps);
}

void syrk_out(torch::Tensor x,
              torch::Tensor output,
              c10::optional<torch::Tensor> addend,
              float alpha,
              float beta,
              std::string tile) {
    TensorCheck(x, "x").cuda().dtype(at::kBFloat16);
    TensorCheck(output, "output").cuda().same_device(x).dtype(at::kBFloat16);
    TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && output.dim() == x.dim(),
                "x and output must be matching 2D or 3D matrices");
    TORCH_CHECK(x.dim() == 2 || output.size(0) == x.size(0), "batch size mismatch");
    TORCH_CHECK(dense_matrix(x) && dense_matrix(output), "matrices must be dense row/column-major");
    TORCH_CHECK(ptr_aligned_16(x), "x must be 16-byte aligned");
    const int64_t rows = x.size(-2), cols = x.size(-1);
    const int64_t limit = std::numeric_limits<int>::max();
    TORCH_CHECK(rows >= 64 && cols >= 64 && rows % 64 == 0 && cols % 64 == 0,
                "matrix dimensions must be positive multiples of 64");
    TORCH_CHECK(rows * cols <= limit && rows * rows <= limit,
                "matrix dimensions exceed the kernel limit");
    TORCH_CHECK(output.size(-2) == rows && output.size(-1) == rows,
                "output must have matching square matrix shape");
    TORCH_CHECK(!x.is_alias_of(output), "input and output must not alias");
    TORCH_CHECK(std::isfinite(alpha) && std::isfinite(beta), "coefficients must be finite");
    TORCH_CHECK(beta == 0.0f || addend.has_value(), "nonzero beta requires an addend");
    if (addend.has_value() && beta != 0.0f) {
        TORCH_CHECK(addend->device() == output.device() &&
                        addend->scalar_type() == output.scalar_type() &&
                        addend->sizes() == output.sizes() && dense_matrix(*addend),
                    "addend must match output device, dtype, shape and layout");
        TORCH_CHECK(!output.is_alias_of(*addend), "output must not alias addend");
    }

    const at::cuda::OptionalCUDAGuard guard(device_of(x));
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "BF16 tensor cores required");
    const int batch = x.dim() == 3 ? static_cast<int>(x.size(0)) : 1;
    if (tile.empty()) {
        tile = select_syrk_tile(static_cast<int>(rows), static_cast<int>(cols), batch,
                                !x.is_contiguous(), addend.has_value() && beta != 0.0f,
                                x.device().index());
        TORCH_CHECK(!tile.empty(), "no eligible SYRK tile for shape");
    }
    run_syrk_checked(x, output, addend, alpha, beta, tile, at::cuda::getCurrentCUDAStream().stream());
}

} // namespace astrai::newton_schulz
