/*
 * Linear cross-entropy and per-token logprobs host entry, cuBLAS projection,
 * C++ autograd, and TORCH_LIBRARY registration.
 * Compiled as pure host C++ (never routed through nvcc).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <torch/library.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <tuple>

#include <api/native/cross_entropy.h>
#include <api/torch/autograd.h>
#include <api/torch/check.h>

namespace astrai::cross_entropy {
namespace {

cudaDataType_t cublas_dtype(at::ScalarType dtype) {
    return dtype == at::kBFloat16 ? CUDA_R_16BF : dtype == at::kHalf ? CUDA_R_16F : CUDA_R_32F;
}

void accumulate_hidden(const torch::Tensor& dz,
                       const torch::Tensor& weight,
                       torch::Tensor& dx,
                       bool first) {
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    const auto dtype = cublas_dtype(weight.scalar_type());
    const float alpha = 1.0f;
    const float beta = first ? 0.0f : 1.0f;
    // Column-major dx[H,T] = W[H,V] @ dZ[V,T], with FP32 output.
    const auto status =
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, weight.size(1), dz.size(0), weight.size(0),
                     &alpha, weight.data_ptr(), dtype, weight.size(1), dz.data_ptr(), dtype,
                     dz.stride(0), &beta, dx.data_ptr(), CUDA_R_32F, weight.size(1),
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "CE hidden-gradient GEMM failed: ", int(status));
}

void accumulate_weight(const torch::Tensor& dz,
                       const torch::Tensor& hidden,
                       torch::Tensor& dw,
                       bool first) {
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    const auto dtype = cublas_dtype(hidden.scalar_type());
    const float alpha = 1.0f;
    const float beta = first ? 0.0f : 1.0f;
    // Row-major dW[V,H] is column-major dW[H,V] = X[H,T] @ dZ[T,V].
    const auto status =
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, hidden.size(1), dz.size(1), hidden.size(0),
                     &alpha, hidden.data_ptr(), dtype, hidden.size(1), dz.data_ptr(), dtype,
                     dz.stride(0), &beta, dw.data_ptr<float>(), CUDA_R_32F, hidden.size(1),
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "CE weight-gradient GEMM failed: ", int(status));
}

DType check_head_inputs(const torch::Tensor& hidden,
                        const torch::Tensor& weight,
                        const torch::Tensor& targets,
                        int64_t chunk_size,
                        bool allow_empty_rows) {
    TensorCheck(hidden, "hidden").cuda().dim(2).contiguous();
    const DType dtype = to_float_dtype(hidden.scalar_type(), "cross_entropy");
    TORCH_CHECK((allow_empty_rows || hidden.size(0) > 0) && hidden.size(1) > 0,
                "hidden must be nonempty");
    TensorCheck(weight, "weight").cuda().same_device(hidden).same_dtype(hidden).dim(2).contiguous();
    TORCH_CHECK(weight.size(0) > 0 && weight.size(1) == hidden.size(1),
                "weight must be a matching contiguous [vocab, hidden] matrix");
    TensorCheck(targets, "targets").cuda().same_device(hidden).dim(1).contiguous().dtype(at::kLong);
    TORCH_CHECK(targets.numel() == hidden.size(0), "targets length must match hidden rows");
    TORCH_CHECK(chunk_size > 0 && weight.size(0) <= INT_MAX && hidden.size(1) <= INT_MAX &&
                    hidden.size(0) <= INT_MAX && chunk_size <= INT_MAX,
                "invalid GEMM dimensions or chunk_size");
    return dtype;
}

torch::Tensor select_active_rows(const torch::Tensor& hidden,
                                 const torch::Tensor& weight,
                                 const torch::Tensor& mask) {
    // Large masked heads can avoid projecting ignored tokens. Dynamic nonzero
    // synchronizes its row count, so graph capture keeps the fixed-shape path.
    const double work = double(hidden.size(0)) * hidden.size(1) * weight.size(0);
    if (work < double(uint64_t(1) << 39) ||
        c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None) {
        return {};
    }
    auto indices = torch::nonzero(mask).flatten();
    return indices.numel() < hidden.size(0) ? indices : torch::Tensor();
}

template <typename RowKernel>
std::tuple<torch::Tensor, torch::Tensor> run_chunked_head_grad(const torch::Tensor& hidden,
                                                               const torch::Tensor& weight,
                                                               const torch::Tensor& valid_rows,
                                                               int64_t rows,
                                                               int64_t chunk_size,
                                                               bool need_hidden,
                                                               bool need_weight,
                                                               RowKernel&& row_kernel) {
    const auto options = hidden.options().dtype(at::kFloat);
    const int64_t chunk = std::min(chunk_size, rows);
    auto dx = need_hidden ? (valid_rows.defined() ? torch::zeros(hidden.sizes(), options)
                                                  : torch::empty(hidden.sizes(), options))
                          : torch::empty({0}, options);
    auto dw = need_weight ? torch::empty(weight.sizes(), options) : torch::empty({0}, options);
    auto selected_dx =
        need_hidden && valid_rows.defined() ? torch::empty({chunk, hidden.size(1)}, options) : dx;
    auto logits = torch::empty({chunk, weight.size(0)}, hidden.options());
    for (int64_t start = 0; start < rows; start += chunk) {
        const int64_t count = std::min(chunk, rows - start);
        auto row_indices =
            valid_rows.defined() ? valid_rows.narrow(0, start, count) : torch::Tensor();
        auto x = row_indices.defined() ? hidden.index_select(0, row_indices)
                                       : hidden.narrow(0, start, count);
        auto z = logits.narrow(0, 0, count);
        at::mm_out(z, x, weight.t());
        row_kernel(start, count, z);
        if (need_hidden) {
            auto dx_chunk = selected_dx.narrow(0, valid_rows.defined() ? 0 : start, count);
            accumulate_hidden(z, weight, dx_chunk, true);
            if (row_indices.defined()) dx.index_copy_(0, row_indices, dx_chunk);
        }
        if (need_weight) accumulate_weight(z, x, dw, start == 0);
    }
    return {dx, dw};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> linear_forward(const torch::Tensor& hidden,
                                                                       const torch::Tensor& weight,
                                                                       const torch::Tensor& targets,
                                                                       int64_t ignore_index,
                                                                       double smoothing,
                                                                       int64_t chunk_size,
                                                                       bool need_hidden,
                                                                       bool need_weight) {
    const DType dtype = check_head_inputs(hidden, weight, targets, chunk_size, false);
    TORCH_CHECK(std::isfinite(smoothing) && smoothing >= 0.0 && smoothing <= 1.0,
                "label_smoothing must be in [0, 1]");
    const c10::cuda::CUDAGuard guard(hidden.device());
    const auto options = hidden.options().dtype(at::kFloat);
    auto valid_rows = select_active_rows(hidden, weight, targets.ne(ignore_index));
    auto selected_targets = valid_rows.defined() ? targets.index_select(0, valid_rows) : targets;
    const int64_t rows = selected_targets.size(0);
    if (rows == 0) {
        return {torch::zeros({}, options),
                need_hidden ? torch::zeros(hidden.sizes(), options) : torch::empty({0}, options),
                need_weight ? torch::zeros(weight.sizes(), options) : torch::empty({0}, options)};
    }
    auto maxima = torch::empty({rows}, options);
    auto log_sums = torch::empty_like(maxima);
    auto losses = torch::empty_like(maxima);
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto [dx, dw] = run_chunked_head_grad(
        hidden, weight, valid_rows, rows, chunk_size, need_hidden, need_weight,
        [&](int64_t start, int64_t count, const torch::Tensor& z) {
            launch_ce_forward_rows(
                {z.data_ptr(), selected_targets.narrow(0, start, count).data_ptr<int64_t>(),
                 maxima.narrow(0, start, count).data_ptr<float>(),
                 log_sums.narrow(0, start, count).data_ptr<float>(),
                 losses.narrow(0, start, count).data_ptr<float>(), count, weight.size(0),
                 ignore_index, static_cast<float>(smoothing), need_hidden || need_weight, dtype},
                stream);
        });
    return {losses.sum(), dx, dw};
}

std::tuple<torch::Tensor, torch::Tensor> linear_backward(const torch::Tensor& dx_raw,
                                                         const torch::Tensor& dw_raw,
                                                         const torch::Tensor& scale,
                                                         const torch::Tensor& hidden,
                                                         const torch::Tensor& weight) {
    const c10::cuda::CUDAGuard guard(hidden.device());
    const DType dtype = to_float_dtype(hidden.scalar_type(), "cross_entropy");
    TensorCheck(scale, "scale").same_device(hidden).dtype(at::kFloat).contiguous();
    TORCH_CHECK(scale.numel() == 1, "invalid loss scale");
    TensorCheck(dx_raw, "dx_raw").same_device(hidden).dtype(at::kFloat).contiguous();
    TensorCheck(dw_raw, "dw_raw").same_device(hidden).dtype(at::kFloat).contiguous();
    TORCH_CHECK((dx_raw.numel() == 0 || dx_raw.sizes() == hidden.sizes()) &&
                    (dw_raw.numel() == 0 || dw_raw.sizes() == weight.sizes()) &&
                    hidden.scalar_type() == weight.scalar_type(),
                "invalid precomputed gradient shapes or output dtype");
    auto dx = dx_raw.numel() ? torch::empty_like(hidden) : torch::empty({0}, hidden.options());
    auto dw = dw_raw.numel() ? torch::empty_like(weight) : torch::empty({0}, weight.options());
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (dx_raw.numel()) {
        launch_scale_precomputed({dx_raw.data_ptr<float>(), scale.data_ptr<float>(), dx.data_ptr(),
                                  dx_raw.numel(), dtype},
                                 stream);
    }
    if (dw_raw.numel()) {
        launch_scale_precomputed({dw_raw.data_ptr<float>(), scale.data_ptr<float>(), dw.data_ptr(),
                                  dw_raw.numel(), dtype},
                                 stream);
    }
    return {dx, dw};
}

std::tuple<torch::Tensor, torch::Tensor> logprobs_forward(const torch::Tensor& hidden,
                                                          const torch::Tensor& weight,
                                                          const torch::Tensor& targets,
                                                          double temperature,
                                                          int64_t chunk_size) {
    const DType dtype = check_head_inputs(hidden, weight, targets, chunk_size, true);
    TORCH_CHECK(std::isfinite(temperature) && temperature > 0.0,
                "temperature must be finite and positive");
    const c10::cuda::CUDAGuard guard(hidden.device());
    const auto options = hidden.options().dtype(at::kFloat);
    const int64_t rows = hidden.size(0);
    auto logprobs = torch::empty({rows}, options);
    auto lse = torch::empty({rows}, options);
    if (rows == 0) return {logprobs, lse};
    const int64_t chunk = std::min(chunk_size, rows);
    const float inv_temp = static_cast<float>(1.0 / temperature);
    auto logits = torch::empty({chunk, weight.size(0)}, hidden.options());
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    for (int64_t start = 0; start < rows; start += chunk) {
        const int64_t count = std::min(chunk, rows - start);
        auto z = logits.narrow(0, 0, count);
        at::mm_out(z, hidden.narrow(0, start, count), weight.t());
        launch_logprobs_forward_rows(
            {z.data_ptr(), targets.narrow(0, start, count).data_ptr<int64_t>(),
             logprobs.narrow(0, start, count).data_ptr<float>(),
             lse.narrow(0, start, count).data_ptr<float>(), count, weight.size(0), inv_temp, dtype},
            stream);
    }
    return {logprobs, lse};
}

std::tuple<torch::Tensor, torch::Tensor> logprobs_backward(const torch::Tensor& hidden,
                                                           const torch::Tensor& weight,
                                                           const torch::Tensor& targets,
                                                           const torch::Tensor& lse,
                                                           const torch::Tensor& grad_logprobs,
                                                           double temperature,
                                                           int64_t chunk_size,
                                                           bool need_hidden,
                                                           bool need_weight) {
    const DType dtype = check_head_inputs(hidden, weight, targets, chunk_size, true);
    TORCH_CHECK(std::isfinite(temperature) && temperature > 0.0,
                "temperature must be finite and positive");
    const c10::cuda::CUDAGuard guard(hidden.device());
    if (!need_hidden && !need_weight) {
        return {torch::empty({0}, hidden.options()), torch::empty({0}, weight.options())};
    }
    if (hidden.size(0) == 0) {
        return {
            need_hidden ? torch::empty_like(hidden) : torch::empty({0}, hidden.options()),
            need_weight ? torch::zeros_like(weight) : torch::empty({0}, weight.options()),
        };
    }
    auto g = grad_logprobs.to(at::kFloat).contiguous();
    TensorCheck(g, "grad_logprobs").same_device(hidden).dim(1);
    TORCH_CHECK(g.numel() == hidden.size(0), "grad_logprobs length must match hidden rows");
    TensorCheck(lse, "lse").same_device(hidden).dtype(at::kFloat).contiguous().dim(1);
    TORCH_CHECK(lse.numel() == hidden.size(0), "invalid saved lse buffer");

    auto valid_rows = select_active_rows(hidden, weight, g.ne(0.0f));
    auto selected_targets = valid_rows.defined() ? targets.index_select(0, valid_rows) : targets;
    auto selected_lse = valid_rows.defined() ? lse.index_select(0, valid_rows) : lse;
    auto selected_g = valid_rows.defined() ? g.index_select(0, valid_rows) : g;
    const int64_t rows = selected_targets.size(0);
    if (rows == 0) {
        return {
            need_hidden ? torch::zeros_like(hidden) : torch::empty({0}, hidden.options()),
            need_weight ? torch::zeros_like(weight) : torch::empty({0}, weight.options()),
        };
    }
    const float inv_temp = static_cast<float>(1.0 / temperature);
    auto max_abs = selected_g.abs().amax().reshape({1}).contiguous();
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto [dx_raw, dw_raw] = run_chunked_head_grad(
        hidden, weight, valid_rows, rows, chunk_size, need_hidden, need_weight,
        [&](int64_t start, int64_t count, const torch::Tensor& z) {
            launch_logprobs_backward_rows(
                {z.data_ptr(), selected_targets.narrow(0, start, count).data_ptr<int64_t>(),
                 selected_lse.narrow(0, start, count).data_ptr<float>(),
                 selected_g.narrow(0, start, count).data_ptr<float>(), max_abs.data_ptr<float>(),
                 count, weight.size(0), inv_temp, dtype},
                stream);
        });
    return linear_backward(dx_raw, dw_raw, (max_abs * inv_temp).contiguous(), hidden, weight);
}

struct LinearCEAutograd : public torch::autograd::Function<LinearCEAutograd> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 const torch::Tensor& hidden,
                                 const torch::Tensor& weight,
                                 const torch::Tensor& targets,
                                 int64_t ignore_index,
                                 double smoothing,
                                 int64_t chunk_size) {
        const bool need_hidden = hidden.requires_grad();
        const bool need_weight = weight.requires_grad();
        ctx->saved_data["need_hidden"] = need_hidden;
        ctx->saved_data["need_weight"] = need_weight;
        at::AutoDispatchBelowADInplaceOrView guard;
        auto [loss, dx_raw, dw_raw] = linear_forward(
            hidden, weight, targets, ignore_index, smoothing, chunk_size, need_hidden, need_weight);
        // Save immutable FP32 projected gradients + source tensors for version checks.
        ctx->save_for_backward({dx_raw, dw_raw, hidden, weight});
        return loss;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const bool need_hidden = ctx->saved_data["need_hidden"].toBool();
        const bool need_weight = ctx->saved_data["need_weight"].toBool();
        at::AutoDispatchBelowADInplaceOrView guard;
        auto scale = grad_outputs[0].to(at::kFloat).contiguous();
        auto [dx, dw] = linear_backward(saved[0], saved[1], scale, saved[2], saved[3]);
        return {
            need_hidden ? dx : torch::Tensor(),
            need_weight ? dw : torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
        };
    }
};

struct LinearLogprobsAutograd : public torch::autograd::Function<LinearLogprobsAutograd> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 const torch::Tensor& hidden,
                                 const torch::Tensor& weight,
                                 const torch::Tensor& targets,
                                 double temperature,
                                 int64_t chunk_size) {
        ctx->saved_data["need_hidden"] = hidden.requires_grad();
        ctx->saved_data["need_weight"] = weight.requires_grad();
        ctx->saved_data["temperature"] = temperature;
        ctx->saved_data["chunk_size"] = chunk_size;
        at::AutoDispatchBelowADInplaceOrView guard;
        auto [logprobs, lse] = logprobs_forward(hidden, weight, targets, temperature, chunk_size);
        ctx->save_for_backward({hidden, weight, targets, lse});
        return logprobs;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const bool need_hidden = ctx->saved_data["need_hidden"].toBool();
        const bool need_weight = ctx->saved_data["need_weight"].toBool();
        const double temperature = ctx->saved_data["temperature"].toDouble();
        const int64_t chunk_size = ctx->saved_data["chunk_size"].toInt();
        at::AutoDispatchBelowADInplaceOrView guard;
        auto [dx, dw] = logprobs_backward(saved[0], saved[1], saved[2], saved[3], grad_outputs[0],
                                          temperature, chunk_size, need_hidden, need_weight);
        return {
            need_hidden ? dx : torch::Tensor(),
            need_weight ? dw : torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
        };
    }
};

} // namespace

torch::Tensor linear_ce_cuda(const torch::Tensor& hidden,
                             const torch::Tensor& weight,
                             const torch::Tensor& targets,
                             int64_t ignore_index,
                             double smoothing,
                             int64_t chunk_size) {
    return std::get<0>(
        linear_forward(hidden, weight, targets, ignore_index, smoothing, chunk_size, false, false));
}

torch::Tensor linear_ce_autograd(const torch::Tensor& hidden,
                                 const torch::Tensor& weight,
                                 const torch::Tensor& targets,
                                 int64_t ignore_index,
                                 double smoothing,
                                 int64_t chunk_size) {
    return dispatch_autograd<LinearCEAutograd>(linear_ce_cuda, any_requires_grad(hidden, weight),
                                               hidden, weight, targets, ignore_index, smoothing,
                                               chunk_size);
}

torch::Tensor linear_logprobs_cuda(const torch::Tensor& hidden,
                                   const torch::Tensor& weight,
                                   const torch::Tensor& targets,
                                   double temperature,
                                   int64_t chunk_size) {
    return std::get<0>(logprobs_forward(hidden, weight, targets, temperature, chunk_size));
}

torch::Tensor linear_logprobs_autograd(const torch::Tensor& hidden,
                                       const torch::Tensor& weight,
                                       const torch::Tensor& targets,
                                       double temperature,
                                       int64_t chunk_size) {
    return dispatch_autograd<LinearLogprobsAutograd>(linear_logprobs_cuda,
                                                     any_requires_grad(hidden, weight), hidden,
                                                     weight, targets, temperature, chunk_size);
}

} // namespace astrai::cross_entropy

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("linear_cross_entropy(Tensor hidden, Tensor weight, Tensor targets, "
          "int ignore_index, float smoothing, int chunk_size) -> Tensor");
    m.def("linear_logprobs(Tensor hidden, Tensor weight, Tensor targets, "
          "float temperature, int chunk_size) -> Tensor");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("linear_cross_entropy", &astrai::cross_entropy::linear_ce_cuda);
    m.impl("linear_logprobs", &astrai::cross_entropy::linear_logprobs_cuda);
}

TORCH_LIBRARY_IMPL(astrai, Autograd, m) {
    m.impl("linear_cross_entropy", &astrai::cross_entropy::linear_ce_autograd);
    m.impl("linear_logprobs", &astrai::cross_entropy::linear_logprobs_autograd);
}
