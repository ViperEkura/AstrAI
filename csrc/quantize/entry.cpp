/* Pure host C++ Torch validation, allocation, and dispatch for quantize & mxfp8. */
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/EmptyTensor.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <cmath>

#include <api/native/quantize.h>
#include <api/torch/check.h>
#include <api/torch/quantize.h>

#include "kernels.h"

namespace astrai::quant {
namespace {

DType check_quant_out_dtype(at::ScalarType dt) {
    TORCH_CHECK(dt == at::kFloat8_e4m3fn || dt == at::kFloat8_e5m2 || dt == at::kChar,
                "quantize output dtype must be float8_e4m3fn, float8_e5m2 or int8");
    return to_native_dtype(dt, "quantize");
}

void check_scalar(const torch::Tensor& t, c10::Device device, const char* name) {
    TensorCheck(t, name).defined().cuda().device(device).dtype(at::kFloat);
    TORCH_CHECK(t.numel() == 1, name, " must be a scalar");
}

void check_inputs(const torch::Tensor& x,
                  const torch::Tensor& inv_scale,
                  c10::optional<at::ScalarType> dtype,
                  c10::optional<at::ScalarType> tdtype,
                  QuantParams& p) {
    TensorCheck(x, "x").cuda();
    TORCH_CHECK(x.dim() >= 1, "quantize requires a 1D+ input");
    (void)to_float_dtype(x.scalar_type(), "quantize");
    TORCH_CHECK(dtype.has_value() || tdtype.has_value(), "quantize requires dtype or tdtype");
    if (dtype.has_value()) (void)check_quant_out_dtype(*dtype);
    if (tdtype.has_value()) (void)check_quant_out_dtype(*tdtype);
    TORCH_CHECK(!tdtype.has_value() || x.dim() >= 2,
                "transposed quantize output needs a 2D+ tensor");
    const auto* device = at::cuda::getDeviceProperties(x.device().index());
    TORCH_CHECK(device->major >= 8, "quantize requires compute capability 8.0+");
    const int64_t input_cols = x.size(-1);
    int64_t input_rows = 1;
    for (int axis = 0; axis + 1 < x.dim(); ++axis) {
        const int64_t size = x.size(axis);
        TORCH_CHECK(size == 0 || input_rows <= INT64_MAX / size,
                    "quantize row extent overflows int64");
        input_rows *= size;
    }
    const int64_t cols = x.numel() == 0 ? 1 : input_cols;
    const int64_t rows = x.numel() == 0 ? 0 : input_rows;
    TORCH_CHECK(cols <= INT_MAX - 63 && rows <= INT_MAX - 31 &&
                    (rows + 31) / 32 <= device->maxGridSize[1],
                "quantize tensor exceeds CUDA tiled grid limits");
    TensorCheck(inv_scale, "inv_scale").defined().cuda().same_device(x).dtype(at::kFloat);
    if (inv_scale.numel() != 1) {
        TORCH_CHECK(inv_scale.dim() == 1 || inv_scale.dim() == 2,
                    "inv_scale must be a scalar or a 1D/2D tensor broadcastable to [rows, cols]");
        const int64_t scale_rows = inv_scale.dim() == 1 ? 1 : inv_scale.size(0);
        const int64_t scale_cols = inv_scale.size(-1);
        TORCH_CHECK((scale_rows == 1 || scale_rows == input_rows) &&
                        (scale_cols == 1 || scale_cols == input_cols),
                    "inv_scale shape must broadcast to flattened input [", input_rows, ", ",
                    input_cols, "]");
        const int64_t row_stride = scale_rows == 1 ? 0 : inv_scale.stride(0);
        const int64_t col_stride = scale_cols == 1 ? 0 : inv_scale.stride(-1);
        TORCH_CHECK(row_stride >= 0 && row_stride <= INT_MAX && col_stride >= 0 &&
                        col_stride <= INT_MAX,
                    "inv_scale strides must fit nonnegative native int fields");
        p.inv_scale_row_stride = static_cast<int>(row_stride);
        p.inv_scale_col_stride = static_cast<int>(col_stride);
    }
    p.inv_scale = inv_scale.data_ptr<float>();
    p.rows = static_cast<int>(rows);
    p.cols = static_cast<int>(cols);
    p.out_row_stride = p.cols;
    p.out_col_stride = 1;
}

void prepare_and_launch(const torch::Tensor& x,
                        c10::optional<at::ScalarType> dtype,
                        c10::optional<at::ScalarType> tdtype,
                        QuantParams& p,
                        QuantizeOutputs& outs) {
    auto input = x.contiguous();
    p.input_ptr = input.data_ptr();
    if (dtype.has_value()) {
        outs.out = torch::Tensor(
            at::detail::empty_cuda(input.sizes(), *dtype, input.device(), std::nullopt));
        p.output_ptr = outs.out.data_ptr();
    }
    if (tdtype.has_value()) {
        outs.out_t = torch::Tensor(
            at::detail::empty_cuda({p.cols, p.rows}, *tdtype, input.device(), std::nullopt));
        p.output_transposed_ptr = outs.out_t.data_ptr();
    }
    const auto a = dtype.has_value() ? *dtype : *tdtype;
    const auto b = tdtype.has_value() ? *tdtype : a;
    launch_quantize_op(p, to_float_dtype(input.scalar_type(), "quantize"), check_quant_out_dtype(a),
                       check_quant_out_dtype(b), at::cuda::getCurrentCUDAStream().stream());
}

} // namespace

QuantizeOutputs quantize(const torch::Tensor& x,
                         const torch::Tensor& inv_scale,
                         c10::optional<at::ScalarType> dtype,
                         c10::optional<at::ScalarType> tdtype) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    QuantParams p{};
    QuantizeOutputs outs;
    check_inputs(x, inv_scale, dtype, tdtype, p);
    prepare_and_launch(x, dtype, tdtype, p, outs);
    return outs;
}

QuantizeOutputs quantize_scaled(const torch::Tensor& x,
                                const torch::Tensor& inv_scale,
                                const torch::Tensor& ring_state,
                                int64_t hist_len,
                                int64_t hist_idx,
                                c10::optional<at::ScalarType> dtype,
                                c10::optional<at::ScalarType> tdtype,
                                int64_t margin,
                                double quant_max,
                                const torch::Tensor& next_scale,
                                const torch::Tensor& next_inv_scale) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    QuantParams p{};
    QuantizeOutputs outs;
    check_inputs(x, inv_scale, dtype, tdtype, p);
    TORCH_CHECK(inv_scale.numel() == 1, "quantize_scaled requires a scalar inv_scale");
    TensorCheck(ring_state, "ring_state")
        .defined()
        .cuda()
        .same_device(x)
        .dim(1)
        .dtype(at::kFloat)
        .contiguous();
    TORCH_CHECK(hist_len > 0 && hist_len <= INT_MAX - kFoldSlots - 6 && hist_idx >= 0 &&
                    hist_idx < hist_len,
                "invalid ring history length or index");
    const RingLayout layout{static_cast<int>(hist_len)};
    TORCH_CHECK(ring_state.numel() >= layout.size(1), "ring_state too small for hist_len");
    TORCH_CHECK(next_scale.defined() == next_inv_scale.defined(),
                "next_scale and next_inv_scale must be provided together");
    if (next_scale.defined()) {
        check_scalar(next_scale, x.device(), "next_scale");
        check_scalar(next_inv_scale, x.device(), "next_inv_scale");
    }
    const float pow2 = static_cast<float>(std::pow(2.0, static_cast<double>(margin)));
    const float format_max = static_cast<float>(quant_max);
    TORCH_CHECK(std::isfinite(pow2) && pow2 > 0 && std::isfinite(format_max) && format_max > 0,
                "margin and quant_max must produce finite positive scale factors");
    float* base = ring_state.data_ptr<float>();
    outs.amax = ring_state.narrow(0, layout.amax(), 1);
    p.ring_state = base;
    p.hist_len = layout.hist_len;
    p.hist_idx = static_cast<int>(hist_idx);
    p.next_scale = next_scale.defined() ? next_scale.data_ptr<float>() : base + layout.scale();
    p.next_inv_scale =
        next_inv_scale.defined() ? next_inv_scale.data_ptr<float>() : base + layout.recip();
    p.quant_max = format_max;
    p.pow2_margin = pow2;
    prepare_and_launch(x, dtype, tdtype, p, outs);
    return outs;
}

std::pair<torch::Tensor, torch::Tensor> quantize_mxfp8(const torch::Tensor& x,
                                                       at::ScalarType dtype) {
    TensorCheck(x, "x").cuda();
    TORCH_CHECK(x.dim() >= 1, "quantize_mxfp8: input must have at least 1 dimension");
    const DType in_dt = to_float_dtype(x.scalar_type(), "quantize_mxfp8");
    const int64_t k = x.size(-1);
    TORCH_CHECK(k > 0 && (k % 32) == 0,
                "quantize_mxfp8: last dim K must be a positive multiple of 32 (got ", k, ")");
    TORCH_CHECK(dtype == at::kFloat8_e4m3fn || dtype == at::kFloat8_e5m2,
                "quantize_mxfp8: dtype must be float8_e4m3fn or float8_e5m2");
    const torch::Tensor xc = x.contiguous();
    auto scale_sizes = xc.sizes().vec();
    scale_sizes.back() = k / 32;
    torch::Tensor q = torch::empty(xc.sizes(), xc.options().dtype(dtype));
    torch::Tensor scales = torch::empty(scale_sizes, xc.options().dtype(at::kByte));
    const c10::cuda::CUDAGuard guard(xc.device());
    launch_mxfp8_quantize_op(xc.data_ptr(), q.data_ptr(), scales.data_ptr<uint8_t>(),
                             xc.numel() / 32, in_dt, to_native_dtype(dtype, "quantize_mxfp8"),
                             at::cuda::getCurrentCUDAStream().stream());
    return {q, scales};
}

} // namespace astrai::quant
