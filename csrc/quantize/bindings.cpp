/* TORCH_LIBRARY registration for quantization primitives; execution lives in entry.cpp. */
#include <api/native/quantize.h>
#include <api/torch/quantize.h>
#include <torch/library.h>

#include <tuple>

namespace {
using torch::Tensor;

float quant_max_of(at::ScalarType dtype) {
    switch (dtype) {
    case at::kFloat8_e4m3fn:
        return 448.0f;
    case at::kFloat8_e5m2:
        return 57344.0f;
    case at::kChar:
        return 127.0f;
    default:
        TORCH_CHECK(false, "quantize output dtype must be float8_e4m3fn, float8_e5m2 or int8");
    }
}

c10::optional<Tensor> opt_defined(const Tensor& t) {
    return t.defined() ? c10::optional<Tensor>(t) : c10::nullopt;
}

std::tuple<c10::optional<Tensor>, c10::optional<Tensor>, c10::optional<Tensor>>
to_tuple(const astrai::quant::QuantizeOutputs& outs) {
    return {opt_defined(outs.out), opt_defined(outs.out_t), opt_defined(outs.amax)};
}

std::tuple<c10::optional<Tensor>, c10::optional<Tensor>, c10::optional<Tensor>>
quantize_op(const Tensor& x,
            const Tensor& inv_scale,
            c10::optional<at::ScalarType> dtype,
            c10::optional<at::ScalarType> tdtype) {
    return to_tuple(astrai::quant::quantize(x, inv_scale, dtype, tdtype));
}

std::tuple<c10::optional<Tensor>, c10::optional<Tensor>, c10::optional<Tensor>>
quantize_scaled_op(const Tensor& x,
                   const Tensor& inv_scale,
                   const Tensor& ring_state,
                   int64_t hist_len,
                   int64_t hist_idx,
                   c10::optional<at::ScalarType> dtype,
                   c10::optional<at::ScalarType> tdtype,
                   int64_t margin,
                   c10::optional<double> quant_max,
                   const c10::optional<Tensor>& next_scale,
                   const c10::optional<Tensor>& next_inv_scale) {
    TORCH_CHECK(dtype.has_value() || tdtype.has_value(),
                "quantize_scaled requires dtype or tdtype");
    const double max =
        quant_max.has_value() ? *quant_max : quant_max_of(dtype.has_value() ? *dtype : *tdtype);
    return to_tuple(astrai::quant::quantize_scaled(
        x, inv_scale, ring_state, hist_len, hist_idx, dtype, tdtype, margin, max,
        next_scale.value_or(Tensor()), next_inv_scale.value_or(Tensor())));
}

std::tuple<Tensor, Tensor> quantize_mxfp8_op(const Tensor& x, c10::optional<at::ScalarType> dtype) {
    auto out = astrai::quant::quantize_mxfp8(x, dtype.value_or(at::kFloat8_e4m3fn));
    return {std::move(out.first), std::move(out.second)};
}

} // namespace

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("quantize(Tensor x, Tensor inv_scale, ScalarType? dtype=None, "
          "ScalarType? tdtype=None) -> (Tensor?, Tensor?, Tensor?)");
    m.def("quantize_scaled(Tensor x, Tensor inv_scale, Tensor(a!) ring_state, "
          "int hist_len, int hist_idx, ScalarType? dtype=None, ScalarType? tdtype=None, "
          "int margin=0, float? quant_max=None, Tensor(b!)? next_scale=None, "
          "Tensor(c!)? next_inv_scale=None) -> (Tensor?, Tensor?, Tensor?)");
    m.def("quantize_mxfp8(Tensor x, ScalarType? dtype=None) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("quantize", &quantize_op);
    m.impl("quantize_scaled", &quantize_scaled_op);
    m.impl("quantize_mxfp8", &quantize_mxfp8_op);
}
