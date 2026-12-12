#pragma once
/* Fluent CUDA tensor validation helpers for pure host C++ operator entries. */

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <c10/util/StringUtil.h>
#include <torch/types.h>

#include <api/native/dtype.h>

#include <initializer_list>
#include <string>

namespace astrai {

inline bool dtype_supported(at::ScalarType dtype, std::initializer_list<at::ScalarType> types) {
    for (const auto type : types)
        if (dtype == type) return true;
    return false;
}

inline std::string dtype_names(std::initializer_list<at::ScalarType> types) {
    std::string names;
    for (const auto type : types)
        names += c10::str(names.empty() ? "" : ", ", c10::toString(type));
    return names;
}

inline DType to_native_dtype(at::ScalarType dtype, const char* op_name = "kernel") {
    switch (dtype) {
    case at::kFloat:
        return DType::kFloat32;
    case at::kHalf:
        return DType::kFloat16;
    case at::kBFloat16:
        return DType::kBFloat16;
    case at::kFloat8_e4m3fn:
        return DType::kFloat8E4M3;
    case at::kFloat8_e5m2:
        return DType::kFloat8E5M2;
    case at::kChar:
        return DType::kInt8;
    default:
        TORCH_CHECK(false, op_name, " does not support dtype ", c10::toString(dtype));
    }
}

inline DType to_float_dtype(at::ScalarType dtype, const char* op_name = "kernel") {
    TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat, op_name,
                " supports BF16, FP16, and FP32, got ", c10::toString(dtype));
    return to_native_dtype(dtype, op_name);
}

class TensorCheck {
  public:
    TensorCheck(const torch::Tensor& tensor, const char* name) : tensor_(tensor), name_(name) {}

    const TensorCheck& defined() const {
        TORCH_CHECK(tensor_.defined(), name_, " must be defined");
        return *this;
    }

    const TensorCheck& cuda() const {
        TORCH_CHECK(tensor_.is_cuda(), name_, " must be a CUDA tensor");
        return *this;
    }

    const TensorCheck& contiguous() const {
        TORCH_CHECK(tensor_.is_contiguous(), name_, " must be contiguous");
        return *this;
    }

    const TensorCheck& inner_contiguous() const {
        TORCH_CHECK(tensor_.stride(-1) == 1, name_, " innermost axis must be contiguous");
        return *this;
    }

    const TensorCheck& device(c10::Device expected) const {
        TORCH_CHECK(tensor_.device() == expected, name_, " must be on the same device");
        return *this;
    }

    const TensorCheck& dim(int64_t expected) const {
        TORCH_CHECK(tensor_.dim() == expected, name_, " must be ", expected, "D, got ",
                    tensor_.dim(), "D");
        return *this;
    }

    const TensorCheck& dtype(at::ScalarType expected) const {
        TORCH_CHECK(tensor_.scalar_type() == expected, name_, " must have dtype ",
                    c10::toString(expected), ", got ", c10::toString(tensor_.scalar_type()));
        return *this;
    }

    const TensorCheck& dtypes(std::initializer_list<at::ScalarType> allowed) const {
        TORCH_CHECK(dtype_supported(tensor_.scalar_type(), allowed), name_,
                    " dtype must be one of [", dtype_names(allowed), "], got ",
                    c10::toString(tensor_.scalar_type()));
        return *this;
    }

    const TensorCheck& same_device(const torch::Tensor& other) const {
        TORCH_CHECK(tensor_.device() == other.device(), name_,
                    " must share a CUDA device with input");
        return *this;
    }

    const TensorCheck& same_dtype(const torch::Tensor& other) const {
        TORCH_CHECK(tensor_.scalar_type() == other.scalar_type(), name_,
                    " must have the same dtype as input");
        return *this;
    }

    const TensorCheck& same_shape(const torch::Tensor& other) const {
        TORCH_CHECK(tensor_.sizes() == other.sizes(), name_, " must have the same shape as input");
        return *this;
    }

  private:
    const torch::Tensor& tensor_;
    const char* name_;
};

} // namespace astrai
