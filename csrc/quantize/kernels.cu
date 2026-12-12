/* Pure CUDA quantization kernel launchers (zero Torch/pybind dependencies). */
#include "kernels.h"

#include <cstdint>
#include <stdexcept>

#include <datatype/element.cuh>
#include <kernel/quantize/mxfp8.cuh>
#include <launcher/quantize.cuh>
#include <utils/launch.cuh>

namespace astrai::quant {
namespace {

template <typename Fn> void dispatch_in_dtype(DType dt, Fn&& fn) {
    switch (dt) {
    case DType::kBFloat16:
        return fn.template operator()<bf16>();
    case DType::kFloat16:
        return fn.template operator()<fp16>();
    case DType::kFloat32:
        return fn.template operator()<float>();
    default:
        throw std::invalid_argument("unsupported quantize input dtype");
    }
}

template <typename Fn> void dispatch_out_dtype(DType dt, Fn&& fn) {
    switch (dt) {
    case DType::kFloat8E4M3:
        return fn.template operator()<fp8_e4m3>();
    case DType::kFloat8E5M2:
        return fn.template operator()<fp8_e5m2>();
    case DType::kInt8:
        return fn.template operator()<int8_t>();
    default:
        throw std::invalid_argument("unsupported quantize output dtype");
    }
}

} // namespace

void launch_quantize_op(
    const QuantParams& p, DType in_dt, DType out_dt, DType tout_dt, cudaStream_t stream) {
    dispatch_in_dtype(in_dt, [&]<typename InT>() {
        dispatch_out_dtype(out_dt, [&]<typename OutT>() {
            dispatch_out_dtype(
                tout_dt, [&]<typename TOutT>() { launch_quantize<InT, OutT, TOutT>(p, stream); });
        });
    });
}

void launch_mxfp8_quantize_op(const void* x,
                              void* q,
                              uint8_t* scales,
                              int64_t num_blocks,
                              DType in_dt,
                              DType out_dt,
                              cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int64_t blocks = (num_blocks * 8 + kThreads - 1) / kThreads;
    dispatch_in_dtype(in_dt, [&]<typename InT>() {
        if (out_dt == DType::kFloat8E4M3) {
            mxfp8_quantize_kernel<InT, __nv_fp8_e4m3><<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const InT*>(x), reinterpret_cast<__nv_fp8_e4m3*>(q), scales,
                num_blocks);
        } else {
            mxfp8_quantize_kernel<InT, __nv_fp8_e5m2><<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const InT*>(x), reinterpret_cast<__nv_fp8_e5m2*>(q), scales,
                num_blocks);
        }
    });
    ASTRAI_LAUNCH_CHECK();
}

} // namespace astrai::quant
