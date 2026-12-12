#pragma once
/* Private native launcher bridge between quantize/entry.cpp and quantize/kernels.cu. */
#include <cuda_runtime.h>

#include <cstdint>

#include <api/native/dtype.h>
#include <api/native/quantize.h>

namespace astrai::quant {

void launch_quantize_op(
    const QuantParams& p, DType in_dt, DType out_dt, DType tout_dt, cudaStream_t stream);

void launch_mxfp8_quantize_op(const void* x,
                              void* q,
                              uint8_t* scales,
                              int64_t num_blocks,
                              DType in_dt,
                              DType out_dt,
                              cudaStream_t stream);

} // namespace astrai::quant
