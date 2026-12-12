#pragma once
/* Pure-CUDA SwiGLU launch contract (zero Torch dependency). */

#include <cuda_runtime.h>

#include <cstdint>

#include <api/native/dtype.h>

namespace astrai::swiglu {

struct SwiGLUForwardParams {
    const void* up;
    const void* gate;
    void* out;
    int64_t numel;
    DType dtype;
};

struct SwiGLUBackwardParams {
    const void* grad;
    const void* up;
    const void* gate;
    void* grad_up;
    void* grad_gate;
    int64_t numel;
    DType dtype;
};

void launch_swiglu_forward(const SwiGLUForwardParams& p, cudaStream_t stream);
void launch_swiglu_backward(const SwiGLUBackwardParams& p, cudaStream_t stream);

} // namespace astrai::swiglu
