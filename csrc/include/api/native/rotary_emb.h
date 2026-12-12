#pragma once
/* Pure-CUDA rotary embedding launch contract (zero Torch dependency). */

#include <cuda_runtime.h>

#include <cstdint>

namespace astrai::rotary {

struct RotaryParams {
    const void* x;
    const float* freqs_cis;
    void* out;
    int tokens;
    int heads;
    int dim;
    int seq_len;
    int64_t stride0;
    int64_t stride1;
    int64_t head_stride;
};

void launch_rotary_forward(const RotaryParams& p, cudaStream_t stream);
void launch_rotary_backward(const RotaryParams& p, cudaStream_t stream);

} // namespace astrai::rotary
