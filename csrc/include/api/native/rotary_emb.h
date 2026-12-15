#pragma once
/* Pure-CUDA rotary embedding launch contract (zero Torch dependency). */

#include <cuda_runtime.h>

#include <cstdint>

#include <api/native/dtype.h>

namespace astrai::rotary {

struct RotaryParams {
    const void* x;
    const float* freqs_cis;
    void* out;
    int64_t batch;
    int64_t seq_len;
    int64_t heads;
    int64_t dim;
    int64_t stride0;
    int64_t stride1;
    int64_t head_stride;
    int64_t freqs_stride0;
    int64_t freqs_stride1;
    DType dtype;
    bool interleaved;
};

void launch_rotary_forward(const RotaryParams& p, cudaStream_t stream);
void launch_rotary_backward(const RotaryParams& p, cudaStream_t stream);

} // namespace astrai::rotary
