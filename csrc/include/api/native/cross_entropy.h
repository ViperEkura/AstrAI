#pragma once
/* Pure-CUDA cross-entropy and per-token logprobs kernel launch contracts. */

#include <cuda_runtime.h>

#include <cstdint>

#include <api/native/dtype.h>

namespace astrai::cross_entropy {

struct CeRowsParams {
    void* logits;
    const int64_t* targets;
    float* maxima;
    float* log_sums;
    float* losses;
    int64_t rows;
    int64_t vocab;
    int64_t ignore_index;
    float smoothing;
    bool compute_gradient;
    DType dtype;
};

struct ScalePrecomputedParams {
    const float* raw;
    const float* scale;
    void* output;
    int64_t elements;
    DType dtype;
};

struct LogprobsForwardRowsParams {
    const void* logits;
    const int64_t* targets;
    float* logprobs;
    float* lse;
    int64_t rows;
    int64_t vocab;
    float inv_temp;
    DType dtype;
};

struct LogprobsBackwardRowsParams {
    void* logits;
    const int64_t* targets;
    const float* lse;
    const float* grad_logprobs;
    const float* max_abs_grad;
    int64_t rows;
    int64_t vocab;
    float inv_temp;
    DType dtype;
};

void launch_ce_forward_rows(const CeRowsParams& p, cudaStream_t stream);
void launch_scale_precomputed(const ScalePrecomputedParams& p, cudaStream_t stream);
void launch_logprobs_forward_rows(const LogprobsForwardRowsParams& p, cudaStream_t stream);
void launch_logprobs_backward_rows(const LogprobsBackwardRowsParams& p, cudaStream_t stream);

} // namespace astrai::cross_entropy
