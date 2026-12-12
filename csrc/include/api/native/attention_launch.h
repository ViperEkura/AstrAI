#pragma once
/* Pure-CUDA attention dispatch boundary (zero Torch headers). */

#include <cuda_runtime.h>

#include <api/native/attention.h>
#include <api/native/dtype.h>

namespace astrai::attention {

struct SplitAllocHook {
    void (*allocate)(void* ctx, bool direct);
    void* ctx;
};

template <int HeadDim, DType Dtype>
void launch_attention_dense_inst(AttentionParams& p, cudaStream_t stream);

template <int HeadDim, DType Dtype>
void launch_attention_varlen_inst(AttentionParams& p, cudaStream_t stream);

template <int HeadDim, DType Dtype>
void launch_attention_kvcache_inst(AttentionParams& p,
                                   bool fp8_cache,
                                   cudaStream_t stream,
                                   SplitAllocHook alloc);

void launch_append_kv_op(AttentionParams& p, DType dtype, bool fp8_cache, cudaStream_t stream);

} // namespace astrai::attention
