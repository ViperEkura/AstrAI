/* GQA attention instantiations: head_dim=64, BF16 (pure CUDA, zero Torch headers). */
#include <api/native/attention_launch.h>
#include <kernel/attention/dense.cuh>
#include <kernel/attention/kvcache.cuh>
#include <kernel/attention/varlen.cuh>

namespace astrai::attention {

template <>
void launch_attention_dense_inst<64, DType::kBFloat16>(AttentionParams& p, cudaStream_t stream) {
    dense_detail::launch_dense<64, bf16>(p, stream);
}

template <>
void launch_attention_varlen_inst<64, DType::kBFloat16>(AttentionParams& p, cudaStream_t stream) {
    varlen_detail::launch_varlen<64, bf16>(p, stream);
}

template <>
void launch_attention_kvcache_inst<64, DType::kBFloat16>(AttentionParams& p,
                                                       bool fp8_cache,
                                                       cudaStream_t stream,
                                                       SplitAllocHook alloc) {
    kvcache_detail::launch_kvcache<64, bf16>(p, fp8_cache, stream, alloc);
}

} // namespace astrai::attention
