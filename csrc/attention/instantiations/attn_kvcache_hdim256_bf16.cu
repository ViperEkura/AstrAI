/* GQA paged KV cache instantiations: head_dim=256, BF16 (pure CUDA, zero Torch headers). */
#include <api/native/attention_launch.h>
#include <kernel/attention/kvcache.cuh>

namespace astrai::attention {

template <>
void launch_attention_kvcache_inst<256, DType::kBFloat16>(AttentionParams& p,
                                                          bool fp8_cache,
                                                          cudaStream_t stream,
                                                          SplitAllocHook alloc) {
    kvcache_detail::launch_kvcache<256, bf16>(p, fp8_cache, stream, alloc);
}

} // namespace astrai::attention
