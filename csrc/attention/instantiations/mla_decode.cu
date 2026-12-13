/* MLA dense paged decode instantiations (pure CUDA, zero Torch headers). */
#include <api/native/attention_launch.h>
#include <kernel/attention/mla_decode.cuh>

namespace astrai::attention {

template <>
void launch_mla_kvcache_inst<DType::kBFloat16>(MlaDecodeParams& p,
                                               cudaStream_t stream,
                                               SplitAllocHook alloc) {
    mla_decode_detail::dispatch_kvcache<bf16>(p, stream, alloc);
}

template <>
void launch_mla_kvcache_inst<DType::kFloat16>(MlaDecodeParams& p,
                                              cudaStream_t stream,
                                              SplitAllocHook alloc) {
    mla_decode_detail::dispatch_kvcache<fp16>(p, stream, alloc);
}

} // namespace astrai::attention
