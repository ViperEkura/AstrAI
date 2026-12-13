/* Pure-CUDA paged KV cache append kernel launcher (zero Torch headers). */
#include <api/native/attention_launch.h>
#include <kernel/attention/kvcache.cuh>

namespace astrai::attention {

void launch_append_kv_op(AttentionParams& p, DType dtype, bool fp8_cache, cudaStream_t stream) {
    kvcache_detail::launch_append_kv(p, dtype, fp8_cache, stream);
}

} // namespace astrai::attention
