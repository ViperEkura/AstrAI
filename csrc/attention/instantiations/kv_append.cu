/* Pure-CUDA paged KV cache append kernel launcher (zero Torch headers). */
#include <api/native/attention_launch.h>
#include <datatype/element.cuh>
#include <kernel/attention/kernel.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {

void launch_append_kv_op(AttentionParams& p, DType dtype, bool fp8_cache, cudaStream_t stream) {
    const dim3 append_grid(p.q_len, p.cu_seqlens_q ? 1 : p.batch);
    if (fp8_cache) {
        if (dtype == DType::kBFloat16)
            append_kv<bf16, true><<<append_grid, 128, 0, stream>>>(p);
        else
            append_kv<fp16, true><<<append_grid, 128, 0, stream>>>(p);
    } else {
        if (dtype == DType::kBFloat16)
            append_kv<bf16, false><<<append_grid, 128, 0, stream>>>(p);
        else
            append_kv<fp16, false><<<append_grid, 128, 0, stream>>>(p);
    }
    ASTRAI_LAUNCH_CHECK();
}

} // namespace astrai::attention
