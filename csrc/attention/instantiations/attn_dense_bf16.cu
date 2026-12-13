/* GQA dense attention instantiations: BF16 (pure CUDA, zero Torch headers). */
#include <api/native/attention_launch.h>
#include <kernel/attention/dense.cuh>

namespace astrai::attention {

#define ASTRAI_DENSE_INST(HDIM)                                                                    \
    template <>                                                                                    \
    void launch_attention_dense_inst<HDIM, DType::kBFloat16>(AttentionParams & p,                  \
                                                             cudaStream_t stream) {                \
        dense_detail::launch_dense<HDIM, bf16>(p, stream);                                         \
    }

ASTRAI_DENSE_INST(32)
ASTRAI_DENSE_INST(64)
ASTRAI_DENSE_INST(128)
ASTRAI_DENSE_INST(256)

#undef ASTRAI_DENSE_INST

} // namespace astrai::attention
