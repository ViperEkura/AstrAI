/* GQA varlen attention instantiations: FP16 (pure CUDA, zero Torch headers). */
#include <api/native/attention_launch.h>
#include <kernel/attention/varlen.cuh>

namespace astrai::attention {

#define ASTRAI_VARLEN_INST(HDIM)                                                                   \
    template <>                                                                                    \
    void launch_attention_varlen_inst<HDIM, DType::kFloat16>(AttentionParams & p,                  \
                                                             cudaStream_t stream) {                \
        varlen_detail::launch_varlen<HDIM, fp16>(p, stream);                                       \
    }

ASTRAI_VARLEN_INST(32)
ASTRAI_VARLEN_INST(64)
ASTRAI_VARLEN_INST(128)
ASTRAI_VARLEN_INST(256)

#undef ASTRAI_VARLEN_INST

} // namespace astrai::attention
