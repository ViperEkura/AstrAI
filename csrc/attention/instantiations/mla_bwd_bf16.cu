/* MLA dense/varlen backward instantiations: BF16 (pure CUDA, zero Torch headers). */
#include <api/native/attention_launch.h>
#include <kernel/attention/mla_bwd.cuh>

namespace astrai::attention {

#define ASTRAI_MLA_BWD_INST(DQK, DVO)                                                              \
    template <>                                                                                    \
    void launch_mla_varlen_bwd_inst<DQK, DVO, DType::kBFloat16>(const MlaVarlenParams& p,          \
                                                                cudaStream_t stream) {             \
        mla_bwd_detail::launch_bwd<DQK, DVO, bf16>(p, stream);                                     \
    }

ASTRAI_MLA_BWD_INST(64, 64)
ASTRAI_MLA_BWD_INST(96, 64)
ASTRAI_MLA_BWD_INST(128, 64)
ASTRAI_MLA_BWD_INST(128, 128)
ASTRAI_MLA_BWD_INST(192, 128)

#undef ASTRAI_MLA_BWD_INST

} // namespace astrai::attention
