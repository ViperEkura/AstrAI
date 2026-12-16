/* MLA dense/varlen prefill forward instantiations: BF16 (pure CUDA, zero Torch headers). */
#include <api/native/attention_launch.h>
#include <kernel/attention/mla_prefill.cuh>

namespace astrai::attention {

#define ASTRAI_MLA_FWD_INST(DQK, DVO)                                                              \
    template <>                                                                                    \
    void launch_mla_varlen_fwd_inst<DQK, DVO, DType::kBFloat16>(const MlaVarlenParams& p,          \
                                                                cudaStream_t stream) {             \
        mla_prefill_detail::launch_fwd<DQK, DVO, bf16>(p, stream);                                 \
    }

ASTRAI_MLA_FWD_INST(64, 64)
ASTRAI_MLA_FWD_INST(96, 64)
ASTRAI_MLA_FWD_INST(128, 64)
ASTRAI_MLA_FWD_INST(128, 128)
ASTRAI_MLA_FWD_INST(192, 128)

#undef ASTRAI_MLA_FWD_INST

} // namespace astrai::attention
