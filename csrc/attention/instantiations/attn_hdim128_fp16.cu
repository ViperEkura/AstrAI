/* Attention instantiations: head_dim=128, FP16 (pure CUDA, zero Torch headers). */
#include <launcher/attention.cuh>

namespace astrai::attention {
ASTRAI_ATTENTION_INSTANTIATE(128, DType::kFloat16, fp16)
} // namespace astrai::attention
