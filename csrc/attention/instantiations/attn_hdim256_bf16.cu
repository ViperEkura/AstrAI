/* Attention instantiations: head_dim=256, BF16 (pure CUDA, zero Torch headers). */
#include <launcher/attention.cuh>

namespace astrai::attention {
ASTRAI_ATTENTION_INSTANTIATE(256, DType::kBFloat16, bf16)
} // namespace astrai::attention
