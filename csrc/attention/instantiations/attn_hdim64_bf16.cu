/* Attention instantiations: head_dim=64, BF16 (pure CUDA, zero Torch headers). */
#include <launcher/attention.cuh>

namespace astrai::attention {
ASTRAI_ATTENTION_INSTANTIATE(64, DType::kBFloat16, bf16)
} // namespace astrai::attention
