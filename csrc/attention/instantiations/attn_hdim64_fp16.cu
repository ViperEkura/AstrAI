/* Attention instantiations: head_dim=64, FP16 (pure CUDA, zero Torch headers). */
#include <launcher/attention.cuh>

namespace astrai::attention {
ASTRAI_ATTENTION_INSTANTIATE(64, DType::kFloat16, fp16)
} // namespace astrai::attention
