/* Attention instantiations: head_dim=32, FP16 (pure CUDA, zero Torch headers). */
#include <launcher/attention.cuh>

namespace astrai::attention {
ASTRAI_ATTENTION_INSTANTIATE(32, DType::kFloat16, fp16)
} // namespace astrai::attention
