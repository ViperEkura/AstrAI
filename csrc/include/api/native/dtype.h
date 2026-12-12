#pragma once
/* Pure-CUDA / host-C++ element dtype tags with zero Torch dependency. */

namespace astrai {

enum class DType : int {
    kFloat32 = 0,
    kFloat16 = 1,
    kBFloat16 = 2,
    kFloat8E4M3 = 3,
    kFloat8E5M2 = 4,
    kInt8 = 5,
};

} // namespace astrai
