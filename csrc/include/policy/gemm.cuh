#pragma once
/* One GEMM kernel policy composed from compute traits and a tile recipe. */
#include <policy/gemm/manifest.h>
#include <policy/gemm/traits.cuh>

namespace astrai {
namespace gemm {

struct GemmPolicyOptions {
    using Schedule = MmaSync;
    static constexpr bool kUseTma = false;
    static constexpr bool kUseMx = false;
};

template <typename Schedule_, bool UseTma_> struct PlannedGemmOptions : GemmPolicyOptions {
    using Schedule = Schedule_;
    static constexpr bool kUseTma = UseTma_;
    static constexpr bool kUseMx = Schedule_::kMx;
};

template <typename ElemA_,
          typename ElemB_,
          typename LayoutA_,
          typename LayoutB_,
          typename Tile_,
          typename LayoutOut_ = RowMajor,
          typename OutT_ = __nv_bfloat16,
          typename Options_ = GemmPolicyOptions>
struct GemmPolicy {
    using Schedule = typename Options_::Schedule;
    using Tile = Tile_;
    using Traits = GemmTraits<ElemA_,
                              ElemB_,
                              typename Tile_::CtaShape,
                              typename Tile_::WarpShape,
                              Tile_::kStages,
                              Options_::kUseMx>;
    using LayoutTagA = LayoutA_;
    using LayoutTagB = LayoutB_;
    using LayoutTagOut = LayoutOut_;
    using OutT = OutT_;
    static constexpr bool kUseTma = Options_::kUseTma;
    static_assert(!Options_::kUseTma || (sizeof(ElemA_) <= 2 && sizeof(ElemB_) <= 2),
                  "TMA staging covers the 1-/2-byte congruous dtypes");
    using Smem = GemmSmem<Traits, LayoutA_, LayoutB_>;
    // Flattened for __launch_bounds__, which takes no dependent type names.
    static constexpr int kCtaThreads = Traits::kCtaThreads;
    static constexpr int kMinCtas = Smem::kMinCtas;
    static constexpr int kSmemBytes =
        Options_::kUseTma ? tma_smem_bytes(Smem::kBytes, Tile_::kStages) : Smem::kBytes;
};

} // namespace gemm
} // namespace astrai
