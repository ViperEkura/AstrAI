#pragma once
/* Typed CUDA launch and TMA descriptor setup. */
#include <cstdio>
#include <type_traits>

#include <kernel/gemm/kernel.cuh>
#include <policy/gemm/config.h>
#include <utils/device.cuh>
#include <utils/launch.cuh>

namespace astrai {
namespace gemm {

/*
 * Launchers — pure CUDA, usable from the binding and the C tests. The
 * runtime knobs live in GemmConfig (policy/gemm/config.h), owned at runtime by
 * astrai.extension.policy.gemm.plan.
 */

// Grid for one Policy's tile: N x M blocks, batch on z.
template <typename Traits> dim3 gemm_grid(const GemmParams& p) {
    return dim3(p.n / Traits::kBlockN + (p.n % Traits::kBlockN != 0),
                p.m / Traits::kBlockM + (p.m % Traits::kBlockM != 0), p.batch * p.split_k);
}

// One plan-log line per launch (" mx" marks the block_scale cell).
inline void log_gemm_plan(const GemmParams& p,
                          const dim3& grid,
                          int bm,
                          int bn,
                          int k_stages,
                          int smem,
                          bool tma,
                          bool mx = false) {
    if (!gemm_plan_log_enabled()) return;
    std::fprintf(stderr,
                 "[gemm-plan] %lldx%lldx%lld b=%d -> tile %dx%d s%d%s%s "
                 "grid %dx%dx%d raster %d smem %d\n",
                 (long long)p.m, (long long)p.n, (long long)p.k, p.batch, bm, bn, k_stages,
                 tma ? " tma" : "", mx ? " mx" : "", grid.x, grid.y, grid.z, p.raster, smem);
}

/*
 * Launch with the smem budget: >48KB opt-ins once per instantiation via
 * cudaFuncSetAttribute. Templated on the kernel VALUE (auto NTTP) so
 * same-signature kernels never share the armed flag; a failed opt-in arms
 * nothing and the launch fails loudly.
 */
template <auto Kernel, typename... Args>
void launch_with_smem(int smem_bytes, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    if (smem_bytes > 48 * 1024) {
        static bool armed = false; // per instantiation
        if (!armed) {
            const cudaError_t err = cudaFuncSetAttribute(
                Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            armed = (err == cudaSuccess);
        }
    }
    Kernel<<<grid, block, smem_bytes, stream>>>(args...);
    ASTRAI_LAUNCH_CHECK();
}

template <typename Policy> void launch_policy(GemmParams p, cudaStream_t stream) {
    using Traits = typename Policy::Traits;
    dim3 grid = gemm_grid<Traits>(p);
    log_gemm_plan(p, grid, Traits::kBlockM, Traits::kBlockN, Traits::kStages, Policy::kSmemBytes,
                  /*tma=*/false, Traits::kMxCell);
    if constexpr (Traits::kMxCell) {
        if (p.a_mx_scale != nullptr && p.b_mx_scale != nullptr) {
            launch_with_smem<gemm_kernel<Policy, true>>(Policy::kSmemBytes, grid,
                                                        dim3(Traits::kCtaThreads), stream, p);
            return;
        }
    }
    launch_with_smem<gemm_kernel<Policy, false>>(Policy::kSmemBytes, grid,
                                                 dim3(Traits::kCtaThreads), stream, p);
}

/*
 * TMA staging (sm_90+): descriptor build + the TMA twin of launch_policy;
 * descriptors are cached exact-match (tma.cuh), the encode is paid once.
 */

/*
 * Output-reclaim feasibility: a fat output (fp32) can outgrow the ring the
 * planner priced — the wide CTA's 128x256 of fp32 is 131072B against the
 * 73728B a 1-byte pair leaves. Exactly the launch twins' reclaim
 * static_assert, so a new CTA class cannot drift from it.
 */
template <typename Tile, typename ElemA, typename ElemB, typename OutT>
constexpr bool reclaim_fits() {
    return Tile::CtaShape::kM * Tile::CtaShape::kN * sizeof(OutT) <=
           ring_smem_bytes(Tile::CtaShape::kM, Tile::CtaShape::kN, Tile::CtaShape::kK,
                           Tile::kStages, (int)sizeof(ElemA), (int)sizeof(ElemB));
}

/*
 * Both operand descriptors for one TMA Policy. Dim/stride in bytes along
 * the contract dim; batch is a third dim only when it strides. Swizzle mode,
 * box extents and byte scaling derive from the staging layout (tma_spec in
 * memory/tma.cuh) — the same instances the fragment readers consume.
 */
template <typename Policy>
bool tma_maps_for(const GemmParams& p, CUtensorMap* ma, CUtensorMap* mb) {
    using Operands = GemmOperands<Policy>;
    const auto a = astrai::tma_map_cache().lookup(
        astrai::tma_spec<typename Operands::A::Elem, typename Operands::A::Canonical,
                         Operands::A::kRows>(p.a_ptr, p.m, p.k, p.a_ld, p.batch, p.a_batch_stride));
    if (!a) return false;
    *ma = *a;
    const auto b = astrai::tma_map_cache().lookup(
        astrai::tma_spec<typename Operands::B::Elem, typename Operands::B::Canonical,
                         Operands::B::kRows>(p.b_ptr, p.n, p.k, p.b_ld, p.batch, p.b_batch_stride));
    if (!b) return false;
    *mb = *b;
    return true;
}

/* Keep the broadcast and strided-batch kernel variants in one routing ladder. */
template <typename F> decltype(auto) with_tma_ranks(bool rank3a, bool rank3b, F&& fn) {
    if (rank3a) {
        if (rank3b) return fn(std::true_type{}, std::true_type{});
        return fn(std::true_type{}, std::false_type{});
    }
    if (rank3b) return fn(std::false_type{}, std::true_type{});
    return fn(std::false_type{}, std::false_type{});
}

/*
 * TMA launch for one Policy; false (nothing launched) on an undescribable
 * operand (misaligned base/ld) so the caller falls back to cp.async.
 */
template <typename Policy>
bool launch_policy_tma(const GemmParams& p, cudaStream_t stream, int smem_max = -1) {
    if (smem_max < 0) smem_max = device_facts().smem_max;
    using Traits = typename Policy::Traits;
    /*
     * The planner prices rings only; TMA's pad + barriers can tip past
     * the opt-in ceiling on the fattest pair — fall back, not fail.
     */
    if (Policy::kSmemBytes > smem_max) return false;
    CUtensorMap ma{}, mb{};
    if (!tma_maps_for<Policy>(p, &ma, &mb)) return false;
    dim3 grid = gemm_grid<Traits>(p);
    log_gemm_plan(p, grid, Traits::kBlockM, Traits::kBlockN, Traits::kStages, Policy::kSmemBytes,
                  /*tma=*/true, Traits::kMxCell);
    /*
     * Rank bits pick the instantiation: strided batch rides the 3D
     * emitters, broadcast keeps the shared 2D map; the per-stage pick
     * compiles away.
     */
    auto launch_rank = [&](auto rank3a, auto rank3b) {
        if constexpr (Traits::kMxCell) {
            if (p.a_mx_scale != nullptr && p.b_mx_scale != nullptr) {
                launch_with_smem<gemm_kernel_tma<Policy, decltype(rank3a)::value,
                                                 decltype(rank3b)::value, true>>(
                    Policy::kSmemBytes, grid, dim3(Traits::kCtaThreads), stream, p,
                    TmaMapParam::from(ma), TmaMapParam::from(mb));
                return;
            }
        }
        launch_with_smem<
            gemm_kernel_tma<Policy, decltype(rank3a)::value, decltype(rank3b)::value, false>>(
            Policy::kSmemBytes, grid, dim3(Traits::kCtaThreads), stream, p, TmaMapParam::from(ma),
            TmaMapParam::from(mb));
    };
    with_tma_ranks(p.batch > 1 && p.a_batch_stride > 0, p.batch > 1 && p.b_batch_stride > 0,
                   launch_rank);
    return true;
}

template <typename OutT = __nv_bfloat16>
inline void launch_split_k_reduce(const GemmParams& p, cudaStream_t stream) {
    const int64_t mn = int64_t(p.m) * p.n;
    const int64_t vec_mn = (mn + 3) / 4;
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned>((vec_mn + kThreads - 1) / kThreads),
                    static_cast<unsigned>(p.batch));
    split_k_reduce_kernel<OutT><<<grid, kThreads, 0, stream>>>(
        p.split_k_buf, reinterpret_cast<const __nv_bfloat16*>(p.bias_ptr),
        reinterpret_cast<OutT*>(p.out_ptr), p.split_k, mn, p.n);
    ASTRAI_LAUNCH_CHECK();
}

} // namespace gemm
} // namespace astrai
