/*
 * Newton-Schulz CUDA launchers:
 *   - Pure RankK triangular SYRK (syrk_kernel) with __nv_bfloat162 addend loads,
 *     coalesced uint4 symmetric mirror epilogue, and C++-cached occupancy-aware tile selection.
 *   - Deterministic vectorized Frobenius normalize (normalize.cuh).
 *   - Single-launch fused persistent small-M recurrence (fused_small_m.cuh).
 */

#include "entry.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

#include <kernel/gemm/epilogue.cuh>
#include <kernel/gemm/mainloop.cuh>
#include <kernel/newton_schulz/fused_small_m.cuh>
#include <kernel/newton_schulz/normalize.cuh>
#include <launcher/kernel_resources.cuh>
#include <policy/gemm/cost.h>
#include <utils/device.cuh>

namespace {

using namespace astrai::gemm;

using SyrkTiles = tuple_cat_t<TileManifest, std::tuple<small_16w_t<Tile_64x64x64_W16x32_S2>>>;

template <typename Tile> std::string tile_name() {
    return std::to_string(Tile::CtaShape::kM) + "x" + std::to_string(Tile::CtaShape::kN) + "x" +
           std::to_string(Tile::CtaShape::kK) + "_W" + std::to_string(Tile::WarpShape::kM) + "x" +
           std::to_string(Tile::WarpShape::kN) + "_S" + std::to_string(Tile::kStages);
}

template <typename Tile, bool ColumnInput>
using SyrkPolicy = GemmPolicy<__nv_bfloat16,
                              __nv_bfloat16,
                              std::conditional_t<!ColumnInput, RowMajor, ColMajor>,
                              std::conditional_t<ColumnInput, RowMajor, ColMajor>,
                              Tile,
                              RowMajor>;

template <typename Tile, bool ColumnInput>
inline constexpr bool kSyrkTileEligible =
    (Tile::CtaShape::kM == Tile::CtaShape::kN) && (!ColumnInput || Tile::CtaShape::kK >= 64);

template <typename Tile, bool ColumnInput>
__global__ void __launch_bounds__(SyrkPolicy<Tile, ColumnInput>::kCtaThreads,
                                  SyrkPolicy<Tile, ColumnInput>::kMinCtas)
    syrk_kernel(GemmParams p,
                const __nv_bfloat16* addend,
                int64_t stride0,
                int64_t stride1,
                float alpha,
                float beta) {
    using P = SyrkPolicy<Tile, ColumnInput>;
    using Loop = GemmCollectiveMainloop<P>;
    using Traits = typename P::Traits;
    static_assert(Traits::kBlockM == Traits::kBlockN, "triangular tiles must be square");

    extern __shared__ __align__(16) char smem[];
    p.a_ptr = static_cast<const __nv_bfloat16*>(p.a_ptr) + blockIdx.z * p.a_batch_stride;
    p.b_ptr = static_cast<const __nv_bfloat16*>(p.b_ptr) + blockIdx.z * p.b_batch_stride;
    p.out_ptr = static_cast<__nv_bfloat16*>(p.out_ptr) + blockIdx.z * p.out_batch_stride;
    if (addend) addend += blockIdx.z * p.out_batch_stride;

    int row = static_cast<int>((sqrtf(8.0f * blockIdx.x + 1.0f) - 1.0f) * 0.5f);
    while (row * (row + 1) / 2 > blockIdx.x) --row;
    while ((row + 1) * (row + 2) / 2 <= blockIdx.x) ++row;
    const int2 block{row, static_cast<int>(blockIdx.x) - row * (row + 1) / 2};

    Loop loop(smem, static_cast<const __nv_bfloat16*>(p.a_ptr),
              static_cast<const __nv_bfloat16*>(p.b_ptr), p.m, p.n, p.k, p.a_ld, p.b_ld,
              threadIdx.x, block);
    typename Loop::AccTensor acc = {};
    loop.prologue();
    loop.accumulate(acc);
    astrai::PipelineSync<Loop::kStages>{}.drain();

    GemmCollectiveEpilogue<P> epilogue(smem, p, block.x, block.y, threadIdx.x);
    auto* output = static_cast<__nv_bfloat16*>(p.out_ptr);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row0 = (warp / Traits::kWarpsN) * Traits::kWarpM + lane / 4;
    const int col0 = (warp % Traits::kWarpsN) * Traits::kWarpN + (lane % 4) * 2;
    const bool add_row_vec = addend && (stride1 == 1) && ((stride0 & 1) == 0) &&
                             ((reinterpret_cast<uintptr_t>(addend) & 3) == 0);
#pragma unroll
    for (int mt = 0; mt < Traits::kMt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < Traits::kNt; ++nt) {
            const int r0 = row0 + mt * 16, c0 = col0 + nt * 8;
            auto& cell = *acc(mt, nt);
            if (add_row_vec) {
                const int64_t gr0 = block.x * Traits::kBlockM + r0;
                const int64_t gc0 = block.y * Traits::kBlockN + c0;
                if (gr0 < p.m && gc0 + 1 < p.n) {
                    const float2 a0 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(addend + gr0 * stride0 + gc0));
                    cell[0] = fmaf(beta, a0.x, alpha * cell[0]);
                    cell[1] = fmaf(beta, a0.y, alpha * cell[1]);
                } else {
                    cell[0] *= alpha;
                    cell[1] *= alpha;
                }
                if (gr0 + 8 < p.m && gc0 + 1 < p.n) {
                    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                        addend + (gr0 + 8) * stride0 + gc0));
                    cell[2] = fmaf(beta, a1.x, alpha * cell[2]);
                    cell[3] = fmaf(beta, a1.y, alpha * cell[3]);
                } else {
                    cell[2] *= alpha;
                    cell[3] *= alpha;
                }
                continue;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = r0 + (e / 2) * 8, c = c0 + e % 2;
                const int64_t gr = block.x * Traits::kBlockM + r;
                const int64_t gc = block.y * Traits::kBlockN + c;
                float value = alpha * cell[e];
                if (addend && gr < p.m && gc < p.n) {
                    value = fmaf(beta, __bfloat162float(addend[gr * stride0 + gc * stride1]),
                                 value);
                }
                cell[e] = value;
            }
        }
    }

    epilogue.stage(acc);
    __syncthreads();
    constexpr int dim = Traits::kBlockM;
    const bool full_u4 = (block.x * dim + dim <= p.m) && (block.y * dim + dim <= p.n) &&
                         (p.out_ld % 8 == 0) && ((reinterpret_cast<uintptr_t>(output) & 15) == 0);
    if (full_u4) {
        constexpr int chunks = dim / 8;
        if (block.x == block.y) {
            for (int index = threadIdx.x; index < dim * dim; index += blockDim.x) {
                const int r = index / dim, c = index % dim;
                if (r < c) *epilogue.out_elem(r, c) = *epilogue.out_elem(c, r);
            }
            __syncthreads();
            for (int ch = threadIdx.x; ch < dim * chunks; ch += blockDim.x) {
                const int r = ch / chunks, c = ch % chunks;
                const int gr = block.x * dim + r, gc = block.y * dim + c * 8;
                *reinterpret_cast<uint4*>(output + static_cast<int64_t>(gr) * p.out_ld + gc) =
                    *reinterpret_cast<const uint4*>(epilogue.out_chunk(r, c));
            }
        } else {
            for (int ch = threadIdx.x; ch < dim * chunks; ch += blockDim.x) {
                const int r = ch / chunks, c = ch % chunks;
                const int gr = block.x * dim + r, gc = block.y * dim + c * 8;
                *reinterpret_cast<uint4*>(output + static_cast<int64_t>(gr) * p.out_ld + gc) =
                    *reinterpret_cast<const uint4*>(epilogue.out_chunk(r, c));
            }
            for (int ch = threadIdx.x; ch < dim * chunks; ch += blockDim.x) {
                const int r = ch / chunks, c = ch % chunks;
                const int gr = block.y * dim + r, gc = block.x * dim + c * 8;
                __nv_bfloat16 tr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) tr[j] = *epilogue.out_elem(c * 8 + j, r);
                *reinterpret_cast<uint4*>(output + static_cast<int64_t>(gr) * p.out_ld + gc) =
                    *reinterpret_cast<const uint4*>(tr);
            }
        }
    } else {
        for (int index = threadIdx.x; index < dim * dim; index += blockDim.x) {
            int r = index / dim, c = index % dim;
            const int gr = block.x * dim + r, gc = block.y * dim + c;
            if (gr >= p.m || gc >= p.n) continue;
            if (block.x == block.y && r < c) {
                const int tmp = r;
                r = c;
                c = tmp;
            }
            output[static_cast<int64_t>(gr) * p.out_ld + gc] = *epilogue.out_elem(r, c);
        }
        if (block.x != block.y) {
            for (int index = threadIdx.x; index < dim * dim; index += blockDim.x) {
                const int r = index / dim, c = index % dim;
                const int gr = block.y * dim + r, gc = block.x * dim + c;
                if (gr < p.m && gc < p.n)
                    output[static_cast<int64_t>(gr) * p.out_ld + gc] = *epilogue.out_elem(c, r);
            }
        }
    }
}

template <auto KernelFn> void ensure_max_smem(size_t smem_bytes) {
    if (smem_bytes <= 48 * 1024) return;
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 64) {
        static std::atomic<size_t> configured[64]{};
        const size_t prev = configured[dev].load(std::memory_order_relaxed);
        if (prev >= smem_bytes) return;
        C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(KernelFn),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem_bytes)));
        configured[dev].store(smem_bytes, std::memory_order_relaxed);
    } else {
        C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(KernelFn),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem_bytes)));
    }
}

template <typename Tile, bool ColumnInput>
void launch_syrk_tile(GemmParams p,
                      const __nv_bfloat16* addend,
                      int64_t stride0,
                      int64_t stride1,
                      float alpha,
                      float beta,
                      cudaStream_t stream) {
    using P = SyrkPolicy<Tile, ColumnInput>;
    using T = typename P::Traits;
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(P::kSmemBytes <= props->sharedMemPerBlockOptin,
                "tile exceeds device shared memory limit");
    ensure_max_smem<&syrk_kernel<Tile, ColumnInput>>(P::kSmemBytes);
    const int tiles = (p.m + T::kBlockM - 1) / T::kBlockM;
    const dim3 grid(tiles * (tiles + 1) / 2, 1, p.batch);
    TORCH_CHECK(grid.x <= props->maxGridSize[0], "tile exceeds device grid limit");
    syrk_kernel<Tile, ColumnInput>
        <<<grid, P::kCtaThreads, P::kSmemBytes, stream>>>(p, addend, stride0, stride1, alpha, beta);
}

struct TileCacheKey {
    int device;
    int m;
    int k;
    int batch;
    bool col_in;
    bool has_addend;
    bool operator==(const TileCacheKey& o) const = default;
};

struct TileCacheHash {
    size_t operator()(const TileCacheKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.device);
        h = h * 1315423911u ^ static_cast<size_t>(k.m);
        h = h * 1315423911u ^ static_cast<size_t>(k.k);
        h = h * 1315423911u ^ static_cast<size_t>(k.batch);
        h = h * 1315423911u ^ (static_cast<size_t>(k.col_in) << 1 | static_cast<size_t>(k.has_addend));
        return h;
    }
};

template <bool ColumnInput>
std::string pick_best_syrk_tile(const PlanQuery& q, bool has_addend) {
    std::string best;
    double best_score = std::numeric_limits<double>::infinity();
    int best_resident = -1;
    double best_k_steps = std::numeric_limits<double>::infinity();
    const size_t max_smem = at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin;

    auto eval_tile = [&]<typename Tile>(Tile) {
        if constexpr (kSyrkTileEligible<Tile, ColumnInput> &&
                      std::is_same_v<Tile, warp_widened_t<__nv_bfloat16, __nv_bfloat16, Tile>>) {
            using P = SyrkPolicy<Tile, ColumnInput>;
            if (P::kSmemBytes > max_smem) return;
            const auto res = kernel_resources<syrk_kernel<Tile, ColumnInput>, P>(q);
            if (res.resident <= 0) return;
            const GemmRecipe r{(int)tile_class<Tile>(), Tile::kStages,      Tile::kTile,
                               Tile::CtaShape::kM,      Tile::CtaShape::kN, Tile::WarpShape::kM,
                               Tile::WarpShape::kN,     P::kCtaThreads,     P::kSmemBytes};
            const double mt = std::ceil((double)q.m / r.bm);
            const double grid = mt * (mt + 1) / 2;
            const double blocks = q.batch * grid;
            double cells = (double)q.m * q.n;
            if (has_addend) {
                const double tail = q.m - (mt - 1) * r.bm;
                const double diag = (mt - 1) * r.bm * r.bm + tail * tail;
                cells += ((double)q.m * q.n + diag) / 2;
            }
            const double epilogue_bytes = (double)q.out_elem_bytes * cells / grid;
            const double geom =
                recipe_cost(CostModel::kGeometry, r, q, res.resident, blocks, epilogue_bytes).work;
            if (!std::isfinite(geom)) return;
            const double k_steps = std::ceil((double)q.k / r.k_tile);
            const double resident = std::min((double)res.resident, std::ceil(blocks / q.dev.sms));
            const double waves = std::ceil(blocks / (q.dev.sms * resident));
            const double load_bytes = k_steps * r.k_tile * (r.bm * q.ba + r.bn * q.bb);
            const double local_bytes = 2.0 * res.local_bytes * r.threads;
            const double wave_cost = 1.0 + 0.35 * (resident - 1.0);
            const double score = waves * wave_cost * (load_bytes + epilogue_bytes + local_bytes);
            if (!std::isfinite(score)) return;
            const bool better =
                (score < best_score) ||
                (score == best_score && (res.resident > best_resident ||
                                         (res.resident == best_resident && k_steps < best_k_steps)));
            if (better) {
                best = tile_name<Tile>();
                best_score = score;
                best_resident = res.resident;
                best_k_steps = k_steps;
            }
        }
    };
    std::apply([&](auto... tiles) { (eval_tile(tiles), ...); }, SyrkTiles{});
    return best;
}

template <typename SrcT> int query_fused_small_m_max_ctas() {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 64) {
        static std::atomic<int> cached[64]{};
        const int prev = cached[dev].load(std::memory_order_relaxed);
        if (prev > 0) return prev;
        int per_sm = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, astrai::newton_schulz::detail::ns_fused_small_m_kernel<64, 64, SrcT>, 128, 0));
        const int total = per_sm * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        cached[dev].store(total, std::memory_order_relaxed);
        return total;
    }
    int per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, astrai::newton_schulz::detail::ns_fused_small_m_kernel<64, 64, SrcT>, 128, 0));
    return per_sm * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
}

} // namespace

namespace astrai::newton_schulz {

std::string select_syrk_tile(int m, int k, int batch, bool col_in, bool has_addend, int device) {
    static std::mutex mu;
    static std::unordered_map<TileCacheKey, std::string, TileCacheHash> cache;
    const TileCacheKey key{device, m, k, batch, col_in, has_addend};
    {
        std::lock_guard<std::mutex> lock(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }
    const c10::cuda::CUDAGuard guard(device);
    const auto dev = astrai::device_facts();
    std::string chosen;
    if (dev.cc >= 80) {
        PlanQuery q{};
        q.m = m;
        q.n = m;
        q.k = k;
        q.batch = batch;
        q.dev = dev;
        q.tma = false;
        q.crosswise = col_in ? 2 : 0;
        chosen = col_in ? pick_best_syrk_tile<true>(q, has_addend)
                        : pick_best_syrk_tile<false>(q, has_addend);
    }
    std::lock_guard<std::mutex> lock(mu);
    if (cache.size() >= 256) cache.clear();
    cache.emplace(key, chosen);
    return chosen;
}

void launch_syrk(gemm::GemmParams p,
                 const void* addend,
                 int64_t stride0,
                 int64_t stride1,
                 float alpha,
                 float beta,
                 const std::string& tile,
                 bool col_in,
                 cudaStream_t stream) {
    const auto* data = static_cast<const __nv_bfloat16*>(addend);
    auto dispatch = [&]<bool ColIn>() {
        return std::apply(
            [&](auto... tiles) {
                auto try_tile = [&]<typename Tile>(Tile) {
                    if constexpr (kSyrkTileEligible<Tile, ColIn>) {
                        if (tile == tile_name<Tile>()) {
                            launch_syrk_tile<Tile, ColIn>(p, data, stride0, stride1, alpha, beta,
                                                          stream);
                            return true;
                        }
                    }
                    return false;
                };
                return (... || try_tile(tiles));
            },
            SyrkTiles{});
    };
    const bool found = col_in ? dispatch.template operator()<true>()
                              : dispatch.template operator()<false>();
    TORCH_CHECK(found, "unknown SYRK tile: ", tile);
}

void launch_ns_normalize(const void* src,
                         void* dst,
                         float* partial,
                         int num_partial_blocks,
                         int batch,
                         int64_t elems_per_batch,
                         float eps,
                         bool src_is_fp32,
                         cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int64_t vec_blocks = (elems_per_batch + kThreads * 8 - 1) / (kThreads * 8);
    const int scale_blocks = static_cast<int>(std::clamp<int64_t>(vec_blocks, 1, 1024));
    const dim3 sum_grid(num_partial_blocks, batch);
    const dim3 scale_grid(scale_blocks, batch);
    auto* d_bf16 = static_cast<__nv_bfloat16*>(dst);
    if (src_is_fp32) {
        const auto* s_f32 = static_cast<const float*>(src);
        detail::ns_sumsq_kernel<float>
            <<<sum_grid, kThreads, 0, stream>>>(s_f32, partial, elems_per_batch);
        detail::ns_scale_kernel<float><<<scale_grid, kThreads, 0, stream>>>(
            s_f32, d_bf16, partial, num_partial_blocks, elems_per_batch, eps);
    } else {
        const auto* s_bf16 = static_cast<const __nv_bfloat16*>(src);
        detail::ns_sumsq_kernel<__nv_bfloat16>
            <<<sum_grid, kThreads, 0, stream>>>(s_bf16, partial, elems_per_batch);
        detail::ns_scale_kernel<__nv_bfloat16><<<scale_grid, kThreads, 0, stream>>>(
            s_bf16, d_bf16, partial, num_partial_blocks, elems_per_batch, eps);
    }
}

void launch_ns_fused_small_m(const void* src,
                             void* x_bf16,
                             void* work,
                             void* spare,
                             void* gram,
                             void* poly,
                             float* tri_part,
                             int* sync,
                             int batch,
                             int m,
                             int n,
                             int steps,
                             int sk1,
                             float norm_eps,
                             float a,
                             float b,
                             float c,
                             int ctas_per_batch,
                             bool src_is_fp32,
                             cudaStream_t stream) {
    const dim3 grid(ctas_per_batch, batch);
    auto* xb = static_cast<__nv_bfloat16*>(x_bf16);
    auto* wb = static_cast<__nv_bfloat16*>(work);
    auto* sb = static_cast<__nv_bfloat16*>(spare);
    auto* gb = static_cast<__nv_bfloat16*>(gram);
    auto* pb = static_cast<__nv_bfloat16*>(poly);
    if (src_is_fp32) {
        detail::ns_fused_small_m_kernel<64, 64, float><<<grid, 128, 0, stream>>>(
            static_cast<const float*>(src), xb, wb, sb, gb, pb, tri_part, sync, m, n, steps, sk1,
            norm_eps, a, b, c);
    } else {
        detail::ns_fused_small_m_kernel<64, 64, __nv_bfloat16><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), xb, wb, sb, gb, pb, tri_part, sync, m, n, steps,
            sk1, norm_eps, a, b, c);
    }
}

int ns_device_sms() { return at::cuda::getCurrentDeviceProperties()->multiProcessorCount; }

int ns_fused_small_m_max_concurrent_ctas(bool src_is_fp32) {
    return src_is_fp32 ? query_fused_small_m_max_ctas<float>()
                       : query_fused_small_m_max_ctas<__nv_bfloat16>();
}

} // namespace astrai::newton_schulz
