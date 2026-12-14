#include "entry.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <kernel/gemm/epilogue.cuh>
#include <kernel/gemm/mainloop.cuh>
#include <kernel/gemm/scheduler.cuh>
#include <kernel/newton_schulz/fused_ns.cuh>
#include <launcher/kernel_resources.cuh>
#include <policy/gemm/cost.h>
#include <utils/device.cuh>

namespace {

using namespace astrai::gemm;

using NarrowSymmTile = GemmTileConfig<Shape<32, 32, 32>, Shape<16, 16>, 2>;
using Tiles =
    tuple_cat_t<TileManifest, std::tuple<small_16w_t<Tile_64x64x64_W16x32_S2>, NarrowSymmTile>>;

template <typename Tile> std::string tile_name() {
    return std::to_string(Tile::CtaShape::kM) + "x" + std::to_string(Tile::CtaShape::kN) + "x" +
           std::to_string(Tile::CtaShape::kK) + "_W" + std::to_string(Tile::WarpShape::kM) + "x" +
           std::to_string(Tile::WarpShape::kN) + "_S" + std::to_string(Tile::kStages);
}

template <typename Tile, bool RankK, bool ColumnInput = false, bool ColumnOutput = false>
using Policy = GemmPolicy<__nv_bfloat16,
                          __nv_bfloat16,
                          std::conditional_t<RankK != ColumnInput, RowMajor, ColMajor>,
                          std::conditional_t<RankK && ColumnInput, RowMajor, ColMajor>,
                          Tile,
                          std::conditional_t<RankK || ColumnOutput, RowMajor, ColMajor>>;

template <typename Tile, bool RankK, bool ColumnInput>
inline constexpr bool kTileEligible =
    (!RankK || (!std::is_same_v<Tile, NarrowSymmTile> && Tile::CtaShape::kM == Tile::CtaShape::kN &&
                (!ColumnInput || Tile::CtaShape::kK >= 64)));

template <typename Tile, bool RankK, bool ColumnInput, bool ColumnOutput>
__global__ void __launch_bounds__(Policy<Tile, RankK, ColumnInput, ColumnOutput>::kCtaThreads,
                                  Policy<Tile, RankK, ColumnInput, ColumnOutput>::kMinCtas)
    symmetric_kernel(GemmParams p,
                     const __nv_bfloat16* addend,
                     int64_t stride0,
                     int64_t stride1,
                     float alpha,
                     float beta) {
    using P = Policy<Tile, RankK, ColumnInput, ColumnOutput>;
    using Loop = GemmCollectiveMainloop<P>;
    using Traits = typename P::Traits;
    extern __shared__ __align__(16) char smem[];
    p.a_ptr = static_cast<const __nv_bfloat16*>(p.a_ptr) + blockIdx.z * p.a_batch_stride;
    p.b_ptr = static_cast<const __nv_bfloat16*>(p.b_ptr) + blockIdx.z * p.b_batch_stride;
    p.out_ptr = static_cast<__nv_bfloat16*>(p.out_ptr) + blockIdx.z * p.out_batch_stride;
    if (addend) addend += blockIdx.z * p.out_batch_stride;

    int2 block;
    if constexpr (RankK) {
        int row = static_cast<int>((sqrtf(8.0f * blockIdx.x + 1.0f) - 1.0f) * 0.5f);
        while (row * (row + 1) / 2 > blockIdx.x)
            --row;
        while ((row + 1) * (row + 2) / 2 <= blockIdx.x)
            ++row;
        block = int2{row, static_cast<int>(blockIdx.x) - row * (row + 1) / 2};
    } else {
        block = GemmTileScheduler::tile(blockIdx, gridDim, p.raster);
    }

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
    const bool add_row_vec = RankK && addend && (stride1 == 1) && ((stride0 & 1) == 0) &&
                             ((reinterpret_cast<uintptr_t>(addend) & 3) == 0);
#pragma unroll
    for (int mt = 0; mt < Traits::kMt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < Traits::kNt; ++nt) {
            const int r0 = row0 + mt * 16, c0 = col0 + nt * 8;
            auto& cell = *acc(mt, nt);
            if constexpr (RankK) {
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
                        const float2 a1 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(
                                addend + (gr0 + 8) * stride0 + gc0));
                        cell[2] = fmaf(beta, a1.x, alpha * cell[2]);
                        cell[3] = fmaf(beta, a1.y, alpha * cell[3]);
                    } else {
                        cell[2] *= alpha;
                        cell[3] *= alpha;
                    }
                    continue;
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = r0 + (e / 2) * 8, c = c0 + e % 2;
                const int64_t gr = block.x * Traits::kBlockM + r;
                const int64_t gc = block.y * Traits::kBlockN + c;
                float value = alpha * cell[e];
                if (addend && gr < p.m && gc < p.n) {
                    const int64_t off =
                        RankK ? (gr * stride0 + gc * stride1) : (gc * stride0 + gr * stride1);
                    value = fmaf(beta, __bfloat162float(addend[off]), value);
                }
                if constexpr (!RankK) {
                    if constexpr (GemmCollectiveEpilogue<P>::t_out)
                        *epilogue.out_elem(c, r) = __float2bfloat16_rn(value);
                    else
                        *epilogue.out_elem(r, c) = __float2bfloat16_rn(value);
                } else {
                    cell[e] = value;
                }
            }
        }
    }

    if constexpr (!RankK) {
        __syncthreads();
        epilogue.store(output);
    } else {
        static_assert(Traits::kBlockM == Traits::kBlockN, "triangular tiles must be square");
        epilogue.stage(acc);
        __syncthreads();
        constexpr int dim = Traits::kBlockM;
        const bool full_u4 = (block.x * dim + dim <= p.m) && (block.y * dim + dim <= p.n) &&
                             (p.out_ld % 8 == 0) &&
                             ((reinterpret_cast<uintptr_t>(output) & 15) == 0);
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

template <typename Fn> auto with_layout_flags(bool rank_k, bool col_in, bool col_out, Fn&& fn) {
    if (rank_k) {
        return col_in ? fn.template operator()<true, true, false>()
                      : fn.template operator()<true, false, false>();
    }
    if (col_in) {
        return col_out ? fn.template operator()<false, true, true>()
                       : fn.template operator()<false, true, false>();
    }
    return col_out ? fn.template operator()<false, false, true>()
                   : fn.template operator()<false, false, false>();
}

template <typename Tile, bool RankK, bool ColumnInput, bool ColumnOutput>
void launch_tile(GemmParams p,
                 const __nv_bfloat16* addend,
                 int64_t stride0,
                 int64_t stride1,
                 float alpha,
                 float beta,
                 cudaStream_t stream) {
    using P = Policy<Tile, RankK, ColumnInput, ColumnOutput>;
    using T = typename P::Traits;
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(P::kSmemBytes <= props->sharedMemPerBlockOptin,
                "tile exceeds device shared memory limit");
    ensure_max_smem<&symmetric_kernel<Tile, RankK, ColumnInput, ColumnOutput>>(P::kSmemBytes);
    dim3 grid;
    if constexpr (RankK) {
        const int tiles = (p.m + T::kBlockM - 1) / T::kBlockM;
        grid = dim3(tiles * (tiles + 1) / 2, 1, p.batch);
    } else {
        grid =
            dim3((p.n + T::kBlockN - 1) / T::kBlockN, (p.m + T::kBlockM - 1) / T::kBlockM, p.batch);
    }
    TORCH_CHECK(grid.x <= props->maxGridSize[0] && grid.y <= props->maxGridSize[1],
                "tile exceeds device grid limit");
    symmetric_kernel<Tile, RankK, ColumnInput, ColumnOutput>
        <<<grid, P::kCtaThreads, P::kSmemBytes, stream>>>(p, addend, stride0, stride1, alpha, beta);
}

struct PlanRow {
    std::string tile;
    std::string source;
    double score = 0.0;
    double k_steps = 0.0;
    std::array<int64_t, 5> ints{};
    std::array<double, 10> floats{};
};

template <bool RankK, bool ColumnInput, bool ColumnOutput>
void append_plans(std::vector<PlanRow>& rows,
                  const PlanQuery& q,
                  bool addend,
                  const std::string& mode) {
    auto eval_tile = [&]<typename Tile>(Tile) {
        if constexpr (kTileEligible<Tile, RankK, ColumnInput> &&
                      !std::is_same_v<Tile, NarrowSymmTile> &&
                      std::is_same_v<Tile, warp_widened_t<__nv_bfloat16, __nv_bfloat16, Tile>>) {
            using P = Policy<Tile, RankK, ColumnInput, ColumnOutput>;
            auto res =
                kernel_resources<symmetric_kernel<Tile, RankK, ColumnInput, ColumnOutput>, P>(q);
            const GemmRecipe r{(int)tile_class<Tile>(), Tile::kStages,      Tile::kTile,
                               Tile::CtaShape::kM,      Tile::CtaShape::kN, Tile::WarpShape::kM,
                               Tile::WarpShape::kN,     P::kCtaThreads,     P::kSmemBytes};
            const double mt = std::ceil((double)q.m / r.bm);
            const double nt = std::ceil((double)q.n / r.bn);
            if (!RankK && mt > 65535) return;
            const double grid = RankK ? mt * (mt + 1) / 2 : mt * nt;
            const double blocks = q.batch * grid;
            double cells = (double)q.m * q.n;
            if (addend) {
                if constexpr (RankK) {
                    const double tail = q.m - (mt - 1) * r.bm;
                    const double diag = (mt - 1) * r.bm * r.bm + tail * tail;
                    cells += ((double)q.m * q.n + diag) / 2;
                } else {
                    cells *= 2;
                }
            }
            const double epilogue_bytes = (double)q.out_elem_bytes * cells / grid;
            const double geom =
                recipe_cost(CostModel::kGeometry, r, q, res.resident, blocks, epilogue_bytes).work;
            if (!std::isfinite(geom)) return;
            const double k_steps = std::ceil((double)q.k / r.k_tile);
            const double resident = std::min((double)res.resident, std::ceil(blocks / q.dev.sms));
            const double waves = std::ceil(blocks / (q.dev.sms * resident));
            const double load_bytes = k_steps * r.k_tile * (r.bm * q.ba + r.bn * q.bb);
            const double mma_insts = k_steps * (r.k_tile / q.mma_k) * (r.bm / 16.0) * (r.bn / 8.0);
            const double local_bytes = 2.0 * res.local_bytes * r.threads;
            const double wave_cost = 1.0 + 0.35 * (resident - 1.0);
            const double model = waves * wave_cost * (load_bytes + epilogue_bytes + local_bytes);
            const double score = mode == "model" ? model : geom;
            if (!std::isfinite(score)) return;
            const double operands = (double)q.k * ((double)q.m * q.ba + (double)q.n * q.bb);
            const int raster = RankK ? 1
                                     : (mode == "model" && operands <= 0.7 * q.dev.l2_bytes
                                            ? 0
                                            : std::clamp(geometry_raster(q, r.bm, r.bn), -32, 32));
            rows.push_back(PlanRow{
                tile_name<Tile>(),
                mode,
                score,
                k_steps,
                {raster, res.resident, res.registers, res.local_bytes, r.smem},
                {score, blocks, geom, model, waves, k_steps, load_bytes, mma_insts, epilogue_bytes,
                 local_bytes},
            });
        }
    };
    std::apply([&](auto... tiles) { (eval_tile(tiles), ...); }, Tiles{});
}

} // namespace

namespace astrai::newton_schulz::symmetric {

void launch_symmetric(bool rank_k,
                      gemm::GemmParams p,
                      const void* addend,
                      int64_t stride0,
                      int64_t stride1,
                      float alpha,
                      float beta,
                      const std::string& tile,
                      bool column_input,
                      bool column_output,
                      cudaStream_t stream) {
    const auto* data = static_cast<const __nv_bfloat16*>(addend);
    const bool found = with_layout_flags(
        rank_k, column_input, column_output, [&]<bool RankK, bool ColIn, bool ColOut>() {
            return std::apply(
                [&](auto... tiles) {
                    auto try_tile = [&]<typename Tile>(Tile) {
                        if constexpr (kTileEligible<Tile, RankK, ColIn>) {
                            if (tile == tile_name<Tile>()) {
                                launch_tile<Tile, RankK, ColIn, ColOut>(p, data, stride0, stride1,
                                                                        alpha, beta, stream);
                                return true;
                            }
                        }
                        return false;
                    };
                    return (... || try_tile(tiles));
                },
                Tiles{});
        });
    TORCH_CHECK(found, "unknown ", rank_k ? "SYRK" : "SYMM", " tile: ", tile);
}

std::tuple<std::vector<std::string>,
           std::vector<std::string>,
           c10::List<c10::List<int64_t>>,
           c10::List<c10::List<double>>>
plan_rows(std::string operation,
          int64_t rows,
          int64_t cols,
          int64_t batch_size,
          std::string input_layout,
          std::string output_layout,
          bool addend,
          int device,
          std::string mode) {
    std::vector<std::string> tiles, sources;
    c10::List<c10::List<int64_t>> ints;
    c10::List<c10::List<double>> floats;
    TORCH_CHECK(operation == "syrk" || operation == "symm", "operation must be syrk or symm");
    TORCH_CHECK((input_layout == "row" || input_layout == "column") &&
                    (output_layout == "row" || output_layout == "column"),
                "invalid matrix layout");
    TORCH_CHECK(mode == "model" || mode == "geometry", "planner mode must be model or geometry");
    const int64_t limit = std::numeric_limits<int>::max();
    if (rows < 64 || cols < 64 || rows % 64 || cols % 64 || batch_size < 1 || batch_size > 65535 ||
        rows > limit / rows || cols > limit / rows || batch_size > limit / (rows * cols) ||
        batch_size > limit / (rows * rows)) {
        return {std::move(tiles), std::move(sources), std::move(ints), std::move(floats)};
    }
    TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "invalid CUDA device ordinal");
    const c10::cuda::CUDAGuard guard(device);
    const auto dev = astrai::device_facts();
    if (dev.cc < 80) {
        return {std::move(tiles), std::move(sources), std::move(ints), std::move(floats)};
    }
    const bool rank_k = operation == "syrk";
    const bool col_in = input_layout == "column";
    const bool col_out = output_layout == "column";
    PlanQuery q{};
    q.m = rank_k ? rows : cols;
    q.n = rows;
    q.k = rank_k ? cols : rows;
    q.batch = batch_size;
    q.dev = dev;
    q.tma = false;
    q.crosswise = rank_k ? (col_in ? 2 : 0) : (col_in ? 0 : 1);

    std::vector<PlanRow> ranked;
    with_layout_flags(rank_k, col_in, col_out, [&]<bool RankK, bool ColIn, bool ColOut>() {
        append_plans<RankK, ColIn, ColOut>(ranked, q, addend, mode);
    });
    std::stable_sort(ranked.begin(), ranked.end(), [&mode](const PlanRow& a, const PlanRow& b) {
        if (a.score != b.score) return a.score < b.score;
        if (mode == "model") {
            if (a.ints[1] != b.ints[1]) return a.ints[1] > b.ints[1];
            return a.k_steps < b.k_steps;
        }
        return false;
    });
    tiles.reserve(ranked.size());
    sources.reserve(ranked.size());
    for (const auto& r : ranked) {
        tiles.push_back(r.tile);
        sources.push_back(r.source);
        c10::List<int64_t> iv;
        for (int64_t x : r.ints)
            iv.push_back(x);
        c10::List<double> fv;
        for (double x : r.floats)
            fv.push_back(x);
        ints.push_back(std::move(iv));
        floats.push_back(std::move(fv));
    }
    return {std::move(tiles), std::move(sources), std::move(ints), std::move(floats)};
}

std::tuple<std::vector<std::string>,
           c10::List<c10::List<std::string>>,
           c10::List<c10::List<int64_t>>>
tiles_list(std::string operation) {
    TORCH_CHECK(operation == "syrk" || operation == "symm", "operation must be syrk or symm");
    const bool rank_k = operation == "syrk";
    std::vector<std::string> names;
    c10::List<c10::List<std::string>> layouts_out;
    c10::List<c10::List<int64_t>> dims_out;
    std::apply(
        [&](auto... tiles) {
            auto add = [&]<typename Tile>(Tile) {
                using P = Policy<Tile, false>;
                if (rank_k && (Tile::CtaShape::kM != Tile::CtaShape::kN ||
                               std::is_same_v<Tile, NarrowSymmTile>))
                    return;
                names.push_back(tile_name<Tile>());
                c10::List<std::string> layouts;
                layouts.push_back("row");
                if (!(rank_k && Tile::CtaShape::kK < 64)) layouts.push_back("column");
                layouts_out.push_back(std::move(layouts));
                dims_out.push_back(
                    c10::List<int64_t>{int64_t(Tile::CtaShape::kM), int64_t(Tile::CtaShape::kN),
                                       int64_t(Tile::CtaShape::kK), int64_t(Tile::WarpShape::kM),
                                       int64_t(Tile::WarpShape::kN), int64_t(Tile::kStages),
                                       int64_t(P::kCtaThreads), int64_t(P::kSmemBytes)});
            };
            (add(tiles), ...);
        },
        Tiles{});
    return {std::move(names), std::move(layouts_out), std::move(dims_out)};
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
    const int scale_blocks =
        static_cast<int>(std::clamp<int64_t>(vec_blocks, 1, 1024));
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

template <typename SrcT> int query_fused_small_m_max_ctas() {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 64) {
        static std::atomic<int> cached[64]{};
        const int prev = cached[dev].load(std::memory_order_relaxed);
        if (prev > 0) return prev;
        int per_sm = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, detail::ns_fused_small_m_kernel<64, 64, SrcT>, 128, 0));
        const int total = per_sm * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        cached[dev].store(total, std::memory_order_relaxed);
        return total;
    }
    int per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, detail::ns_fused_small_m_kernel<64, 64, SrcT>, 128, 0));
    return per_sm * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
}

int ns_fused_small_m_max_concurrent_ctas(bool src_is_fp32) {
    return src_is_fp32 ? query_fused_small_m_max_ctas<float>()
                       : query_fused_small_m_max_ctas<__nv_bfloat16>();
}

} // namespace astrai::newton_schulz::symmetric
