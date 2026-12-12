#pragma once
/* Host-side recipe scoring for GEMM and symmetric matrix operations. */
#include <api/native/gemm_plan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace astrai {
namespace gemm {

// Raster the longer grid dimension; keep M-side operand tiles inside the L2 budget.
inline int geometry_raster(const PlanQuery& q, int bm, int bn) {
    const int64_t m_tiles = (q.m + bm - 1) / bm;
    const int64_t n_tiles = (q.n + bn - 1) / bn;
    if (m_tiles < n_tiles) return -8;
    if (q.n * q.k * (int64_t)q.bb <= q.dev.l2_bytes * 7 / 10) return 1;
    const double reserve = 0.12 + 0.28 * (double)q.bb / (double)q.ba;
    const double budget = (1.0 - std::min(reserve, 0.5)) * (double)q.dev.l2_bytes;
    const int64_t ub = (int64_t)(budget / ((double)bm * (double)q.k * q.ba));
    const int64_t lb = (q.dev.sms + n_tiles - 1) / n_tiles;
    int64_t g = std::min(ub, m_tiles);
    if (ub >= lb) g = std::min(std::max(g, lb), m_tiles);
    return (int)std::max(g, (int64_t)1);
}

enum class CostModel { kTraffic, kGeometry };

struct RecipeCost {
    double work = std::numeric_limits<double>::infinity();
    int prefetch_stages = 0; // tie-break within one CTA geometry and K tile
};

// The caller supplies the effective tile, grid and epilogue bytes; SYRK has a triangular grid.
inline RecipeCost recipe_cost(CostModel model,
                              const GemmRecipe& r,
                              const PlanQuery& q,
                              int resident_ctas,
                              double blocks,
                              double output_bytes) {
    if (resident_ctas <= 0 || q.dev.sms <= 0 || q.k <= 0 || blocks <= 0 || output_bytes <= 0)
        return {};
    const int64_t split_k = std::max(q.split_k, 1);
    const int64_t k_slice = (q.k + split_k - 1) / split_k;
    const double steps = static_cast<double>(k_slice / r.k_tile + (k_slice % r.k_tile != 0));
    const int operand_row_bytes = r.bm * q.ba + r.bn * q.bb;

    if (model == CostModel::kTraffic) {
        const double mma = 64.0 * steps * (r.k_tile / q.mma_k) * (r.bm / 16) * (r.bn / 8);
        const double ctas_per_sm = std::ceil(blocks / static_cast<double>(q.dev.sms));

        if (!q.tma) {
            // Roofline work on the busiest SM using actual bounded residency (not raw smem
            // ratio) so small tiles cannot claim impossible concurrency, while 2-CTA/SM
            // occupancy still gets a latency-hiding bonus when the grid fills SMs.
            const double traffic = 0.75 * (steps * r.k_tile * operand_row_bytes + output_bytes);
            const double cta_work = std::max(traffic, mma);
            const double active_res = std::min(static_cast<double>(resident_ctas),
                                               blocks / static_cast<double>(q.dev.sms));
            const double occ_bonus = active_res >= 1.5 ? 1.15 : 1.0;
            const double k_tiebreak = 1.0 + 0.01 * (64.0 / r.k_tile);
            const double work = cta_work * ctas_per_sm * k_tiebreak / occ_bonus;

            // Extra prefetch only breaks ties on long, single-wave BF16 crosswise grids.
            constexpr int kMinPrefetchTiles = 16;
            constexpr int kBf16VectorElements = 16 / sizeof(uint16_t);
            const bool full_vectors =
                q.m % kBf16VectorElements == 0 && q.n % kBf16VectorElements == 0;
            const bool prefer_prefetch = q.perf_class == (int)GemmPerfClass::kW16A16 &&
                                         q.batch == 1 && blocks <= q.dev.sms &&
                                         k_slice >= kMinPrefetchTiles * r.k_tile &&
                                         (q.crosswise == 1 || (q.crosswise == 2 && full_vectors));
            return {work, prefer_prefetch ? r.k_stages : 0};
        }

        // TMA overlaps copies and MMA with minimal per-step loop overhead (warp-level
        // mbarriers + elect.sync). Pricing by ctas_per_sm captures partial tail waves:
        // L2-resident two-byte pairs sit past their low L2 ridge point and favor finer
        // tiles with lower wave quantization, while MXFP8's scale-perimeter factor
        // steers saturated grids to 8-warp 128x256. Within one CTA shape, keep
        // occupancy first and prefer deeper TMA rings (and k128 on single-wave deep-K).
        const int64_t a_bytes = (q.rank3a ? q.batch : 1) * q.m * q.k * q.ba;
        const int64_t b_bytes = (q.rank3b ? q.batch : 1) * q.n * q.k * q.bb;
        const bool l2_resident = q.dev.l2_bytes > 0 && (a_bytes + b_bytes) <= q.dev.l2_bytes / 2;
        const bool two_byte_pair = (q.ba == 2 && q.bb == 2);
        const double traffic_scale =
            q.mx_scale ? 1.5 : (two_byte_pair ? (l2_resident ? 0.50 : 0.69) : 1.0);
        const double memory =
            traffic_scale * static_cast<double>(k_slice) * operand_row_bytes + output_bytes;
        const int eff_res = std::min(resident_ctas, static_cast<int>(ctas_per_sm));
        const bool deep_k = k_slice >= 8 * r.k_tile;
        const double single_wave_k = (eff_res == 1 && blocks <= q.dev.sms && r.k_tile >= 64 &&
                                      deep_k && (k_slice % r.k_tile) == 0)
                                         ? (1.0 - 0.005 * (static_cast<double>(r.k_tile) / 128.0))
                                         : 1.0;
        return {std::max(memory, mma) * ctas_per_sm * single_wave_k,
                eff_res * 8 + (deep_k ? r.k_stages : 0)};
    }

    // Geometry mode ranks five work estimates in log space using actual CTA residency.
    const double resident = std::min((double)resident_ctas, std::ceil(blocks / q.dev.sms));
    const double waves = std::ceil(blocks / (q.dev.sms * resident));
    const double warps = r.threads / 32.0;
    const double copy = (double)r.k_tile * operand_row_bytes / 512.0;
    const double mma = ((double)r.k_tile / q.mma_k) * (r.bm / 16.0) * (r.bn / 8.0) / warps;
    const double fragments = (double)r.k_tile * (r.wm * q.ba + r.wn * q.bb) / 512.0;
    const double conversions =
        (double)r.k_tile * (r.wm * (q.ba < q.bb) + r.wn * (q.bb < q.ba)) / 64.0;
    const double output = output_bytes / 512.0;
    const double issue = q.tma ? 2.0 : copy;

    const double lw = std::log(waves), lr = std::log(resident);
    const double ll = std::log(steps), lp = std::log(warps);
    // log(L*copy + output), without constructing L*copy. The exponential
    // argument is nonpositive; underflow only discards a negligible addend.
    const double a = ll + std::log(copy), b = std::log(output);
    const double log_memory = std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
    const std::array<double, 5> arms = {
        lw + (q.tma ? lr : 0.0) + log_memory,
        lw + lr + ll + lp + std::log(mma),
        lw + ll + std::log(mma + fragments + conversions),
        lw + lr + ll + lp + std::log(fragments + conversions),
        lw + lr + ll + std::log(2.0 * warps + issue),
    };
    // Per-arm normalization is common to all candidates, and the fifth root
    // is monotone: neither changes ranking. Never multiply arms or exp(score).
    double score = 0.0;
    for (double arm : arms)
        score += arm;
    return {score};
}

} // namespace gemm
} // namespace astrai
