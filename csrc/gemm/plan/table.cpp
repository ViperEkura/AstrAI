/* GEMM row parsing, storage, and runtime configuration. */
#include "table.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <api/native/gemm_plan.h>
#include <policy/gemm/manifest.h>

namespace astrai::gemm {
namespace {

constexpr int kMaxPerfClass = 3;
constexpr const char* kPlannerModeNames[] = {"table", "hybrid", "model", "heuristic"};
constexpr int kPlannerModeCount = static_cast<int>(std::size(kPlannerModeNames));

constexpr bool band_ok(int64_t min, int64_t max) {
    return min >= 0 && (max == 0 || max >= min);
}

const TableRow* match_row(const std::vector<TableRow>& rows, const PlanQuery& q) {
    for (const TableRow& r : rows) {
        if (q.m <= r.m_min || (r.m_max != 0 && q.m > r.m_max)) continue;
        if (q.n <= r.n_min || (r.n_max != 0 && q.n > r.n_max)) continue;
        if (r.perf_class != -1 && r.perf_class != q.perf_class) continue;
        if (r.crosswise != -1 && r.crosswise != q.crosswise) continue;
        if (r.k_min != 0 || r.k_max != 0) {
            if (q.k <= 0 || q.k <= r.k_min || (r.k_max != 0 && q.k > r.k_max)) continue;
        }
        return &r;
    }
    return nullptr;
}

const char* validate_row(const TableRow& r, int fields) {
    if (fields != 10 && fields != 12) return "field count";
    if (!band_ok(r.m_min, r.m_max) || !band_ok(r.n_min, r.n_max) || !band_ok(r.k_min, r.k_max))
        return "band bounds";
    if (r.k_tile != 32 && r.k_tile != 64 && r.k_tile != 128) return "k_tile";
    if (r.perf_class < -1 || r.perf_class > kMaxPerfClass) return "perf_class";
    if (r.crosswise < -1 || r.crosswise > 2) return "crosswise";
    if (r.k_stages != 2 && r.k_stages != 3) return "k_stages";
    return nullptr;
}

// Row format: m_min m_max n_min n_max perf_class crosswise cta k_stages raster k_tile [k_min k_max]
void parse_stream(std::istream& in, const char* label, std::vector<TableRow>& rows) {
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
        long long m_min, m_max, n_min, n_max, k_min = 0, k_max = 0;
        int perf_class, crosswise, cta, k_stages, raster, k_tile = kTableRowK;
        const int got =
            std::sscanf(line.c_str(), " %lld %lld %lld %lld %d %d %d %d %d %d %lld %lld", &m_min,
                        &m_max, &n_min, &n_max, &perf_class, &crosswise, &cta, &k_stages, &raster,
                        &k_tile, &k_min, &k_max);
        if (got == EOF) continue;
        if (got != 10 && got != 12) {
            std::fprintf(stderr, "[gemm-plan-table] %s:%d: ignoring row: bad field count\n", label,
                         lineno);
            continue;
        }
        if (cta < 0 || cta >= kTileClassCount) {
            std::fprintf(stderr, "[gemm-plan-table] %s:%d: ignoring row: bad cta index\n", label,
                         lineno);
            continue;
        }
        const TableRow row{static_cast<TileClass>(cta),
                           m_min,
                           m_max,
                           n_min,
                           n_max,
                           perf_class,
                           crosswise,
                           k_stages,
                           raster,
                           k_tile,
                           k_min,
                           k_max};
        if (const char* bad = validate_row(row, got)) {
            std::fprintf(stderr, "[gemm-plan-table] %s:%d: ignoring row: bad %s\n", label, lineno,
                         bad);
            continue;
        }
        rows.push_back(row);
    }
}

class RowSource {
  public:
    void set_from(std::string source, std::vector<TableRow> rows) {
        std::lock_guard<std::mutex> g(mutex_);
        rows_ = std::move(rows);
        source_ = std::move(source);
        has_rows_.store(!rows_.empty(), std::memory_order_release);
    }
    void clear() { set_from({}, {}); }
    std::string source() const {
        std::lock_guard<std::mutex> g(mutex_);
        return source_;
    }
    size_t size() const {
        std::lock_guard<std::mutex> g(mutex_);
        return rows_.size();
    }
    std::optional<TableRow> lookup(const PlanQuery& q) const {
        if (!has_rows_.load(std::memory_order_acquire)) return std::nullopt;
        std::lock_guard<std::mutex> g(mutex_);
        const TableRow* row = match_row(rows_, q);
        return row ? std::optional<TableRow>(*row) : std::nullopt;
    }

  private:
    mutable std::mutex mutex_;
    std::atomic<bool> has_rows_{false};
    std::vector<TableRow> rows_;
    std::string source_;
};

RowSource& row_tier(RowTier tier) {
    static RowSource override_src;
    static RowSource injected_src;
    return tier == RowTier::Injected ? injected_src : override_src;
}

void install_rows(RowSource& tier, const char* label, const std::string& source) {
    std::vector<TableRow> rows;
    if (std::ifstream file(source); file.is_open()) {
        parse_stream(file, source.c_str(), rows);
    } else {
        std::istringstream text(source);
        parse_stream(text, label, rows);
    }
    tier.set_from(source, std::move(rows));
}

} // namespace

int plan_resident_ctas(TileClass cta, int k_stages, int k_tile, const PlanQuery& q) {
    const DeviceFacts& dev = q.dev;
    if (dev.smem_per_sm <= 0 || dev.regs_per_sm <= 0) return 0;
    const int bm = kTileClassCta[static_cast<int>(cta)][0];
    const int bn = kTileClassCta[static_cast<int>(cta)][1];
    const int ring = ring_smem_bytes(bm, bn, k_tile, k_stages, q.ba, q.bb);
    const int smem = q.tma ? tma_smem_bytes(ring, k_stages) : ring;
    return smem > dev.smem_max ? 0 : std::min(dev.smem_per_sm / smem, min_ctas_for_ring(ring));
}

bool parse_planner_mode(const std::string& name, int& out) {
    for (int i = 0; i < kPlannerModeCount; ++i) {
        if (name == kPlannerModeNames[i]) {
            out = i;
            return true;
        }
    }
    return false;
}

int gemm_planner_mode() {
    gemm_config_seed_once();
    const int v = gemm_config().planner.load(std::memory_order_relaxed);
    return v < 0 ? 2 : v;
}

bool gemm_table_off() {
    gemm_config_seed_once();
    return gemm_config().table_off.load(std::memory_order_relaxed) > 0;
}

void gemm_config_seed_once() {
    static const bool seeded = [] {
        GemmConfig& c = gemm_config();
        auto env = [](const char* name) {
            const char* e = std::getenv(name);
            return e ? std::string(e) : std::string();
        };
        if (const auto v = env("ASTR_GEMM_MODEL"); !v.empty()) c.planner = std::atoi(v.c_str());
        if (const auto v = env("ASTR_GEMM_PLAN"); !v.empty() && v != "0") c.log = 1;
        if (env("ASTR_GEMM_NO_TMA") == "1") c.tma_disabled = 1;
        if (env("ASTR_GEMM_NO_MX") == "1") c.mx_disabled = 1;
        if (const auto v = env("ASTR_GEMM_TABLE"); !v.empty()) {
            if (v == "-") {
                c.table_off = 1;
            } else if (std::ifstream file(v); file.is_open()) {
                std::vector<TableRow> rows;
                parse_stream(file, v.c_str(), rows);
                row_tier(RowTier::Override).set_from(v, std::move(rows));
            }
        }
        return true;
    }();
    (void)seeded;
}

GemmConfigState config_state() {
    const auto& ov = row_tier(RowTier::Override);
    const auto& inj = row_tier(RowTier::Injected);
    return {
        .planner = kPlannerModeNames[gemm_planner_mode()],
        .planner_mode = gemm_config().planner.load(std::memory_order_relaxed),
        .override_rows = static_cast<int>(ov.size()),
        .injected_rows = static_cast<int>(inj.size()),
        .override_source = ov.source(),
        .injected_source = inj.source(),
        .log = gemm_plan_log_enabled(),
        .table_off = gemm_table_off(),
        .staging_tma = !gemm_tma_staging_disabled(),
        .staging_mx = !gemm_mx_cell_disabled(),
    };
}

GemmConfigState configure(const GemmConfigPatch& patch) {
    gemm_config_seed_once();
    if (patch.planner_mode.has_value()) {
        const int mode = *patch.planner_mode;
        if (mode < -1 || mode >= kPlannerModeCount)
            throw std::invalid_argument("planner mode must be -1..3");
        gemm_config().planner = mode;
    }
    if (patch.log.has_value()) gemm_config().log = *patch.log ? 1 : 0;
    if (patch.staging_tma.has_value()) gemm_config().tma_disabled = *patch.staging_tma ? 0 : 1;
    if (patch.staging_mx.has_value()) gemm_config().mx_disabled = *patch.staging_mx ? 0 : 1;
    if (patch.table_off.has_value()) gemm_config().table_off = *patch.table_off ? 1 : 0;
    if (patch.rows.has_value()) {
        const RowTier which = patch.tier.value_or(RowTier::Override);
        if (patch.rows->empty()) {
            row_tier(which).clear();
        } else {
            install_rows(row_tier(which),
                         which == RowTier::Injected ? "injected rows" : "override rows",
                         *patch.rows);
        }
    }
    return config_state();
}

std::optional<TableRow> plan_override_row(const PlanQuery& q) {
    return row_tier(RowTier::Override).lookup(q);
}

std::optional<TableRow> plan_injected_row(const PlanQuery& q) {
    return row_tier(RowTier::Injected).lookup(q);
}

} // namespace astrai::gemm
