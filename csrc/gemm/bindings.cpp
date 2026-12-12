/*
 * Quantized GEMM and planner TORCH_LIBRARY surface (100% native IValue types, no JSON):
 *   - gemm:        CUDA + Meta Tensor op
 *   - gemm_config: read/write planner configuration (empty args = read state)
 *   - gemm_info:   static device facts, compiled capabilities, and tile vocabulary
 *   - gemm_probe:  dry-run dispatch decision for a single problem shape
 */

#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch/types.h>

#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <api/torch/gemm.h>
#include <utils/device.cuh>

namespace astrai {
namespace gemm {
namespace {

using IntTable = c10::List<c10::List<int64_t>>;
using ConfigTuple = std::
    tuple<std::string, int64_t, bool, bool, int64_t, std::string, int64_t, std::string, bool, bool>;
using CapTuple = std::tuple<int64_t, std::string, bool, bool, bool, bool>;
using InfoTuple =
    std::tuple<c10::Dict<std::string, int64_t>, CapTuple, std::vector<std::string>, IntTable>;
using ProbeTuple =
    std::tuple<std::string, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, IntTable>;

IntTable to_int_table(const std::vector<std::vector<int>>& rows) {
    IntTable out;
    out.reserve(rows.size());
    for (const auto& row : rows) {
        c10::List<int64_t> r;
        r.reserve(row.size());
        for (int v : row)
            r.push_back(static_cast<int64_t>(v));
        out.push_back(std::move(r));
    }
    return out;
}

torch::Tensor gemm_op(torch::Tensor a,
                      torch::Tensor b,
                      c10::optional<torch::Tensor> bias,
                      c10::optional<torch::Tensor> a_scale,
                      c10::optional<torch::Tensor> b_scale,
                      bool trans_a,
                      bool trans_b,
                      int64_t split_k) {
    return gemm_impl(a, b, bias, a_scale, b_scale, trans_a, trans_b, static_cast<int>(split_k));
}

ConfigTuple to_config_tuple(const GemmConfigState& s) {
    return {s.planner,
            static_cast<int64_t>(s.planner_mode),
            s.log,
            s.table_off,
            static_cast<int64_t>(s.override_rows),
            s.override_source,
            static_cast<int64_t>(s.injected_rows),
            s.injected_source,
            s.staging_tma,
            s.staging_mx};
}

ConfigTuple gemm_config_op(c10::optional<std::string> planner,
                           c10::optional<bool> log,
                           c10::optional<bool> tma,
                           c10::optional<bool> mx,
                           c10::optional<bool> table_off,
                           c10::optional<std::string> rows,
                           c10::optional<std::string> tier) {
    if (!planner.has_value() && !log.has_value() && !tma.has_value() && !mx.has_value() &&
        !table_off.has_value() && !rows.has_value() && !tier.has_value()) {
        return to_config_tuple(config_state());
    }
    GemmConfigPatch patch;
    if (planner.has_value()) {
        const std::string& name = *planner;
        if (name.empty()) {
            patch.planner_mode = -1;
        } else {
            int mode = -1;
            if (parse_planner_mode(name, mode)) {
                patch.planner_mode = mode;
            } else {
                size_t consumed = 0;
                int parsed = 0;
                bool is_int = false;
                try {
                    parsed = std::stoi(name, &consumed);
                    is_int = (consumed == name.size());
                } catch (...) {
                    is_int = false;
                }
                if (!is_int) {
                    throw std::invalid_argument(
                        "planner must be 'table', 'hybrid', 'model' or 'heuristic', got '" + name +
                        "'");
                }
                patch.planner_mode = parsed;
            }
        }
    }
    if (log.has_value()) patch.log = *log;
    if (tma.has_value()) patch.staging_tma = *tma;
    if (mx.has_value()) patch.staging_mx = *mx;
    if (table_off.has_value()) patch.table_off = *table_off;
    if (rows.has_value()) patch.rows = *rows;
    if (tier.has_value()) {
        const std::string& name = *tier;
        if (name == "override") {
            patch.tier = RowTier::Override;
        } else if (name == "injected") {
            patch.tier = RowTier::Injected;
        } else {
            throw std::invalid_argument("tier must be 'override' or 'injected', got '" + name +
                                        "'");
        }
    }
    return to_config_tuple(configure(patch));
}

InfoTuple gemm_info_op() {
    const DeviceFacts dev = astrai::device_facts();
    c10::Dict<std::string, int64_t> facts;
    facts.insert("sms", dev.sms);
    facts.insert("smem_max", dev.smem_max);
    facts.insert("smem_per_sm", dev.smem_per_sm);
    facts.insert("regs_per_sm", dev.regs_per_sm);
    facts.insert("l2_bytes", dev.l2_bytes);
    facts.insert("cc", dev.cc);

    const auto cap = astrai::gemm::capabilities();
    CapTuple caps{static_cast<int64_t>(cap.cc),
                  cap.targets ? std::string(cap.targets) : "",
                  cap.mma,
                  cap.fp8,
                  cap.tma,
                  cap.mx};

    const auto raw_names = astrai::gemm::tile_class_names();
    std::vector<std::string> names;
    names.reserve(raw_names.size());
    for (const char* name : raw_names)
        names.emplace_back(name ? name : "");

    return {std::move(facts), std::move(caps), std::move(names),
            to_int_table(astrai::gemm::tile_vocabulary())};
}

ProbeTuple gemm_probe_op(int64_t m,
                         int64_t n,
                         int64_t k,
                         at::ScalarType dt_a,
                         at::ScalarType dt_b,
                         bool trans_a,
                         bool trans_b,
                         int64_t batch) {
    const PlanProbe r = plan_probe(m, n, k, dt_a, dt_b, trans_a, trans_b, batch);
    return {r.source,
            static_cast<int64_t>(r.cta),
            static_cast<int64_t>(r.k_stages),
            static_cast<int64_t>(r.k_tile),
            static_cast<int64_t>(r.raster),
            static_cast<int64_t>(r.perf_class),
            static_cast<int64_t>(r.crosswise),
            r.tma,
            to_int_table(r.resources)};
}

} // namespace
} // namespace gemm
} // namespace astrai

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("gemm(Tensor a, Tensor b, Tensor? bias=None, Tensor? a_scale=None, "
          "Tensor? b_scale=None, bool trans_a=False, bool trans_b=True, int split_k=0) -> Tensor");
    m.def("gemm_config(str? planner=None, bool? log=None, bool? tma=None, bool? mx=None, "
          "bool? table_off=None, str? rows=None, str? tier=None) "
          "-> (str, int, bool, bool, int, str, int, str, bool, bool)",
          &astrai::gemm::gemm_config_op);
    m.def("gemm_info() -> (Dict(str, int), (int, str, bool, bool, bool, bool), str[], int[][])",
          &astrai::gemm::gemm_info_op);
    m.def("gemm_probe(int m, int n, int k, ScalarType dt_a, ScalarType dt_b, "
          "bool trans_a=False, bool trans_b=True, int batch=1) "
          "-> (str, int, int, int, int, int, int, bool, int[][])",
          &astrai::gemm::gemm_probe_op);
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("gemm", &astrai::gemm::gemm_op);
}
