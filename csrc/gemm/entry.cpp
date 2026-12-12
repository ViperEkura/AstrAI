/* GEMM typed entry, dtype/schedule selection, and planner probe. */

#include <algorithm>
#include <c10/core/ScalarType.h>
#include <c10/util/StringUtil.h>
#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <api/native/gemm_launch.h>
#include <api/torch/gemm.h>
#include <gemm_build.h>
#include <policy/gemm/config.h>
#include <utils/device.cuh>

using namespace astrai;

namespace astrai {
namespace gemm {

static GemmCapabilities capabilities_for(const DeviceFacts& dev) {
    const int cc = dev.cc;
    return {cc,
            supports(build::kBase, cc),
            supports(build::kFp8, cc),
            supports(build::kTma, cc),
            supports(build::kMx, cc),
            build::kTargets};
}

GemmCapabilities capabilities() {
    return capabilities_for(device_facts());
}

namespace {

/*
 * Inner-layout resolution for one GEMM operand. The user flag names the math
 * (0 = last two dims are [rows][contract], 1 = transposed); the storage may
 * independently be a col-major view (.t() of a contiguous buffer), which
 * folds into the returned dispatch flag at zero copy — the kernel's
 * LayoutA/LayoutB tags cover both storages. m/n/k derive from the user flag
 * only. Tensors whose inner dims are neither natural layout fall back to
 * .contiguous().
 */
struct GemmOperand {
    torch::Tensor storage;
    int ld;
    int64_t batch_stride;
    bool transposed;
};

GemmOperand resolve_operand(const torch::Tensor& input, bool transposed) {
    torch::Tensor storage = input;
    bool col_major = false;
    if (storage.stride(-1) != 1) {
        if (storage.stride(-2) == 1) {
            col_major = true;
        } else {
            storage = storage.contiguous();
        }
    }
    const int64_t ld = col_major ? storage.stride(-1) : storage.stride(-2);
    TORCH_CHECK(ld >= 0 && ld <= INT_MAX, "operand leading stride must fit native int");
    const int64_t batch_stride = storage.dim() == 3 ? storage.stride(0) : 0;
    return {std::move(storage), static_cast<int>(ld), batch_stride, transposed != col_major};
}

// A resolved dequant scale: n == 0 marks the per-tensor device scalar.
struct QuantScale {
    const float* ptr = nullptr;
    int n = 0;
};

QuantScale resolve_quant_scale(const torch::Tensor& s,
                               int64_t extent,
                               const char* name,
                               const c10::Device& device) {
    TORCH_CHECK(s.defined(), name, " is required");
    TORCH_CHECK(s.is_cuda() && s.scalar_type() == torch::kFloat32 && s.is_contiguous(), name,
                " must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(s.device() == device, name, " must be on the same device as operands");
    TORCH_CHECK(s.numel() == 1 || s.numel() == extent, name,
                " must hold 1 element (per-tensor) or ", extent, " (per-row/per-channel)");
    return {s.data_ptr<float>(), s.numel() == 1 ? 0 : (int)extent};
}

/* Resolved storage must outlive the launch, including contiguous fallbacks. */
struct PreparedGemm {
    GemmOperand a;
    GemmOperand b;
    torch::Tensor output;
    GemmParams params;
};

/* Launch and probe share the same native integer contract. */
void check_gemm_geometry(int64_t m, int64_t n, int64_t k, int64_t batch) {
    TORCH_CHECK(m > 0 && n > 0 && k > 0, "GEMM: M, N and K must be greater than zero (got ", m,
                ", ", n, ", ", k, ")");
    TORCH_CHECK(m <= INT_MAX && n <= INT_MAX && k <= INT_MAX,
                "GEMM: M, N and K must fit native int");
    TORCH_CHECK(batch > 0 && batch <= 65535, "GEMM: batch must be in [1, 65535]");
}

/* Check problem, scales and bias before materializing operand storage. */
PreparedGemm prepare_gemm(const torch::Tensor& a,
                          const torch::Tensor& b,
                          const c10::optional<torch::Tensor>& a_scale,
                          const c10::optional<torch::Tensor>& b_scale,
                          bool trans_a,
                          bool trans_b,
                          const c10::optional<torch::Tensor>& bias) {
    const auto dt_a = a.scalar_type(), dt_b = b.scalar_type();
    const int64_t m = trans_a ? a.size(-1) : a.size(-2);
    const int64_t n = trans_b ? b.size(-2) : b.size(-1);
    const int64_t k = trans_a ? a.size(-2) : a.size(-1);
    const int64_t batch_a = a.dim() == 3 ? a.size(0) : 1;
    const int64_t batch_b = b.dim() == 3 ? b.size(0) : 1;
    TORCH_CHECK(batch_a > 0 && batch_b > 0, "GEMM: input batch dimensions must be positive");
    TORCH_CHECK(batch_a == batch_b || batch_a == 1 || batch_b == 1, "batch dim mismatch (got ",
                batch_a, " and ", batch_b, ")");
    const int64_t batch = std::max(batch_a, batch_b);
    check_gemm_geometry(m, n, k, batch);
    TORCH_CHECK(k == (trans_b ? b.size(-1) : b.size(-2)), "inner dim mismatch");
    const auto opt_scale = [&](const c10::optional<torch::Tensor>& s, int64_t extent,
                               const char* name, at::ScalarType dtype) -> QuantScale {
        if (!s.has_value()) {
            TORCH_CHECK(dtype != at::kChar, "gemm: ", name, " is required for an int8 operand");
            return {nullptr, 0};
        }
        TORCH_CHECK(dtype != at::kBFloat16, "gemm: ", name,
                    " given for a bf16 operand (nothing to dequant)");
        return resolve_quant_scale(*s, extent, name, a.device());
    };
    const bool is_mx =
        a_scale.has_value() && a_scale->defined() && a_scale->scalar_type() == at::kByte;
    QuantScale sa{}, sb{};
    const uint8_t* a_mx_ptr = nullptr;
    const uint8_t* b_mx_ptr = nullptr;
    int a_mx_ld = 0, b_mx_ld = 0;
    int64_t a_mx_bs = 0, b_mx_bs = 0;
    if (is_mx) {
        TORCH_CHECK(b_scale.has_value() && b_scale->defined() &&
                        b_scale->scalar_type() == at::kByte,
                    "gemm: MXFP8 requires both a_scale and b_scale as uint8 UE8M0 tensors");
        TORCH_CHECK((dt_a == at::kFloat8_e4m3fn || dt_a == at::kFloat8_e5m2) && dt_a == dt_b,
                    "gemm: MXFP8 requires matching FP8 operands");
        TORCH_CHECK((k % 32) == 0, "gemm: MXFP8 requires K divisible by 32 (got ", k, ")");
        const int64_t kb = k / 32;
        auto check_mx = [&](const torch::Tensor& s, int64_t rows, int64_t b_dim, const char* name) {
            TORCH_CHECK(s.is_cuda() && s.is_contiguous() && s.device() == a.device(),
                        "gemm: ", name,
                        " must be a contiguous CUDA uint8 tensor on operand device");
            if (s.dim() == 2) {
                TORCH_CHECK(s.size(0) == rows && s.size(1) == kb, "gemm: ", name,
                            " shape mismatch, expected (", rows, ", ", kb, ")");
                return int64_t(0);
            }
            TORCH_CHECK(s.dim() == 3 && s.size(0) == b_dim && s.size(1) == rows && s.size(2) == kb,
                        "gemm: ", name, " 3D shape mismatch");
            return (b_dim == 1 && batch > 1) ? int64_t(0) : rows * kb;
        };
        a_mx_bs = check_mx(*a_scale, m, batch_a, "a_scale");
        b_mx_bs = check_mx(*b_scale, n, batch_b, "b_scale");
        a_mx_ptr = a_scale->data_ptr<uint8_t>();
        b_mx_ptr = b_scale->data_ptr<uint8_t>();
        a_mx_ld = static_cast<int>(kb);
        b_mx_ld = static_cast<int>(kb);
    } else {
        sa = opt_scale(a_scale, m, "a_scale", dt_a);
        sb = opt_scale(b_scale, n, "b_scale", dt_b);
    }
    const void* bias_ptr = nullptr;
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == at::kBFloat16,
                    "quantized gemm bias must be a CUDA bf16 tensor");
        TORCH_CHECK(bias->device() == a.device(),
                    "quantized gemm bias must be on the same device as operands");
        TORCH_CHECK(bias->dim() == 1 && bias->size(0) == n,
                    "quantized gemm bias must be 1D of length n=", n);
        TORCH_CHECK(bias->is_contiguous(), "bias must be contiguous");
        bias_ptr = bias->data_ptr();
    }

    auto resolved_a = resolve_operand(a, trans_a);
    auto resolved_b = resolve_operand(b, trans_b);
    const bool batched_out = a.dim() == 3 || b.dim() == 3;
    torch::Tensor output = batched_out
                               ? torch::empty({batch, m, n}, a.options().dtype(at::kBFloat16))
                               : torch::empty({m, n}, a.options().dtype(at::kBFloat16));
    GemmParams p{};
    p.a_ptr = resolved_a.storage.data_ptr();
    p.b_ptr = resolved_b.storage.data_ptr();
    p.out_ptr = output.data_ptr();
    p.bias_ptr = bias_ptr;
    p.a_scale = sa.ptr;
    p.a_scale_m = sa.n;
    p.b_scale = sb.ptr;
    p.b_scale_n = sb.n;
    p.a_mx_scale = a_mx_ptr;
    p.b_mx_scale = b_mx_ptr;
    p.a_mx_scale_ld = a_mx_ld;
    p.b_mx_scale_ld = b_mx_ld;
    p.a_mx_batch_stride = a_mx_bs;
    p.b_mx_batch_stride = b_mx_bs;
    p.m = static_cast<int>(m);
    p.n = static_cast<int>(n);
    p.k = static_cast<int>(k);
    p.a_ld = resolved_a.ld;
    p.b_ld = resolved_b.ld;
    p.batch = static_cast<int>(batch);
    p.a_batch_stride = (batch_a == 1 && batch > 1) ? 0 : resolved_a.batch_stride;
    p.b_batch_stride = (batch_b == 1 && batch > 1) ? 0 : resolved_b.batch_stride;
    p.out_batch_stride = m * n;
    p.out_ld = static_cast<int>(n);
    return {std::move(resolved_a), std::move(resolved_b), std::move(output), p};
}

/* The launcher header binds these addresses to per-pair compiled specializations. */
using GemmDispatchFn = void (*)(const GemmParams&, cudaStream_t, bool, bool, const DeviceFacts*);

using GemmProbeFn = std::pair<PlanDecision, PlanQuery> (*)(const GemmParams&,
                                                           bool,
                                                           bool,
                                                           const DeviceFacts&);

/* One selection binds both operations to the same dtype, schedule and device. */
struct GemmVariant {
    GemmDispatchFn dispatch;
    GemmProbeFn probe;
    DeviceFacts device;

    void launch(const PreparedGemm& prepared, cudaStream_t stream) const {
        dispatch(prepared.params, stream, prepared.a.transposed, prepared.b.transposed, &device);
    }

    auto inspect(const GemmParams& params, bool trans_a, bool trans_b) const {
        return probe(params, trans_a, trans_b, device);
    }
};

template <DType A, DType B>
inline constexpr bool kIsFp8Pair = (A == DType::kFloat8E4M3 || A == DType::kFloat8E5M2);

template <DType A, DType B, GemmSchedule S>
inline constexpr bool kScheduleBuilt = [] {
    if constexpr (S == GemmSchedule::kSm120Mma) return kIsFp8Pair<A, B> && bool(ASTRAI_BUILD_MX);
    if constexpr (S == GemmSchedule::kTmaMma) return bool(ASTRAI_BUILD_TMA);
    return kIsFp8Pair<A, B> ? bool(ASTRAI_BUILD_MMA_FP8) : bool(ASTRAI_BUILD_MMA_BASE);
}();

template <DType A, DType B, GemmSchedule S>
bool pick_schedule(std::optional<GemmVariant>& out, const DeviceFacts& dev, bool enabled) {
    if constexpr (kScheduleBuilt<A, B, S>) {
        if (enabled) {
            out = GemmVariant{&gemm_dispatch_inst<A, B, S>, &plan_probe_inst<A, B, S>, dev};
            return true;
        }
    }
    return false;
}

template <DType A, DType B> GemmVariant select_schedule(const DeviceFacts& dev) {
    if constexpr (kIsFp8Pair<A, B>)
        TORCH_CHECK(dev.cc >= 89, "FP8 MMA requires compute capability 8.9+");
    const GemmCapabilities caps = capabilities_for(dev);
    std::optional<GemmVariant> out;
    if (pick_schedule<A, B, GemmSchedule::kSm120Mma>(out, dev,
                                                     caps.mx && !gemm_mx_cell_disabled()) ||
        pick_schedule<A, B, GemmSchedule::kTmaMma>(out, dev, caps.tma) ||
        pick_schedule<A, B, GemmSchedule::kMmaSync>(out, dev,
                                                    kIsFp8Pair<A, B> ? caps.fp8 : caps.mma))
        return *out;
    TORCH_CHECK(false, "GEMM kernels were not built for this device/dtype (SM", caps.cc,
                ", compiled targets: ", caps.targets, ")");
}

template <at::ScalarType SA, at::ScalarType SB, DType DA, DType DB, bool Built = true>
bool match_pair(std::optional<GemmVariant>& out,
                at::ScalarType a,
                at::ScalarType b,
                const DeviceFacts& dev) {
    if constexpr (Built) {
        if (a == SA && b == SB) {
            out = select_schedule<DA, DB>(dev);
            return true;
        }
    }
    return false;
}

GemmVariant select_gemm_variant(c10::ScalarType a, c10::ScalarType b) {
    const DeviceFacts dev = device_facts();
    constexpr bool kFp8 = bool(ASTRAI_BUILD_FP8);
    std::optional<GemmVariant> out;
    if (match_pair<at::kBFloat16, at::kBFloat16, DType::kBFloat16, DType::kBFloat16>(out, a, b,
                                                                                     dev) ||
        match_pair<at::kBFloat16, at::kChar, DType::kBFloat16, DType::kInt8>(out, a, b, dev) ||
        match_pair<at::kChar, at::kChar, DType::kInt8, DType::kInt8>(out, a, b, dev) ||
        match_pair<at::kFloat8_e4m3fn, at::kFloat8_e4m3fn, DType::kFloat8E4M3, DType::kFloat8E4M3,
                   kFp8>(out, a, b, dev) ||
        match_pair<at::kFloat8_e5m2, at::kFloat8_e5m2, DType::kFloat8E5M2, DType::kFloat8E5M2,
                   kFp8>(out, a, b, dev))
        return *out;
    TORCH_CHECK(false, "unsupported operand dtype pair ", c10::toString(a), " x ",
                c10::toString(b));
}

} // namespace

/*
 * Planner introspection: the Python tooling's C++ face. The heuristic reads
 * CUDA function metadata, but the probe launches nothing. Rows reach the planner
 * through configure()'s rows channel; injected rows rank BELOW the override
 * rows (plan/table.cpp), keeping the override tier authoritative.
 */

PlanProbe plan_probe(int64_t m,
                     int64_t n,
                     int64_t k,
                     at::ScalarType dt_a,
                     at::ScalarType dt_b,
                     bool trans_a,
                     bool trans_b,
                     int64_t batch) {
    check_gemm_geometry(m, n, k, batch);
    GemmParams p{}; // Contiguous operands with aligned base addresses for the probe.
    p.m = static_cast<int>(m);
    p.n = static_cast<int>(n);
    p.k = static_cast<int>(k);
    p.batch = static_cast<int>(batch);
    p.a_ld = trans_a ? m : k;
    p.b_ld = trans_b ? k : n;
    p.a_batch_stride = batch > 1 ? m * k : 0;
    p.b_batch_stride = batch > 1 ? n * k : 0;
    const auto variant = select_gemm_variant(dt_a, dt_b);
    const auto [decision, query] = variant.inspect(p, trans_a, trans_b);
    PlanProbe r;
    r.source = decision.source;
    r.cta = decision.recipe.cta;
    r.k_stages = decision.recipe.k_stages;
    r.raster = decision.raster;
    r.k_tile = decision.recipe.k_tile;
    r.perf_class = query.perf_class;
    r.crosswise = query.crosswise;
    r.tma = query.tma;
    if (config_state().planner == "heuristic" && query.resources) {
        for (const auto& v : tile_vocabulary()) {
            if (v[0] != (query.crosswise > 0) || v[1] != query.ba || v[2] != query.bb) continue;
            GemmRecipe recipe{v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]};
            const auto resource = query.resources(recipe, query);
            const auto& e = resource.effective;
            r.resources.push_back({recipe.cta, recipe.k_stages, recipe.k_tile, e.bm, e.bn, e.k_tile,
                                   e.wm, e.wn, e.threads, resource.resident, resource.registers,
                                   resource.local_bytes});
        }
    }
    return r;
}

namespace {
int choose_split_k(const GemmParams& p, const DeviceFacts& dev) {
    if (p.k < 1024 || (int64_t)p.batch * p.m * p.n > 1024 * 1024) return 1;
    const int64_t tiles_2d = ((p.m + 63) / 64) * ((p.n + 63) / 64) * p.batch;
    if (tiles_2d >= dev.sms / 2) return 1;
    int sk = static_cast<int>(dev.sms / std::max<int64_t>(tiles_2d, 1));
    int max_sk = std::min(16, p.k / 256);
    sk = std::min(sk, max_sk);
    return sk >= 2 ? sk : 1;
}

int choose_consistent_split_k(int64_t n, int64_t k, const DeviceFacts& dev) {
    if (k < 1024) return 1;
    const int64_t n_tiles = (n + 63) / 64;
    if (n_tiles >= dev.sms / 2) return 1;
    int sk = static_cast<int>(dev.sms / std::max<int64_t>(n_tiles, 1));
    int max_sk = std::min(4, static_cast<int>(k / 512));
    sk = std::min(sk, max_sk);
    return sk >= 2 ? sk : 1;
}
bool aligned16(const void* ptr, int64_t ld_bytes, int64_t bs_bytes) {
    return ((reinterpret_cast<uintptr_t>(ptr) | static_cast<uint64_t>(ld_bytes) |
             static_cast<uint64_t>(bs_bytes)) &
            15) == 0;
}

bool is_gemv_eligible(const PreparedGemm& prep, int ba, int bb, int split_k, const DeviceFacts&) {
    if (split_k != 0 || prep.a.transposed || !prep.b.transposed) return false;
    const GemmParams& p = prep.params;
    // Native MMA pairs (BF16, FP8, MXFP8, INT8) use scalar gemv for M=1..2/4 and
    // single-launch 16x16 direct warp-MMA up to M=16 (1 B pass); W8A16 uses scalar <= 8.
    const int max_m = (ba == bb) ? 16 : 8;
    return p.m >= 1 && p.m <= max_m && p.k >= 64 && (p.k % 32) == 0 &&
           int64_t(p.batch) * p.n >= 256 &&
           aligned16(p.a_ptr, int64_t(p.a_ld) * ba, p.a_batch_stride * ba) &&
           aligned16(p.b_ptr, int64_t(p.b_ld) * bb, p.b_batch_stride * bb);
}

int resolve_split_k(const GemmParams& p, int split_k, bool use_gemv, const DeviceFacts& dev) {
    if (use_gemv) return 1;
    if (split_k > 0) return std::min(split_k, std::max(1, static_cast<int>((p.k + 63) / 64)));
    if (split_k < 0) return choose_consistent_split_k(p.n, p.k, dev);
    return choose_split_k(p, dev);
}
} // namespace

/* Torch entry owns the device guard, prepared storage and selected variant. */
torch::Tensor gemm_impl(torch::Tensor a,
                        torch::Tensor b,
                        c10::optional<torch::Tensor> bias,
                        c10::optional<torch::Tensor> a_scale,
                        c10::optional<torch::Tensor> b_scale,
                        bool trans_a,
                        bool trans_b,
                        int split_k) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "CUDA tensors required");
    TORCH_CHECK((a.dim() == 2 || a.dim() == 3) && (b.dim() == 2 || b.dim() == 3),
                "a and b must be 2D or 3D (batched)");
    TORCH_CHECK(a.device() == b.device(), "a and b must share device");
    const at::cuda::OptionalCUDAGuard guard(a.device());
    const auto variant = select_gemm_variant(a.scalar_type(), b.scalar_type());
    auto prepared = prepare_gemm(a, b, a_scale, b_scale, trans_a, trans_b, bias);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool use_gemv =
        is_gemv_eligible(prepared, static_cast<int>(a.element_size()),
                         static_cast<int>(b.element_size()), split_k, variant.device);
    prepared.params.allow_gemv = use_gemv;
    const int sk = resolve_split_k(prepared.params, split_k, use_gemv, variant.device);
    torch::Tensor split_ws;
    if (sk > 1) {
        split_ws = torch::empty({prepared.params.batch, sk, prepared.params.m, prepared.params.n},
                                a.options().dtype(at::kFloat));
        prepared.params.split_k = sk;
        prepared.params.split_k_buf = split_ws.data_ptr<float>();
    }
    variant.launch(prepared, stream);
    C10_CUDA_CHECK(cudaGetLastError());
    return prepared.output;
}

} // namespace gemm
} // namespace astrai
