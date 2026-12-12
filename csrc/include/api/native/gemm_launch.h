#pragma once
/* Pure host C++ launch bridge between gemm/entry.cpp and gemm/instantiations/*.cu. */
#include <cuda_runtime.h>

#include <cstdint>
#include <utility>

#include <api/native/device.h>
#include <api/native/dtype.h>
#include <api/native/gemm.h>
#include <api/native/gemm_plan.h>

namespace astrai::gemm {

enum class GemmSchedule : int {
    kMmaSync = 0,
    kTmaMma = 1,
    kSm120Mma = 2,
};

template <DType A, DType B, GemmSchedule S>
void gemm_dispatch_inst(
    const GemmParams& p, cudaStream_t stream, bool trans_a, bool trans_b, const DeviceFacts* dev);

template <DType A, DType B, GemmSchedule S>
std::pair<PlanDecision, PlanQuery>
plan_probe_inst(const GemmParams& p, bool trans_a, bool trans_b, const DeviceFacts& dev);

} // namespace astrai::gemm
