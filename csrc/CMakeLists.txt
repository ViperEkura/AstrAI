# AstrAI CUDA kernels.
#
# One extension module per operator family. Everything that decides *how* a
# module is built lives next to this file, and each piece has one job:
#
#   cmake/options.cmake   language standard, build parallelism, ptxas verbosity
#   cmake/torch.cmake     the headers and import libraries from the torch tree
#   cmake/arch.cmake      target validation, the feature split, the GEMM manifest
#   cmake/win32|linux     the host compiler's flags and the link step
#   cmake/kernels.cmake   the shape of a module (output name, suffix, pool)
#
# What is left here is the list of what to build.

cmake_minimum_required(VERSION 3.21)
project(astrai_kernels LANGUAGES CXX CUDA)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

set(ASTRAI_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(ASTRAI_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(ASTRAI_KERNEL_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../astrai/extension"
    CACHE PATH "Directory for the compiled AstrAI extension modules")

find_package(CUDAToolkit REQUIRED)

include(options)
include(arch)

if(NOT ASTRAI_CUDA_ARCH_LIST)
    message(STATUS "ASTRAI_CUDA_ARCH is unset: no CUDA kernel targets are built")
    return()
endif()

include(torch)
if(WIN32)
    include(windows)
else()
    include(linux)
endif()
include(kernels)

# -- operator families ------------------------------------------------------

astrai_kernel_module(attention
    attention/attention.cu
    attention/varlen.cu
    attention/cache.cu
    attention/bindings.cu)

astrai_kernel_module(rotary_emb rotary_emb.cu)
astrai_kernel_module(swiglu swiglu.cu)
astrai_kernel_module(cross_entropy cross_entropy.cu)
target_link_libraries(cross_entropy PRIVATE CUDA::cublas)

astrai_kernel_module(gated_deltanet
    gated_deltanet/gated_deltanet_fwd.cu
    gated_deltanet/gated_deltanet_step.cu
    gated_deltanet/gated_deltanet_bwd.cu
    gated_deltanet/bindings.cu)

astrai_kernel_module(mla
    mla/mla_step.cu
    mla/bindings.cu)

astrai_kernel_module(newton_schulz
    newton_schulz/entry.cu
    newton_schulz/kernels.cu
    newton_schulz/bindings.cu)

astrai_kernel_object(quantize_entry quantize/entry.cu)
astrai_kernel_module(quantize
    quantize/bindings.cu
    $<TARGET_OBJECTS:quantize_entry>)

# -- GEMM -------------------------------------------------------------------
#
# One source set per schedule, each compiled only for the targets that can run
# it, then linked into the single `gemm` module as objects.

set(GEMM_BASE_SOURCES
    gemm/instantiations/bf16_bf16.cu
    gemm/instantiations/bf16_int8.cu
    gemm/instantiations/int8_int8.cu)
set(GEMM_FP8_SOURCES
    gemm/instantiations/fp8_e4m3_fp8_e4m3.cu
    gemm/instantiations/fp8_e5m2_fp8_e5m2.cu)

astrai_kernel_module(gemm
    gemm/entry.cu
    gemm/bindings.cu
    gemm/plan/planner.cpp
    gemm/plan/table.cpp
    gemm/plan/builtin.cpp)

astrai_gemm_objects(gemm_base MmaSync "${ASTRAI_CUDA_ARCH_LIST}" "${GEMM_BASE_SOURCES}")
if(ASTRAI_FP8_ARCHES)
    astrai_gemm_objects(gemm_fp8 MmaSync "${ASTRAI_FP8_ARCHES}" "${GEMM_FP8_SOURCES}")
endif()
if(ASTRAI_TMA_ARCHES)
    astrai_gemm_objects(gemm_tma TmaMma "${ASTRAI_TMA_ARCHES}"
        "${GEMM_BASE_SOURCES};${GEMM_FP8_SOURCES}")
endif()
if(ASTRAI_MX_ARCHES)
    astrai_gemm_objects(gemm_mx Sm120Mma "${ASTRAI_MX_ARCHES}" "${GEMM_FP8_SOURCES}")
endif()
