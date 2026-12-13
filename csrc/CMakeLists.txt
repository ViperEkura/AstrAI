# AstrAI CUDA kernels.
#
# One extension module per operator family. Everything that decides *how* a
# module is built lives next to this file, and each piece has one job:
#
#   cmake/options.cmake   language standard, build parallelism, cache, kernel filter
#   cmake/torch.cmake     the headers and import libraries from the torch tree
#   cmake/arch.cmake      target validation, the feature split, the GEMM manifest
#   cmake/win32|linux     the host compiler's flags and the link step
#   cmake/kernels.cmake   the shape of a module (output name, suffix, pool)
#
# Host bindings/validation/autograd live in pure .cpp files (never routed
# through nvcc); device kernels live in zero-Torch .cu files.

cmake_minimum_required(VERSION 3.25.2)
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

astrai_kernel_enabled(attention _build_attention)
if(_build_attention)
    astrai_kernel_module(attention
        attention/attention.cpp
        attention/varlen.cpp
        attention/cache.cpp
        attention/mla.cpp
        attention/bindings.cpp
        attention/instantiations/kv_append.cu
        attention/instantiations/mla_decode.cu
        attention/instantiations/mla_prefill_bf16.cu
        attention/instantiations/mla_prefill_fp16.cu
        attention/instantiations/mla_bwd_bf16.cu
        attention/instantiations/mla_bwd_fp16.cu
        attention/instantiations/attn_dense_bf16.cu
        attention/instantiations/attn_dense_fp16.cu
        attention/instantiations/attn_varlen_bf16.cu
        attention/instantiations/attn_varlen_fp16.cu
        attention/instantiations/attn_kvcache_hdim32_bf16.cu
        attention/instantiations/attn_kvcache_hdim32_fp16.cu
        attention/instantiations/attn_kvcache_hdim64_bf16.cu
        attention/instantiations/attn_kvcache_hdim64_fp16.cu
        attention/instantiations/attn_kvcache_hdim128_bf16.cu
        attention/instantiations/attn_kvcache_hdim128_fp16.cu
        attention/instantiations/attn_kvcache_hdim256_bf16.cu
        attention/instantiations/attn_kvcache_hdim256_fp16.cu)
endif()

astrai_kernel_enabled(rotary_emb _build_rotary_emb)
if(_build_rotary_emb)
    astrai_kernel_module(rotary_emb
        rotary_emb/entry.cpp
        rotary_emb/kernels.cu)
endif()

astrai_kernel_enabled(swiglu _build_swiglu)
if(_build_swiglu)
    astrai_kernel_module(swiglu
        swiglu/entry.cpp
        swiglu/kernels.cu)
endif()

astrai_kernel_enabled(cross_entropy _build_cross_entropy)
if(_build_cross_entropy)
    astrai_kernel_module(cross_entropy
        cross_entropy/entry.cpp
        cross_entropy/kernels.cu)
    target_link_libraries(cross_entropy PRIVATE CUDA::cublas)
endif()

astrai_kernel_enabled(gated_deltanet _build_gated_deltanet)
if(_build_gated_deltanet)
    astrai_kernel_module(gated_deltanet
        gated_deltanet/gated_deltanet_fwd.cu
        gated_deltanet/gated_deltanet_step.cu
        gated_deltanet/gated_deltanet_bwd.cu
        gated_deltanet/bindings.cpp)
endif()

astrai_kernel_enabled(newton_schulz _build_newton_schulz)
if(_build_newton_schulz)
    astrai_kernel_module(newton_schulz
        newton_schulz/entry.cpp
        newton_schulz/kernels.cu
        newton_schulz/bindings.cpp)
endif()

astrai_kernel_enabled(quantize _build_quantize)
if(_build_quantize)
    astrai_kernel_module(quantize
        quantize/entry.cpp
        quantize/kernels.cu
        quantize/bindings.cpp)
endif()

# One source set per schedule, each compiled only for the targets that can run
# it, then linked into the single `gemm` module as objects.
astrai_kernel_enabled(gemm _build_gemm)
if(_build_gemm)
    set(GEMM_BASE_SOURCES
        gemm/instantiations/bf16_bf16.cu
        gemm/instantiations/bf16_int8.cu
        gemm/instantiations/int8_int8.cu)
    set(GEMM_FP8_SOURCES
        gemm/instantiations/fp8_e4m3_fp8_e4m3.cu
        gemm/instantiations/fp8_e5m2_fp8_e5m2.cu)

    astrai_kernel_module(gemm
        gemm/entry.cpp
        gemm/bindings.cpp
        gemm/plan/planner.cpp
        gemm/plan/table.cpp)

    if(ASTRAI_MMA_BASE_ARCHES)
        astrai_gemm_objects(gemm_base MmaSync "${ASTRAI_MMA_BASE_ARCHES}" "${GEMM_BASE_SOURCES}")
    endif()
    if(ASTRAI_MMA_FP8_ARCHES)
        astrai_gemm_objects(gemm_fp8 MmaSync "${ASTRAI_MMA_FP8_ARCHES}" "${GEMM_FP8_SOURCES}")
    endif()
    if(ASTRAI_TMA_ARCHES)
        astrai_gemm_objects(gemm_tma TmaMma "${ASTRAI_TMA_ARCHES}"
            "${GEMM_BASE_SOURCES};${GEMM_FP8_SOURCES}")
    endif()
    if(ASTRAI_MX_ARCHES)
        astrai_gemm_objects(gemm_mx Sm120Mma "${ASTRAI_MX_ARCHES}" "${GEMM_FP8_SOURCES}")
    endif()
endif()
