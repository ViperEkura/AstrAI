# MSVC as the host compiler.
#
# CCCL (CUDA >= 13) rejects the traditional MSVC preprocessor outright, so
# /Zc:preprocessor is not optional for CUDA.
#
# /Zc:__cplusplus is deliberately NOT set, although it would make the standard
# macros honest (MSVC reports __cplusplus as 199711L even under /std:c++20). It is
# not a cosmetic switch here: cuda.h only declares its 128-byte alignment on
# CUtensorMap when __cplusplus tells the truth, and MSVC then rejects those
# kernel parameters in the GEMM entry — measured on 19.52 with CUDA 13.4:
#
#   error C2719: "tma_a": a 128-byte aligned formal parameter will not be aligned
#
# That fails gemm/entry.cu and every GEMM instantiation. memory/tma.cuh therefore
# carries the descriptor in an alignas(64) struct and asserts that contract, which
# compiles under the default __cplusplus and needs no flag. Nothing in this tree
# tests __cplusplus itself, so reporting the lie costs nothing.
#
# Host-side optimisation stays explicit: nvcc's own -O covers the device pass and
# leaves cl.exe at its default otherwise.

function(astrai_platform_compile_options target)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:/O2>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/permissive->")
endfunction()

function(astrai_platform_link_options target)
    # PyTorch's Windows import libraries reference pythonXY.lib through
    # /DEFAULTLIB, so the linker has to be able to find it.
    get_filename_component(_python_root "${PYTHON_INCLUDE_DIR}" DIRECTORY)
    target_link_directories(${target} PRIVATE "${_python_root}/libs")
endfunction()
