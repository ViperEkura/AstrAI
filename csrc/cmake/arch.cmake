# CUDA targets: normalisation, a buildable check, the feature split, and the
# manifest the GEMM sources include.
#
# The manifest is part of the contract: csrc/gemm/plan reads
# generated/gemm_build.h to know which kernel families this build produced, so
# the file name, the macros and the CudaTarget rows all have to stay as they are.

if(NOT DEFINED ASTRAI_CUDA_ARCH AND DEFINED ENV{ASTRAI_CUDA_ARCH})
    set(ASTRAI_CUDA_ARCH "$ENV{ASTRAI_CUDA_ARCH}")
endif()

set(ASTRAI_CUDA_ARCH_LIST "")
set(ASTRAI_CUDA_PTX_ARCHES "")
if(ASTRAI_CUDA_ARCH)
    string(REPLACE ";" " " _arch_tokens "${ASTRAI_CUDA_ARCH}")
    string(REPLACE "," " " _arch_tokens "${_arch_tokens}")
    separate_arguments(_raw_tokens NATIVE_COMMAND "${_arch_tokens}")
    foreach(tok IN LISTS _raw_tokens)
        if(tok MATCHES "^([0-9]+(a|f)?)\\+[Pp][Tt][Xx]$")
            set(_base "${CMAKE_MATCH_1}")
            list(APPEND ASTRAI_CUDA_ARCH_LIST "${_base}")
            list(APPEND ASTRAI_CUDA_PTX_ARCHES "${_base}")
        else()
            list(APPEND ASTRAI_CUDA_ARCH_LIST "${tok}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES ASTRAI_CUDA_ARCH_LIST)
    list(REMOVE_DUPLICATES ASTRAI_CUDA_PTX_ARCHES)
endif()

# "120a" is a compute capability plus a feature suffix, never a CC on its own.
function(astrai_arch_number token out)
    if(NOT token MATCHES "^([0-9]+)(a|f)?$")
        message(FATAL_ERROR "Invalid CUDA target '${token}': expected CC digits with optional a/f")
    endif()
    set(${out} "${CMAKE_MATCH_1}" PARENT_SCOPE)
endfunction()

# Compile one throwaway kernel per target so an unsupported architecture fails
# here, with a readable message, instead of inside a module build.
set(_probe_dir "${CMAKE_CURRENT_BINARY_DIR}/arch_probe/${CMAKE_CUDA_COMPILER_VERSION}")
file(MAKE_DIRECTORY "${_probe_dir}")
file(WRITE "${_probe_dir}/probe.cu" "__global__ void probe() {}\n")
foreach(token IN LISTS ASTRAI_CUDA_ARCH_LIST)
    astrai_arch_number("${token}" cc)
    if(cc LESS 80)
        message(FATAL_ERROR "AstrAI CUDA kernels require SM80 or newer: ${token}")
    endif()
    if(NOT EXISTS "${_probe_dir}/${token}.o")
        execute_process(
            COMMAND "${CMAKE_CUDA_COMPILER}" -c "${_probe_dir}/probe.cu"
                "--generate-code=arch=compute_${token},code=sm_${token}"
                -o "${_probe_dir}/${token}.o"
            RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_QUIET)
        if(NOT status EQUAL 0)
            message(FATAL_ERROR
                "CUDA ${CMAKE_CUDA_COMPILER_VERSION} cannot build ${token}:\n${error}")
        endif()
    endif()
endforeach()

# The modules name their own gencode, so an implicit baseline image would be
# dead weight in every fatbin.
set(CMAKE_CUDA_ARCHITECTURES OFF CACHE STRING "Managed by ASTRAI_CUDA_ARCH" FORCE)

# Emit SASS-only for intermediate targets and embed PTX only on the highest
# generic target (plus any explicit +PTX targets, or the sole target when all
# targets carry an arch-specific 'a' suffix).
function(astrai_target_arches target)
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES OFF)
    set(_ptx_default "")
    set(_ptx_default_cc -1)
    set(_fallback_last "")
    foreach(token IN LISTS ARGN)
        set(_fallback_last "${token}")
        if(token MATCHES "^([0-9]+)(f)?$")
            set(_cc "${CMAKE_MATCH_1}")
            if(_cc GREATER _ptx_default_cc)
                set(_ptx_default_cc "${_cc}")
                set(_ptx_default "${token}")
            endif()
        endif()
    endforeach()
    if(_ptx_default STREQUAL "")
        set(_ptx_default "${_fallback_last}")
    endif()
    foreach(token IN LISTS ARGN)
        list(FIND ASTRAI_CUDA_PTX_ARCHES "${token}" _explicit_ptx)
        if(token STREQUAL _ptx_default OR NOT _explicit_ptx EQUAL -1)
            set(_code "[sm_${token},compute_${token}]")
        else()
            set(_code "sm_${token}")
        endif()
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_${token},code=${_code}>")
    endforeach()
endfunction()

# Which kernel families each requested target can actually run.
# SM90+ targets ride TmaMma (which already instantiates the cp.async fallback),
# so MmaSync only compiles for pre-TMA architectures (< 90).
set(ASTRAI_FP8_ARCHES "")
set(ASTRAI_TMA_ARCHES "")
set(ASTRAI_MX_ARCHES "")
set(ASTRAI_MMA_BASE_ARCHES "")
set(ASTRAI_MMA_FP8_ARCHES "")
foreach(token IN LISTS ASTRAI_CUDA_ARCH_LIST)
    astrai_arch_number("${token}" cc)
    if(cc GREATER_EQUAL 89)
        list(APPEND ASTRAI_FP8_ARCHES "${token}")
    endif()
    if(cc GREATER_EQUAL 90)
        list(APPEND ASTRAI_TMA_ARCHES "${token}")
    else()
        list(APPEND ASTRAI_MMA_BASE_ARCHES "${token}")
        if(cc GREATER_EQUAL 89)
            list(APPEND ASTRAI_MMA_FP8_ARCHES "${token}")
        endif()
    endif()
    if(token MATCHES "^120(a|f)$")
        list(APPEND ASTRAI_MX_ARCHES "${token}")
    endif()
endforeach()

file(MAKE_DIRECTORY "${ASTRAI_GENERATED_DIR}")
set(_manifest "${ASTRAI_GENERATED_DIR}/gemm_build.h")
file(WRITE "${_manifest}" "#pragma once\n#include <utils/arch.h>\n")
foreach(feature FP8 TMA MX MMA_BASE MMA_FP8)
    if(ASTRAI_${feature}_ARCHES)
        file(APPEND "${_manifest}" "#define ASTRAI_BUILD_${feature} 1\n")
    else()
        file(APPEND "${_manifest}" "#define ASTRAI_BUILD_${feature} 0\n")
    endif()
endforeach()
file(APPEND "${_manifest}" "namespace astrai::gemm::build {\n")

function(astrai_manifest_targets name)
    set(rows "")
    foreach(token IN LISTS ARGN)
        string(REGEX MATCH "^([0-9]+)(a|f)?$" match "${token}")
        set(cc "${CMAKE_MATCH_1}")
        set(feature "${CMAKE_MATCH_2}")
        if(feature)
            string(APPEND rows "{${cc}, '${feature}'},")
        else()
            string(APPEND rows "{${cc}, 0},")
        endif()
    endforeach()
    if(NOT rows)
        set(rows "{0, 0}")
    endif()
    file(APPEND "${_manifest}" "inline constexpr CudaTarget k${name}[] = {${rows}};\n")
endfunction()

astrai_manifest_targets(Base ${ASTRAI_CUDA_ARCH_LIST})
astrai_manifest_targets(Fp8 ${ASTRAI_FP8_ARCHES})
astrai_manifest_targets(Tma ${ASTRAI_TMA_ARCHES})
astrai_manifest_targets(Mx ${ASTRAI_MX_ARCHES})
file(APPEND "${_manifest}"
    "inline constexpr const char* kTargets = \"${ASTRAI_CUDA_ARCH_LIST}\";\n}\n")
