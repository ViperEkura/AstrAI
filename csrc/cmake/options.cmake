# Language standard, build parallelism and the options that steer them.
#
# Language standard: pin it, do not inherit it. nvcc falls back to the host
# compiler's default, which on MSVC is C++14, so a dropped CMAKE_CUDA_STANDARD
# silently downgrades every .cu in the tree. REQUIRED turns that into a
# configure error instead.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Every target is a Python extension module, and the tools want a JSON database.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Parallelism.
#
# A CUDA translation unit is a heavy process: nvcc plus its own ptxas workers,
# peaking around 2 GB of RAM each on modern architectures. The default scales
# smoothly from 32 GB desktops to 512 GB build servers by bounding both CPU
# headroom and physical memory:
#
#   reserve_cores = max(2, cores / 8)
#   thread_budget = max(1, cores - reserve_cores)
#   usable_mem_mb = max(total_mem_mb - 8192, total_mem_mb / 2)
#   jobs          = min(thread_budget / base_threads, usable_mem_mb / 2048, MAX_JOBS)
#   threads       = clamp(thread_budget / jobs, 2, 4)
#
# On a 24-core / 32 GB desktop that yields 10 processes x 2 threads = 20 of 24
# (leaving ~12 GB RAM and 4 threads for desktop responsiveness). On a 128-core /
# 512 GB server it yields 32 processes x 3 threads = 96 of 128 so all CUDA
# translation units start immediately without queueing.
#
# Set BUILD_PARALLEL (or CMAKE_BUILD_PARALLEL_LEVEL) to override the job count.
include(ProcessorCount)
ProcessorCount(_astrai_cpus)
if(NOT _astrai_cpus OR _astrai_cpus LESS 1)
    set(_astrai_cpus 4)
endif()

cmake_host_system_information(RESULT _astrai_mem_mb QUERY TOTAL_PHYSICAL_MEMORY)

set(ASTRAI_MAX_JOBS 32 CACHE STRING
    "Upper bound on concurrent compile processes (0 = no bound)")
set(ASTRAI_CUDA_UNIT_MEMORY_MB 2048 CACHE STRING
    "Memory a CUDA translation unit is assumed to need, in MB")

math(EXPR _astrai_reserve_cores "${_astrai_cpus} / 8")
if(_astrai_reserve_cores LESS 2)
    set(_astrai_reserve_cores 2)
endif()
set(_astrai_mode "reserving ${_astrai_reserve_cores} cores")
math(EXPR _astrai_thread_budget "${_astrai_cpus} - ${_astrai_reserve_cores}")
if(_astrai_thread_budget LESS 1)
    set(_astrai_thread_budget 1)
endif()
# Reserve up to 8 GB (at most half of RAM) so desktops stay responsive.
math(EXPR _astrai_mem_minus_reserve "${_astrai_mem_mb} - 8192")
math(EXPR _astrai_mem_half "${_astrai_mem_mb} / 2")
if(_astrai_mem_minus_reserve GREATER _astrai_mem_half)
    set(_astrai_usable_mem_mb "${_astrai_mem_minus_reserve}")
else()
    set(_astrai_usable_mem_mb "${_astrai_mem_half}")
endif()
set(_astrai_base_threads 2)

if(DEFINED ASTRAI_PTXAS_THREADS AND ASTRAI_PTXAS_THREADS GREATER 0)
    set(_astrai_div_threads "${ASTRAI_PTXAS_THREADS}")
else()
    set(_astrai_div_threads "${_astrai_base_threads}")
endif()

math(EXPR _astrai_cpu_bound "${_astrai_thread_budget} / ${_astrai_div_threads}")
if(_astrai_cpu_bound LESS 1)
    set(_astrai_cpu_bound 1)
endif()

set(_astrai_default "${_astrai_cpu_bound}")
if(_astrai_mem_mb GREATER 0 AND ASTRAI_CUDA_UNIT_MEMORY_MB GREATER 0)
    math(EXPR _astrai_mem_bound "${_astrai_usable_mem_mb} / ${ASTRAI_CUDA_UNIT_MEMORY_MB}")
    if(_astrai_mem_bound LESS 1)
        set(_astrai_mem_bound 1)
    endif()
    if(_astrai_mem_bound LESS _astrai_default)
        set(_astrai_default "${_astrai_mem_bound}")
    endif()
endif()
if(ASTRAI_MAX_JOBS GREATER 0 AND _astrai_default GREATER ASTRAI_MAX_JOBS)
    set(_astrai_default "${ASTRAI_MAX_JOBS}")
endif()

# An explicit job count still wins: the CI sets BUILD_PARALLEL because a
# multi-architecture wheel costs far more per unit than a single-target build.
set(_astrai_parallel "")
foreach(_candidate BUILD_PARALLEL CMAKE_BUILD_PARALLEL_LEVEL)
    if(DEFINED ENV{${_candidate}} AND NOT "$ENV{${_candidate}}" STREQUAL "")
        if("$ENV{${_candidate}}" MATCHES "^[0-9]+$" AND NOT "$ENV{${_candidate}}" EQUAL 0)
            set(_astrai_parallel "$ENV{${_candidate}}")
            break()
        else()
            message(WARNING
                "Ignoring ${_candidate}='$ENV{${_candidate}}': expected a positive integer")
        endif()
    endif()
endforeach()
if(_astrai_parallel STREQUAL "")
    set(_astrai_parallel "${_astrai_default}")
endif()

set(ASTRAI_JOBS "${_astrai_parallel}" CACHE STRING "Concurrent compile processes")

# Give spare cores within the thread budget to nvcc --threads (capped at 4),
# while keeping a floor of 2 (or 1 when an explicit BUILD_PARALLEL exceeds budget/2).
math(EXPR _astrai_threads_default "${_astrai_thread_budget} / ${ASTRAI_JOBS}")
if(_astrai_threads_default LESS _astrai_base_threads)
    set(_astrai_threads_default "${_astrai_base_threads}")
endif()
if(_astrai_threads_default GREATER 4)
    set(_astrai_threads_default 4)
endif()
set(ASTRAI_PTXAS_THREADS ${_astrai_threads_default} CACHE STRING
    "ptxas worker threads per compile (0 = let nvcc decide)")

math(EXPR _astrai_thread_demand "${ASTRAI_JOBS} * ${ASTRAI_PTXAS_THREADS}")
message(STATUS
    "AstrAI build (${_astrai_mode}): ${ASTRAI_JOBS} compile process(es) x "
    "${ASTRAI_PTXAS_THREADS} ptxas thread(s) = ${_astrai_thread_demand} of "
    "${_astrai_cpus} threads")

option(ASTRAI_PTXAS_VERBOSE
    "Print ptxas register and shared-memory usage for every kernel" OFF)

# Optional compiler cache (sccache / ccache) for fast cross-branch and multi-arch rebuilds.
if(DEFINED ENV{ASTRAI_NO_CCACHE} AND NOT "$ENV{ASTRAI_NO_CCACHE}" STREQUAL "")
    set(_astrai_use_ccache_default OFF)
else()
    set(_astrai_use_ccache_default ON)
endif()
option(ASTRAI_USE_CCACHE "Use sccache or ccache when available" ${_astrai_use_ccache_default})

if(ASTRAI_USE_CCACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER AND NOT CMAKE_CUDA_COMPILER_LAUNCHER)
    find_program(_astrai_compiler_cache NAMES sccache ccache)
    if(_astrai_compiler_cache)
        set(CMAKE_CXX_COMPILER_LAUNCHER "${_astrai_compiler_cache}")
        set(CMAKE_CUDA_COMPILER_LAUNCHER "${_astrai_compiler_cache}")
        message(STATUS "AstrAI build cache: ${_astrai_compiler_cache}")
    endif()
endif()

# Optional kernel subset filter (e.g. ASTRAI_KERNELS="cross_entropy;rotary_emb;swiglu").
if(NOT DEFINED ASTRAI_KERNELS AND DEFINED ENV{ASTRAI_KERNELS})
    set(ASTRAI_KERNELS "$ENV{ASTRAI_KERNELS}")
endif()
set(ASTRAI_KERNELS "${ASTRAI_KERNELS}" CACHE STRING
    "Semicolon/comma-separated kernel subset to build (empty or 'all' builds every module)")

set(_astrai_kernel_filter "")
if(ASTRAI_KERNELS AND NOT ASTRAI_KERNELS STREQUAL "all")
    string(REPLACE ";" " " _kf "${ASTRAI_KERNELS}")
    string(REPLACE "," " " _kf "${_kf}")
    separate_arguments(_astrai_kernel_filter NATIVE_COMMAND "${_kf}")
    list(REMOVE_DUPLICATES _astrai_kernel_filter)
    message(STATUS "AstrAI kernel subset: ${_astrai_kernel_filter}")
endif()

function(astrai_kernel_enabled name out_var)
    if(NOT _astrai_kernel_filter)
        set(${out_var} TRUE PARENT_SCOPE)
        return()
    endif()
    list(FIND _astrai_kernel_filter "${name}" _idx)
    if(NOT _idx EQUAL -1)
        set(${out_var} TRUE PARENT_SCOPE)
    else()
        set(${out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()
