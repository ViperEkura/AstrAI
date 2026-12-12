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
# peaking around 1.5 GB of RAM each. Filling every core with them costs little
# wall clock and makes the machine unusable while it runs (a desktop at 90 C, a
# box that starts swapping). So the default leaves room:
#
#   jobs    = min((cores - 2) / ptxas threads, memory / per-unit, MAX_JOBS)
#   threads = ASTRAI_PTXAS_THREADS
#
# On a 24-core / 32 GB box that is 8 processes x 2 ptxas threads = 16 of 24
# threads, with two cores always free.
#
# ASTRAI_FULL_SPEED=ON (or BUILD_FULL_SPEED=1) turns that around: one process per
# core, one ptxas thread each, no job pool and no reservation. Use it on a build
# server or when nobody needs the desktop, not on a laptop someone is typing on.
include(ProcessorCount)
ProcessorCount(_astrai_cpus)

cmake_host_system_information(RESULT _astrai_mem_mb QUERY TOTAL_PHYSICAL_MEMORY)

if(DEFINED ENV{BUILD_FULL_SPEED} AND NOT "$ENV{BUILD_FULL_SPEED}" STREQUAL "")
    if("$ENV{BUILD_FULL_SPEED}" MATCHES "^(1|[Oo][Nn]|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss])$")
        set(_astrai_full_speed_default ON)
    else()
        set(_astrai_full_speed_default OFF)
    endif()
else()
    set(_astrai_full_speed_default OFF)
endif()

option(ASTRAI_FULL_SPEED
    "Use every core and reserve nothing for the desktop" ${_astrai_full_speed_default})
set(ASTRAI_MAX_JOBS 8 CACHE STRING
    "Upper bound on concurrent compile processes (0 = no bound)")
set(ASTRAI_CUDA_UNIT_MEMORY_MB 1536 CACHE STRING
    "Memory a CUDA translation unit is assumed to need, in MB")

# One process per core saturates the machine on its own, so the thread count per
# process drops to one unless the caller asks otherwise. The conservative mode
# keeps two threads per process, which is what fits the cores it does not use.
if(ASTRAI_FULL_SPEED)
    set(_astrai_threads_default 1)
else()
    set(_astrai_threads_default 2)
endif()
set(ASTRAI_PTXAS_THREADS ${_astrai_threads_default} CACHE STRING
    "ptxas worker threads per compile (0 = let nvcc decide)")

if(ASTRAI_FULL_SPEED)
    set(_astrai_default "${_astrai_cpus}")
    set(_astrai_cpu_bound "${_astrai_cpus}")
    set(_astrai_mem_bound "${_astrai_cpus}")
    set(_astrai_mode "full speed")
else()
    set(_astrai_mode "reserving 2 cores")
    math(EXPR _astrai_cpu_threads "${_astrai_cpus} - 2")
    if(_astrai_cpu_threads LESS 1)
        set(_astrai_cpu_threads 1)
    endif()
    # Two cores stay free for the desktop, and each process's ptxas threads come
    # out of that budget, so the process count follows from the thread budget
    # rather than the other way round.
    if(ASTRAI_PTXAS_THREADS GREATER 0)
        math(EXPR _astrai_cpu_bound "${_astrai_cpu_threads} / ${ASTRAI_PTXAS_THREADS}")
    else()
        set(_astrai_cpu_bound "${_astrai_cpu_threads}")
    endif()
    if(_astrai_cpu_bound LESS 1)
        set(_astrai_cpu_bound 1)
    endif()
    math(EXPR _astrai_mem_bound "${_astrai_mem_mb} / ${ASTRAI_CUDA_UNIT_MEMORY_MB}")
    if(_astrai_mem_bound LESS 1)
        set(_astrai_mem_bound 1)
    endif()

    set(_astrai_default "${_astrai_cpu_bound}")
    if(_astrai_mem_bound LESS _astrai_default)
        set(_astrai_default "${_astrai_mem_bound}")
    endif()
    if(ASTRAI_MAX_JOBS GREATER 0 AND _astrai_default GREATER ASTRAI_MAX_JOBS)
        set(_astrai_default "${ASTRAI_MAX_JOBS}")
    endif()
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
