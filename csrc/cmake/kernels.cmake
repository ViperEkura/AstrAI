# The shape of a kernel target, in one place.
#
# A module is a Python extension: _C_<name>.pyd/.so dropped straight into
# astrai/extension, compiled for every target the build requested, tagged with
# TORCH_EXTENSION_NAME so pybind11 names the module after its file. Object
# libraries (the GEMM schedule variants, the quantize entry) get the same
# treatment minus the rename and the output directory.

# Gate CUDA compiles through their own pool when the generator has one.
#
# The pool is what makes the limit hold even when the job count comes from
# outside this file: someone running `cmake --build -j 32` on a desktop still
# compiles at most ASTRAI_JOBS units at a time, so the machine stays usable and
# the thermals stay sane. A release build compiles the same sources once per
# architecture, which is where an unpooled `-j 32` turns into swapping.
#
# ASTRAI_FULL_SPEED deliberately drops the pool: the caller has said the machine
# is theirs to saturate.
set(ASTRAI_COMPILE_POOL "")
if(NOT ASTRAI_FULL_SPEED AND CMAKE_GENERATOR MATCHES "Ninja")
    set_property(GLOBAL PROPERTY JOB_POOLS astrai_cuda=${ASTRAI_JOBS})
    set(ASTRAI_COMPILE_POOL astrai_cuda)
endif()

# Device-side options. Host-side ones come from the platform file, because what
# "optimize the host pass" means differs per compiler.
function(astrai_cuda_device_options target)
    set(_ptxas "--ptxas-options=-O3")
    if(ASTRAI_PTXAS_VERBOSE)
        set(_ptxas "--ptxas-options=-O3,-v")
    endif()
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization>"
        "$<$<COMPILE_LANGUAGE:CUDA>:${_ptxas}>"
        # --compress-all belongs to the fatbin tool, so it rides -Xfatbin.
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--compress-all>")
    if(ASTRAI_PTXAS_THREADS GREATER 0)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--threads=${ASTRAI_PTXAS_THREADS}>")
    endif()
    if(ASTRAI_COMPILE_POOL)
        set_target_properties(${target} PROPERTIES
            JOB_POOL_COMPILE "${ASTRAI_COMPILE_POOL}")
    endif()
    astrai_platform_compile_options(${target})
endfunction()

function(_astrai_setup_object name arches)
    add_library(${name} OBJECT ${ARGN})
    astrai_link_torch(${name})
    astrai_cuda_device_options(${name})
    astrai_target_arches(${name} ${arches})
endfunction()

function(astrai_kernel_object name)
    _astrai_setup_object(${name} "${ASTRAI_CUDA_ARCH_LIST}" ${ARGN})
endfunction()

function(astrai_kernel_module name)
    add_library(${name} MODULE ${ARGN})
    astrai_link_torch(${name})
    astrai_cuda_device_options(${name})
    astrai_target_arches(${name} ${ASTRAI_CUDA_ARCH_LIST})
    target_compile_definitions(${name} PRIVATE TORCH_EXTENSION_NAME=_C_${name})
    astrai_platform_link_options(${name})
    set_target_properties(${name} PROPERTIES
        PREFIX ""
        OUTPUT_NAME "_C_${name}"
        SUFFIX ".${PY_SOABI}${ASTRAI_EXTENSION_SUFFIX}"
        LIBRARY_OUTPUT_DIRECTORY "${ASTRAI_KERNEL_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY "${ASTRAI_KERNEL_OUTPUT_DIRECTORY}")
endfunction()

# One GEMM schedule compiled for a subset of the targets, linked into `gemm` as
# objects so the entry point stays a single module.
function(astrai_gemm_objects name schedule arches sources)
    _astrai_setup_object(${name} "${arches}" ${sources})
    target_compile_definitions(${name} PRIVATE ASTRAI_GEMM_SCHEDULE=${schedule})
    target_sources(gemm PRIVATE $<TARGET_OBJECTS:${name}>)
endfunction()
