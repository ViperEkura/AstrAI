# Everything the modules need from the PyTorch tree: headers, import libraries
# and the Python include directory.
#
# The import library names differ per platform, so the list is built once here
# and every module links it, instead of each platform file repeating it.

if(NOT DEFINED TORCH_HOME OR TORCH_HOME STREQUAL "")
    message(FATAL_ERROR "TORCH_HOME must point at site-packages/torch")
endif()
# PYTHON_INCLUDE_DIR is optional for pure TORCH_LIBRARY modules (only used on Windows link path).
if(NOT DEFINED PY_SOABI OR PY_SOABI STREQUAL "")
    message(FATAL_ERROR "PY_SOABI (the extension suffix, e.g. cp312-win_amd64) is required")
endif()

set(TORCH_LIB_DIR "${TORCH_HOME}/lib")
set(TORCH_INCLUDE_DIRS
    "${TORCH_HOME}/include"
    "${TORCH_HOME}/include/torch/csrc/api/include")

if(WIN32)
    set(ASTRAI_EXTENSION_SUFFIX ".pyd")
    set(ASTRAI_TORCH_IMPORT_LIBS
        "${TORCH_LIB_DIR}/torch_cuda.lib"
        "${TORCH_LIB_DIR}/c10_cuda.lib"
        "${TORCH_LIB_DIR}/torch_cpu.lib"
        "${TORCH_LIB_DIR}/torch.lib"
        "${TORCH_LIB_DIR}/c10.lib")
else()
    set(ASTRAI_EXTENSION_SUFFIX ".so")
    set(ASTRAI_TORCH_IMPORT_LIBS
        "${TORCH_LIB_DIR}/libtorch_cuda.so"
        "${TORCH_LIB_DIR}/libc10_cuda.so"
        "${TORCH_LIB_DIR}/libtorch_cpu.so"
        "${TORCH_LIB_DIR}/libtorch.so"
        "${TORCH_LIB_DIR}/libc10.so")
endif()

set(ASTRAI_TORCH_LIBS ${ASTRAI_TORCH_IMPORT_LIBS} CUDA::cudart)

# Headers, libraries and PIC for one target. Called once per module rather than
# being spread over the kernel table.
set(ASTRAI_CUDA_EXTRA_INCLUDE_DIRS "")
foreach(_cuda_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(IS_DIRECTORY "${_cuda_inc}/cccl")
        list(APPEND ASTRAI_CUDA_EXTRA_INCLUDE_DIRS "${_cuda_inc}/cccl")
    endif()
endforeach()

function(astrai_link_torch target)
    target_include_directories(${target} PRIVATE
        "${ASTRAI_INCLUDE_DIR}"
        "${ASTRAI_GENERATED_DIR}"
        ${TORCH_INCLUDE_DIRS})
    if(ASTRAI_CUDA_EXTRA_INCLUDE_DIRS)
        target_include_directories(${target} SYSTEM PRIVATE
            ${ASTRAI_CUDA_EXTRA_INCLUDE_DIRS})
    endif()
    target_link_libraries(${target} PRIVATE ${ASTRAI_TORCH_LIBS})
endfunction()
