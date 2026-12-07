set(ASTRAI_EXTENSION_SUFFIX ".pyd")
set(TORCH_LIBS
    "${TORCH_LIB_DIR}/torch_python.lib"
    "${TORCH_LIB_DIR}/torch_cuda.lib"
    "${TORCH_LIB_DIR}/c10_cuda.lib"
    "${TORCH_LIB_DIR}/torch_cpu.lib"
    "${TORCH_LIB_DIR}/torch.lib"
    "${TORCH_LIB_DIR}/c10.lib"
    CUDA::cudart)

function(astrai_platform_compile_options target)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:/O2>"
        # MSVC leaves __cplusplus at 199711L without /Zc:__cplusplus, which
        # drops CUtensorMap's alignas(128) in cuda.h down to 8B and causes
        # cudaErrorMisalignedAddress on cp.async.bulk.tensor.
        "$<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>"
        # CCCL (CUDA >= 13) rejects the traditional MSVC preprocessor outright.
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/permissive->")
endfunction()

function(astrai_platform_link_options target)
    # PyTorch's Windows import libraries reference pythonXY.lib via /DEFAULTLIB.
    # setup.py passes Python's Include directory; the matching import library
    # lives in its sibling libs directory.
    get_filename_component(PYTHON_ROOT_DIR "${PYTHON_INCLUDE_DIR}" DIRECTORY)
    target_link_directories(${target} PRIVATE "${PYTHON_ROOT_DIR}/libs")
endfunction()

# GEMM planner sources are ordinary C++; their headers contain no CUDA/PTX.
