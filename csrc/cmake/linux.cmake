# GCC/Clang as the host compiler.
#
# nvcc's -O covers the device pass only, so the host pass keeps its own flags.
# The extensions link against torch's shared objects from the wheel, so they need
# an rpath that survives relocation.

function(astrai_platform_compile_options target)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-funroll-loops>")
endfunction()

function(astrai_platform_link_options target)
    target_link_options(${target} PRIVATE "-Wl,-rpath,${TORCH_LIB_DIR}")
endfunction()
