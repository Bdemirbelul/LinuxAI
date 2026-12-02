cmake_minimum_required(VERSION 3.31)
project(linuxai_native LANGUAGES CXX CUDA)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

add_library(linuxai_kernels SHARED src/matmul.cu src/ops.cu src/memory.cu)
target_include_directories(linuxai_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(linuxai_kernels PRIVATE cxx_std_17 cuda_std_17)

# Leave nvcc's host-compiler gate enabled. Do not add
# -allow-unsupported-compiler or --allow-unsupported-compiler.
set_target_properties(linuxai_kernels PROPERTIES
    CUDA_RUNTIME_LIBRARY Shared
    OUTPUT_NAME linuxai_kernels
)

find_package(CUDAToolkit REQUIRED)
add_executable(gemm_bench bench/gemm_bench.cu)
target_link_libraries(gemm_bench PRIVATE CUDA::cublas)
set_target_properties(gemm_bench PROPERTIES CUDA_ARCHITECTURES 120 CUDA_RUNTIME_LIBRARY Shared)

add_executable(native_train_step src/train_entry.cu)
target_include_directories(native_train_step PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(native_train_step PRIVATE linuxai_kernels)
set_target_properties(native_train_step PROPERTIES CUDA_ARCHITECTURES 120 CUDA_RUNTIME_LIBRARY Shared)
