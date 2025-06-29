cmake_minimum_required(VERSION 3.22)
project(gctx LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED True)

# IMPORTANT!!!! Set CUDA architectures, 86 for RTX 3090, 90 for H100
set(CMAKE_CUDA_ARCHITECTURES 90)

find_package(CUDA REQUIRED)

include_directories(${CUDA_INCLUDE_DIRS})
link_directories(${CUDA_LIBRARY_DIRS})

find_library(CUDA_DRIVER_LIBRARY cuda PATHS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64)
if(NOT CUDA_DRIVER_LIBRARY)
    message(FATAL_ERROR "Could not find libcuda.so (CUDA driver library)")
endif()

add_library(gctx_interference SHARED interference_kernels.cu gctx.cu)

set_target_properties(gctx_interference PROPERTIES 
    POSITION_INDEPENDENT_CODE ON
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>"
)

target_link_libraries(gctx_interference PRIVATE ${CUDA_DRIVER_LIBRARY})

# add main test
add_executable(gctx_test main.cu)
target_link_libraries(gctx_test PRIVATE gctx_interference)