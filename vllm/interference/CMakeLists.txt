cmake_minimum_required(VERSION 3.22)
project(interference LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED True)

# IMPORTANT!!!! Set CUDA architectures, 86 for RTX 3090, 90 for H100
set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDA REQUIRED)

include_directories(${CUDA_INCLUDE_DIRS})
link_directories(${CUDA_LIBRARY_DIRS})

add_library(interference_kernels SHARED interference_kernels.cu)

# Ensure position-independent code (PIC) is enabled for shared libraries
set_target_properties(interference_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Add the required compiler flags
target_compile_options(interference_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)