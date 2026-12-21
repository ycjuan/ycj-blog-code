cmake_minimum_required(VERSION 3.18)

# Project name
set(PROJ_NAME llm_less_decoder_gr)

# Export compile_commands.json
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Project name
project(${PROJ_NAME} LANGUAGES CXX CUDA)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set CUDA standard
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Add executable
add_executable(test_decoder_cpu main.cu)

# Set CUDA architecture
set_property(TARGET test_decoder_cpu PROPERTY CUDA_ARCHITECTURES 75)

# Include directories
target_include_directories(test_decoder_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Compiler flags
target_compile_options(test_decoder_cpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --extended-lambda>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# Set linker language to CUDA
set_target_properties(test_decoder_cpu PROPERTIES LINKER_LANGUAGE CUDA)

# Link cuBLAS
target_link_libraries(test_decoder_cpu PRIVATE CUDA::cublas)
