cmake_minimum_required(VERSION 3.22)
project(k_means_final LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ENABLE_CUDA "If nvcc is available, enables CUDA backend" ON)

add_executable(k_means_final main.cpp
        kmeans_common.hpp
        kmeans_seq.hpp
        kmeans_seq.cpp
        kmeans_cuda.cuh
        kmeans_cuda.cu)

# Avoids that nvcc doesn't allow C++ flags
target_compile_options(k_means_final PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CXX>:-march=native>
)

if(ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)

    if(CMAKE_CUDA_COMPILER)
        message(STATUS "CUDA founded (${CMAKE_CUDA_COMPILER}): kmeans_cuda.cu running")

        # Default 75 (T4 su Colab)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 75)
        endif()

        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)

        target_sources(k_means_final PRIVATE kmeans_cuda.cu)
        target_compile_definitions(k_means_final PRIVATE USE_CUDA)
        target_compile_options(k_means_final PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-O3>
                $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>
        )
    else()
        message(STATUS "CUDA doesn't find: build only CPU")
    endif()
else()
    message(STATUS "ENABLE_CUDA=OFF: build only CPU")
endif()

