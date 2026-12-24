cmake_minimum_required(VERSION 3.22)
project(k_means_final)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_options(-O3 -march=native)

add_executable(k_means_final main.cpp
        kmeans_common.hpp
        kmeans_seq.hpp
        kmeans_seq.cpp)
