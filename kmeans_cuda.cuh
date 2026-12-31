//
// Created by ricca on 24/12/2026.
//

#ifndef K_MEANS_FINAL_KMEANS_CUDA_CUH
#define K_MEANS_FINAL_KMEANS_CUDA_CUH
#pragma once

#include "kmeans_common.hpp"
#include <cstdint>
#include <vector>

struct CudaTransferStats {
    double h2d_ms = 0.0; // Host to Device (points and centroids copy)
    double transpose_ms = 0.0; // AoS to SoA (only on GPU)
    double d2h_ms = 0.0; // Device to Host (final labels and centroids copy)
};

KMeansResult kmeans_cuda_naive(
    const Dataset& ds,
    const std::vector<float>& init_centroids,
    uint32_t K,
    int max_iters,
    bool early_exit,
    int block_size = 256,
    CudaTransferStats* transfer_stats = nullptr);

KMeansResult kmeans_cuda_soa(
    const Dataset& ds,
    const std::vector<float>& init_centroids,
    uint32_t K,
    int max_iters,
    bool early_exit,
    int block_size = 256,
    CudaTransferStats* transfer_stats = nullptr);

KMeansResult kmeans_cuda_soa_shared_memory(
    const Dataset& ds,
    const std::vector<float>& init_centroids,
    uint32_t K,
    int max_iters,
    bool early_exit,
    int block_size = 256,
    CudaTransferStats* transfer_stats = nullptr);
#endif //K_MEANS_FINAL_KMEANS_CUDA_CUH