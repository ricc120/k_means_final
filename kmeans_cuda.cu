//
// Created by ricca on 24/12/2026.
//
#include "kmeans_cuda.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

// CUDA MACRO for error checking
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        const cudaError_t err_ = (call);                                       \
        if (err_ != cudaSuccess) {                                             \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << " -> " << cudaGetErrorString(err_) << "\n";           \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace {
    double compute_sse(const Dataset& ds, const std::vector<float>& centroids, const std::vector<int>& labels) {
        const uint32_t N = ds.N;
        const uint32_t D = ds.D;
        double sse = 0.0;

        for (uint32_t i = 0; i < N; ++i) {
            const float* p = &ds.points[static_cast<std::size_t>(i) * D];
            const float* c = &centroids[static_cast<std::size_t>(labels[i]) * D];
            double dist2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const double diff = static_cast<double>(p[d]) - static_cast<double>(c[d]);
                dist2 += diff * diff;
            }
            sse += dist2;
        }
        return sse;
    }
}

// First kernel (layout AoS: points[idx * D + d])
__global__ void assign_clusters_kernel(
    const float* __restrict__ d_points,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    int* __restrict__ d_changed,
    uint32_t N,
    uint32_t D,
    uint32_t K)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const std::size_t p_base = static_cast<std::size_t>(idx) * D;

    // Avoids first comparison dist < FLT_MAX (also the <cfloat> import)
    float best_dist = 0.0f;
    int best_cluster = 0;
    for (uint32_t d = 0; d < D; ++d) {
        const float diff = d_points[p_base + d] - d_centroids[d];
        best_dist += diff * diff;
    }

    for (uint32_t k = 1; k < K; ++k) {
        const std::size_t c_base = static_cast<std::size_t>(k) * D;
        float dist = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            const float diff = d_points[p_base + d] - d_centroids[c_base + d];
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_cluster = static_cast<int>(k);
        }
    }

    if (d_labels[idx] != best_cluster) {
        d_labels[idx] = best_cluster;
        if (d_changed != nullptr) {
            *d_changed = 1;
        }
    }
}

// Second kernel, accumulate sums and counts via global atomicAdd
__global__ void accumulate_centroids_kernel(
    const float* __restrict__ d_points,
    const int* __restrict__ d_labels,
    float* __restrict__ d_sums,
    unsigned int* __restrict__ d_counts,
    uint32_t N,
    uint32_t D)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const uint32_t cluster = static_cast<uint32_t>(d_labels[idx]);
    atomicAdd(&d_counts[cluster], 1u); // Atomic increments of idx cluster

    const std::size_t p_base = static_cast<std::size_t>(idx) * D;
    const std::size_t s_base = static_cast<std::size_t>(cluster) * D;
    for (uint32_t d = 0; d < D; ++d) {
        atomicAdd(&d_sums[s_base + d], d_points[p_base + d]);
    }
}

// Third kernel, divide the sum by the count (if > 0)
__global__ void normalize_centroids_kernel(
    float* __restrict__ d_centroids,
    const float* __restrict__ d_sums,
    const unsigned int* __restrict__ d_counts,
    uint32_t D,
    uint32_t K)
{
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;

    const unsigned int count = d_counts[k];
    // Avoids empty clusters and NaN values
    if (count > 0u) {
        const float inv_count = 1.0f / static_cast<float>(count);
        const std::size_t base = static_cast<std::size_t>(k) * D;
        for (uint32_t d = 0; d < D; ++d) {
            d_centroids[base + d] = d_sums[base + d] * inv_count;
        }
    }
}

KMeansResult kmeans_cuda_naive(const Dataset& ds,
                               const std::vector<float>& init_centroids,
                               uint32_t K,
                               int max_iters,
                               bool early_exit,
                               int block_size,
                               CudaTransferStats* transfer_stats)
{
    using Clock = std::chrono::steady_clock;

    if (ds.N == 0 || ds.D == 0) {
        throw std::invalid_argument("Dataset must have N >= 1 and D >= 1");
    }
    if (ds.points.size() != static_cast<std::size_t>(ds.N) * ds.D) {
        throw std::invalid_argument("ds.points size must equal N * D");
    }
    if (K == 0 || K > ds.N) {
        throw std::invalid_argument("K must satisfy 1 <= K <= N");
    }
    if (init_centroids.size() != static_cast<std::size_t>(K) * ds.D) {
        throw std::invalid_argument("init_centroids size must equal K * D");
    }
    if (max_iters <= 0) {
        throw std::invalid_argument("max_iters must be >= 1");
    }
    // GPUs limit
    if (block_size <= 0 || block_size > 1024) {
        throw std::invalid_argument("block_size must satisfy 1 <= block_size <= 1024");
    }

    const uint32_t N = ds.N;
    const uint32_t D = ds.D;

    const std::size_t points_bytes = static_cast<std::size_t>(N) * D * sizeof(float);
    const std::size_t centroids_bytes = static_cast<std::size_t>(K) * D * sizeof(float);
    const std::size_t labels_bytes = static_cast<std::size_t>(N) * sizeof(int);
    const std::size_t sums_bytes = centroids_bytes;
    const std::size_t counts_bytes = static_cast<std::size_t>(K) * sizeof(unsigned int);

    float* d_points = nullptr;
    float* d_centroids = nullptr;
    int* d_labels = nullptr;
    float* d_sums = nullptr;
    unsigned int* d_counts = nullptr;
    int* d_changed = nullptr;

    // Buffer allocation in VRAM
    CUDA_CHECK(cudaMalloc(&d_points, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_centroids, centroids_bytes));
    CUDA_CHECK(cudaMalloc(&d_labels, labels_bytes));
    CUDA_CHECK(cudaMalloc(&d_sums, sums_bytes));
    CUDA_CHECK(cudaMalloc(&d_counts, counts_bytes));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));

    // H2D copy
    const auto t_h2d_start = Clock::now();
    CUDA_CHECK(cudaMemcpy(d_points, ds.points.data(), points_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, init_centroids.data(), centroids_bytes, cudaMemcpyHostToDevice));
    const auto t_h2d_end = Clock::now();

    // Initialized all labes to -1 (each byte is equal to 0xFF in two's complement)
    CUDA_CHECK(cudaMemset(d_labels, 0xFF, labels_bytes));

    // Grid configuration for GPU's events to compute pure device times
    const unsigned int block = static_cast<unsigned int>(block_size);
    const unsigned int points_grid =
        static_cast<unsigned int>((static_cast<std::size_t>(N) + block - 1u) / block);
    const unsigned int centroids_grid =
        static_cast<unsigned int>((static_cast<std::size_t>(K) + block - 1u) / block);

    cudaEvent_t ev_assign_start, ev_assign_stop;
    cudaEvent_t ev_update_start, ev_update_stop;
    CUDA_CHECK(cudaEventCreate(&ev_assign_start));
    CUDA_CHECK(cudaEventCreate(&ev_assign_stop));
    CUDA_CHECK(cudaEventCreate(&ev_update_start));
    CUDA_CHECK(cudaEventCreate(&ev_update_stop));

    KMeansResult res;
    res.labels.resize(N);
    res.centroids.resize(static_cast<std::size_t>(K) * D);

    // Loops inside VRAM
    const auto t_loop_start = Clock::now();

    for (int iter = 0; iter < max_iters; ++iter) {
        if (early_exit) {
            CUDA_CHECK(cudaMemsetAsync(d_changed, 0, sizeof(int), 0));
        }

        // Assignment step
        CUDA_CHECK(cudaEventRecord(ev_assign_start, 0));
        assign_clusters_kernel<<<points_grid, block>>>(
            d_points, d_centroids, d_labels,
            early_exit ? d_changed : nullptr,
            N, D, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_assign_stop, 0));

        // Early exit introduces a small extra cost for each iteration (sync + mini H2D)
        if (early_exit) {
            int h_changed = 0;
            // Waits assignment and ev_assign_stop's ends
            CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
            float iter_assign_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&iter_assign_ms, ev_assign_start, ev_assign_stop));
            res.assign_ms += static_cast<double>(iter_assign_ms);

            if (h_changed == 0) {
                res.iterations = iter + 1;
                break;
            }
        }

        // Update step
        CUDA_CHECK(cudaEventRecord(ev_update_start, 0));
        CUDA_CHECK(cudaMemsetAsync(d_sums, 0, sums_bytes, 0));
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, counts_bytes, 0));

        accumulate_centroids_kernel<<<points_grid, block>>>(
            d_points, d_labels, d_sums, d_counts, N, D);
        CUDA_CHECK(cudaGetLastError());

        normalize_centroids_kernel<<<centroids_grid, block>>>(
            d_centroids, d_sums, d_counts, D, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_update_stop, 0));

        // Waits iteration's end before read GPU's events
        CUDA_CHECK(cudaEventSynchronize(ev_update_stop));
        if (!early_exit) {
            float iter_assign_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&iter_assign_ms, ev_assign_start, ev_assign_stop));
            res.assign_ms += static_cast<double>(iter_assign_ms);
        }
        float iter_update_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&iter_update_ms, ev_update_start, ev_update_stop));
        res.update_ms += static_cast<double>(iter_update_ms);

        res.iterations = iter + 1;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t_loop_end = Clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_loop_end - t_loop_start).count();

    // D2H copy
    const auto t_d2h_start = Clock::now();
    CUDA_CHECK(cudaMemcpy(res.labels.data(), d_labels, labels_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.centroids.data(), d_centroids, centroids_bytes, cudaMemcpyDeviceToHost));
    const auto t_d2h_end = Clock::now();

    if (transfer_stats != nullptr) {
        transfer_stats->h2d_ms =
            std::chrono::duration<double, std::milli>(t_h2d_end - t_h2d_start).count();
        transfer_stats->d2h_ms =
            std::chrono::duration<double, std::milli>(t_d2h_end - t_d2h_start).count();
    }

    CUDA_CHECK(cudaEventDestroy(ev_assign_start));
    CUDA_CHECK(cudaEventDestroy(ev_assign_stop));
    CUDA_CHECK(cudaEventDestroy(ev_update_start));
    CUDA_CHECK(cudaEventDestroy(ev_update_stop));

    CUDA_CHECK(cudaFree(d_points));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_labels));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_changed));

    // Qualitative verification outside std::chrono
    res.sse = compute_sse(ds, res.centroids, res.labels);
    return res;
}

// One time transposition outside algorithm cycle
__global__ void transpose_aos_to_soa_kernel(
    const float* __restrict__ d_points_aos,
    float* __restrict__ d_points_soa,
    uint32_t N,
    uint32_t D)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const std::size_t p_base = static_cast<std::size_t>(idx) * D;
    for (uint32_t d = 0; d < D; ++d) {
        d_points_soa[static_cast<std::size_t>(d) * N + idx] = d_points_aos[p_base + d];
    }
}

// First kernel (layout AoS: points[d * N + idx])
__global__ void assign_clusters_soa_kernel(
    const float* __restrict__ d_points_soa,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    int* __restrict__ d_changed,
    uint32_t N,
    uint32_t D,
    uint32_t K)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Avoids first comparison dist < FLT_MAX (also the <cfloat> import)
    float best_dist = 0.0f;
    int best_cluster = 0;
    for (uint32_t d = 0; d < D; ++d) {
        const float diff = d_points_soa[static_cast<std::size_t>(d) * N + idx] - d_centroids[d];
        best_dist += diff * diff;
    }

    for (uint32_t k = 1; k < K; ++k) {
        const std::size_t c_base = static_cast<std::size_t>(k) * D;
        float dist = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            const float diff = d_points_soa[static_cast<std::size_t>(d) * N + idx] - d_centroids[c_base + d];
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_cluster = static_cast<int>(k);
        }
    }

    if (d_labels[idx] != best_cluster) {
        d_labels[idx] = best_cluster;
        if (d_changed != nullptr) {
            *d_changed = 1;
        }
    }
}

// Second kernel (coalesced access of d_points_soa)
__global__ void accumulate_centroids_soa_kernel(
    const float* __restrict__ d_points_soa,
    const int* __restrict__ d_labels,
    float* __restrict__ d_sums,
    unsigned int* __restrict__ d_counts,
    uint32_t N,
    uint32_t D)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const uint32_t cluster = static_cast<uint32_t>(d_labels[idx]);
    atomicAdd(&d_counts[cluster], 1u); // Atomic increments of idx cluster

    const std::size_t s_base = static_cast<std::size_t>(cluster) * D;
    for (uint32_t d = 0; d < D; ++d) {
        atomicAdd(&d_sums[s_base + d], d_points_soa[static_cast<std::size_t>(d) * N + idx]);
    }
}

KMeansResult kmeans_cuda_soa(const Dataset& ds,
                             const std::vector<float>& init_centroids,
                             uint32_t K,
                             int max_iters,
                             bool early_exit,
                             int block_size,
                             CudaTransferStats* transfer_stats)
{
    using Clock = std::chrono::steady_clock;

    if (ds.N == 0 || ds.D == 0) {
        throw std::invalid_argument("Dataset must have N >= 1 and D >= 1");
    }
    if (ds.points.size() != static_cast<std::size_t>(ds.N) * ds.D) {
        throw std::invalid_argument("ds.points size must equal N * D");
    }
    if (K == 0 || K > ds.N) {
        throw std::invalid_argument("K must satisfy 1 <= K <= N");
    }
    if (init_centroids.size() != static_cast<std::size_t>(K) * ds.D) {
        throw std::invalid_argument("init_centroids size must equal K * D");
    }
    if (max_iters <= 0) {
        throw std::invalid_argument("max_iters must be >= 1");
    }
    // GPUs limit
    if (block_size <= 0 || block_size > 1024) {
        throw std::invalid_argument("block_size must satisfy 1 <= block_size <= 1024");
    }

    const uint32_t N = ds.N;
    const uint32_t D = ds.D;

    const std::size_t points_bytes = static_cast<std::size_t>(N) * D * sizeof(float);
    const std::size_t centroids_bytes = static_cast<std::size_t>(K) * D * sizeof(float);
    const std::size_t labels_bytes = static_cast<std::size_t>(N) * sizeof(int);
    const std::size_t sums_bytes = centroids_bytes;
    const std::size_t counts_bytes = static_cast<std::size_t>(K) * sizeof(unsigned int);

    float* d_points_aos = nullptr;
    float* d_points_soa = nullptr;
    float* d_centroids = nullptr;
    int* d_labels = nullptr;
    float* d_sums = nullptr;
    unsigned int* d_counts = nullptr;
    int* d_changed = nullptr;

    // Buffer allocation in VRAM
    CUDA_CHECK(cudaMalloc(&d_points_aos, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_points_soa, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_centroids, centroids_bytes));
    CUDA_CHECK(cudaMalloc(&d_labels, labels_bytes));
    CUDA_CHECK(cudaMalloc(&d_sums, sums_bytes));
    CUDA_CHECK(cudaMalloc(&d_counts, counts_bytes));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));

    // H2D copy
    const auto t_h2d_start = Clock::now();
    CUDA_CHECK(cudaMemcpy(d_points_aos, ds.points.data(), points_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, init_centroids.data(), centroids_bytes, cudaMemcpyHostToDevice));
    const auto t_h2d_end = Clock::now();

    // Grid configuration for GPU's events to compute pure device times
    const unsigned int block = static_cast<unsigned int>(block_size);
    const unsigned int points_grid =
        static_cast<unsigned int>((static_cast<std::size_t>(N) + block - 1u) / block);
    const unsigned int centroids_grid =
        static_cast<unsigned int>((static_cast<std::size_t>(K) + block - 1u) / block);

    // Transposition AoS -> SoA only on GPU
    cudaEvent_t ev_tr_start, ev_tr_stop;
    CUDA_CHECK(cudaEventCreate(&ev_tr_start));
    CUDA_CHECK(cudaEventCreate(&ev_tr_stop));

    CUDA_CHECK(cudaEventRecord(ev_tr_start, 0));
    transpose_aos_to_soa_kernel<<<points_grid, block>>>(d_points_aos, d_points_soa, N, D);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_tr_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_tr_stop));

    float transpose_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&transpose_ms, ev_tr_start, ev_tr_stop));
    CUDA_CHECK(cudaEventDestroy(ev_tr_start));
    CUDA_CHECK(cudaEventDestroy(ev_tr_stop));

    // Now d_points_aos doesn't need anymore, frees VRAM bytes
    CUDA_CHECK(cudaFree(d_points_aos));

    // Initialized all labes to -1 (each byte is equal to 0xFF in two's complement)
    CUDA_CHECK(cudaMemset(d_labels, 0xFF, labels_bytes));

    cudaEvent_t ev_assign_start, ev_assign_stop;
    cudaEvent_t ev_update_start, ev_update_stop;
    CUDA_CHECK(cudaEventCreate(&ev_assign_start));
    CUDA_CHECK(cudaEventCreate(&ev_assign_stop));
    CUDA_CHECK(cudaEventCreate(&ev_update_start));
    CUDA_CHECK(cudaEventCreate(&ev_update_stop));

    KMeansResult res;
    res.labels.resize(N);
    res.centroids.resize(static_cast<std::size_t>(K) * D);

    // Loops inside VRAM with d_points_soa
    const auto t_loop_start = Clock::now();

    for (int iter = 0; iter < max_iters; ++iter) {
        if (early_exit) {
            CUDA_CHECK(cudaMemsetAsync(d_changed, 0, sizeof(int), 0));
        }

        // Assignment step
        CUDA_CHECK(cudaEventRecord(ev_assign_start, 0));
        assign_clusters_soa_kernel<<<points_grid, block>>>(
            d_points_soa, d_centroids, d_labels,
            early_exit ? d_changed : nullptr,
            N, D, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_assign_stop, 0));

        if (early_exit) {
            int h_changed = 0;
            // Waits assignment and ev_assign_stop's ends
            CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
            float iter_assign_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&iter_assign_ms, ev_assign_start, ev_assign_stop));
            res.assign_ms += static_cast<double>(iter_assign_ms);

            if (h_changed == 0) {
                res.iterations = iter + 1;
                break;
            }
        }

        // Update step
        CUDA_CHECK(cudaEventRecord(ev_update_start, 0));
        CUDA_CHECK(cudaMemsetAsync(d_sums, 0, sums_bytes, 0));
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, counts_bytes, 0));

        accumulate_centroids_soa_kernel<<<points_grid, block>>>(
            d_points_soa, d_labels, d_sums, d_counts, N, D);
        CUDA_CHECK(cudaGetLastError());

        // Reuses naive third kernel
        normalize_centroids_kernel<<<centroids_grid, block>>>(
            d_centroids, d_sums, d_counts, D, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_update_stop, 0));

        // Waits iteration's end before read GPU's events
        CUDA_CHECK(cudaEventSynchronize(ev_update_stop));
        if (!early_exit) {
            float iter_assign_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&iter_assign_ms, ev_assign_start, ev_assign_stop));
            res.assign_ms += static_cast<double>(iter_assign_ms);
        }
        float iter_update_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&iter_update_ms, ev_update_start, ev_update_stop));
        res.update_ms += static_cast<double>(iter_update_ms);

        res.iterations = iter + 1;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t_loop_end = Clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_loop_end - t_loop_start).count();

    // D2H copy
    const auto t_d2h_start = Clock::now();
    CUDA_CHECK(cudaMemcpy(res.labels.data(), d_labels, labels_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.centroids.data(), d_centroids, centroids_bytes, cudaMemcpyDeviceToHost));
    const auto t_d2h_end = Clock::now();

    if (transfer_stats != nullptr) {
        transfer_stats->h2d_ms =
            std::chrono::duration<double, std::milli>(t_h2d_end - t_h2d_start).count();
        transfer_stats->transpose_ms = static_cast<double>(transpose_ms);
        transfer_stats->d2h_ms =
            std::chrono::duration<double, std::milli>(t_d2h_end - t_d2h_start).count();
    }

    CUDA_CHECK(cudaEventDestroy(ev_assign_start));
    CUDA_CHECK(cudaEventDestroy(ev_assign_stop));
    CUDA_CHECK(cudaEventDestroy(ev_update_start));
    CUDA_CHECK(cudaEventDestroy(ev_update_stop));

    CUDA_CHECK(cudaFree(d_points_soa));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_labels));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_changed));

    // Qualitative verification outside std::chrono
    res.sse = compute_sse(ds, res.centroids, res.labels);
    return res;
}

// First kernel (layout SoA + Shared Memory; caching of centroids in s_centroids)
__global__ void assign_clusters_soa_shared_memory_kernel(
    const float* __restrict__ d_points_soa,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    int* __restrict__ d_changed,
    uint32_t N,
    uint32_t D,
    uint32_t K)
{
    extern __shared__ float s_centroids[];
    const uint32_t total_cd = K * D;

    // Collaborative loading of centroids in shared memory
    for (uint32_t t = threadIdx.x; t < total_cd; t += blockDim.x) {
        s_centroids[t] = d_centroids[t];
    }
    __syncthreads();

    // Only threads with valid points computes the distance
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Avoids first comparison dist < FLT_MAX (also the <cfloat> import)
        float best_dist = 0.0f;
        int best_cluster = 0;
        for (uint32_t d = 0; d < D; ++d) {
            const float diff = d_points_soa[static_cast<std::size_t>(d) * N + idx] - s_centroids[d];
            best_dist += diff * diff;
        }

        for (uint32_t k = 1; k < K; ++k) {
            const uint32_t c_base = k * D;
            float dist = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                const float diff = d_points_soa[static_cast<std::size_t>(d) * N + idx] - s_centroids[c_base + d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_cluster = static_cast<int>(k);
            }
        }

        if (d_labels[idx] != best_cluster) {
            d_labels[idx] = best_cluster;
            if (d_changed != nullptr) {
                *d_changed = 1;
            }
        }
    }
}

// Second kernel (privatization of s_sums and s_counts for blocks)
__global__ void accumulate_centroids_soa_shared_memory_kernel(
    const float* __restrict__ d_points_soa,
    const int* __restrict__ d_labels,
    float* __restrict__ d_sums,
    unsigned int* __restrict__ d_counts,
    uint32_t N,
    uint32_t D,
    uint32_t K)
{
    extern __shared__ float s_mem[];
    const uint32_t total_cd = K * D;
    float* s_sums = s_mem;
    unsigned int* s_counts = reinterpret_cast<unsigned int*>(&s_mem[total_cd]);

    // Collaborative reset in shared memory
    for (uint32_t t = threadIdx.x; t < total_cd; t += blockDim.x) {
        s_sums[t] = 0.0f;
    }
    for (uint32_t t = threadIdx.x; t < K; t += blockDim.x) {
        s_counts[t] = 0u;
    }
    __syncthreads();

    // Local accumulate in block
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        const uint32_t cluster = static_cast<uint32_t>(d_labels[idx]);
        atomicAdd(&s_counts[cluster], 1u);

        const uint32_t s_base = cluster * D;
        for (uint32_t d = 0; d < D; ++d) {
            atomicAdd(&s_sums[s_base + d], d_points_soa[static_cast<std::size_t>(d) * N + idx]);
        }
    }
    __syncthreads();

    // Collaborative flush in global memory
    for (uint32_t t = threadIdx.x; t < K; t += blockDim.x) {
        const unsigned int c = s_counts[t];
        if (c > 0u) {
            atomicAdd(&d_counts[t], c);
        }
    }
    for (uint32_t t = threadIdx.x; t < total_cd; t += blockDim.x) {
        const float s = s_sums[t];
        if (s != 0.0f) {
            atomicAdd(&d_sums[t], s);
        }
    }
}

KMeansResult kmeans_cuda_soa_shared_memory(const Dataset& ds,
                                  const std::vector<float>& init_centroids,
                                  uint32_t K,
                                  int max_iters,
                                  bool early_exit,
                                  int block_size,
                                  CudaTransferStats* transfer_stats)
{
    using Clock = std::chrono::steady_clock;

    if (ds.N == 0 || ds.D == 0) {
        throw std::invalid_argument("Dataset must have N >= 1 and D >= 1");
    }
    if (ds.points.size() != static_cast<std::size_t>(ds.N) * ds.D) {
        throw std::invalid_argument("ds.points size must equal N * D");
    }
    if (K == 0 || K > ds.N) {
        throw std::invalid_argument("K must satisfy 1 <= K <= N");
    }
    if (init_centroids.size() != static_cast<std::size_t>(K) * ds.D) {
        throw std::invalid_argument("init_centroids size must equal K * D");
    }
    if (max_iters <= 0) {
        throw std::invalid_argument("max_iters must be >= 1");
    }
    // GPUs limit
    if (block_size <= 0 || block_size > 1024) {
        throw std::invalid_argument("block_size must satisfy 1 <= block_size <= 1024");
    }

    const uint32_t N = ds.N;
    const uint32_t D = ds.D;

    const std::size_t points_bytes = static_cast<std::size_t>(N) * D * sizeof(float);
    const std::size_t centroids_bytes = static_cast<std::size_t>(K) * D * sizeof(float);
    const std::size_t labels_bytes = static_cast<std::size_t>(N) * sizeof(int);
    const std::size_t sums_bytes = centroids_bytes;
    const std::size_t counts_bytes = static_cast<std::size_t>(K) * sizeof(unsigned int);
    const std::size_t assign_shared_memory_bytes = centroids_bytes;
    const std::size_t update_shared_memory_bytes = centroids_bytes + counts_bytes;

    // Checks hardware limits of shared memory for block
    int device = 0;
    int max_shared_memory_bytes = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_shared_memory_bytes, cudaDevAttrMaxSharedMemoryPerBlock, device));
    const bool use_assign_shared_memory =
        (max_shared_memory_bytes > 0) && (assign_shared_memory_bytes <= static_cast<std::size_t>(max_shared_memory_bytes));
    const bool use_update_smem =
        (max_shared_memory_bytes > 0) && (update_shared_memory_bytes <= static_cast<std::size_t>(max_shared_memory_bytes));

    if (!use_assign_shared_memory || !use_update_smem) {
        std::cerr << "[WARN] Shared memory requested (" << update_shared_memory_bytes
                  << " B) exceed default limit (" << max_shared_memory_bytes
                  << " B): fallback on global SoA kernel.\n";
    }

    float* d_points_aos = nullptr;
    float* d_points_soa = nullptr;
    float* d_centroids = nullptr;
    int* d_labels = nullptr;
    float* d_sums = nullptr;
    unsigned int* d_counts = nullptr;
    int* d_changed = nullptr;

    // Buffer allocation in VRAM
    CUDA_CHECK(cudaMalloc(&d_points_aos, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_points_soa, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_centroids, centroids_bytes));
    CUDA_CHECK(cudaMalloc(&d_labels, labels_bytes));
    CUDA_CHECK(cudaMalloc(&d_sums, sums_bytes));
    CUDA_CHECK(cudaMalloc(&d_counts, counts_bytes));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));

    // H2D copy
    const auto t_h2d_start = Clock::now();
    CUDA_CHECK(cudaMemcpy(d_points_aos, ds.points.data(), points_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, init_centroids.data(), centroids_bytes, cudaMemcpyHostToDevice));
    const auto t_h2d_end = Clock::now();

    // Grid configuration for GPU's events to compute pure device times
    const unsigned int block = static_cast<unsigned int>(block_size);
    const unsigned int points_grid =
        static_cast<unsigned int>((static_cast<std::size_t>(N) + block - 1u) / block);
    const unsigned int centroids_grid =
        static_cast<unsigned int>((static_cast<std::size_t>(K) + block - 1u) / block);

    // Transposition AoS -> SoA only on GPU
    cudaEvent_t ev_tr_start, ev_tr_stop;
    CUDA_CHECK(cudaEventCreate(&ev_tr_start));
    CUDA_CHECK(cudaEventCreate(&ev_tr_stop));

    CUDA_CHECK(cudaEventRecord(ev_tr_start, 0));
    transpose_aos_to_soa_kernel<<<points_grid, block>>>(d_points_aos, d_points_soa, N, D);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_tr_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_tr_stop));

    float transpose_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&transpose_ms, ev_tr_start, ev_tr_stop));
    CUDA_CHECK(cudaEventDestroy(ev_tr_start));
    CUDA_CHECK(cudaEventDestroy(ev_tr_stop));

    // Now d_points_aos doesn't need anymore, frees VRAM bytes
    CUDA_CHECK(cudaFree(d_points_aos));

    // Initialized all labes to -1 (each byte is equal to 0xFF in two's complement)
    CUDA_CHECK(cudaMemset(d_labels, 0xFF, labels_bytes));

    cudaEvent_t ev_assign_start, ev_assign_stop;
    cudaEvent_t ev_update_start, ev_update_stop;
    CUDA_CHECK(cudaEventCreate(&ev_assign_start));
    CUDA_CHECK(cudaEventCreate(&ev_assign_stop));
    CUDA_CHECK(cudaEventCreate(&ev_update_start));
    CUDA_CHECK(cudaEventCreate(&ev_update_stop));

    KMeansResult res;
    res.labels.resize(N);
    res.centroids.resize(static_cast<std::size_t>(K) * D);

    // Loops inside VRAM with d_points_soa
    const auto t_loop_start = Clock::now();

    for (int iter = 0; iter < max_iters; ++iter) {
        if (early_exit) {
            CUDA_CHECK(cudaMemsetAsync(d_changed, 0, sizeof(int), 0));
        }

        // Assignment step
        CUDA_CHECK(cudaEventRecord(ev_assign_start, 0));
        if (use_assign_shared_memory) {
            assign_clusters_soa_shared_memory_kernel<<<points_grid, block, assign_shared_memory_bytes>>>(
                d_points_soa, d_centroids, d_labels,
                early_exit ? d_changed : nullptr,
                N, D, K);
        } else {
            assign_clusters_soa_kernel<<<points_grid, block>>>(
                d_points_soa, d_centroids, d_labels,
                early_exit ? d_changed : nullptr,
                N, D, K);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_assign_stop, 0));

        if (early_exit) {
            int h_changed = 0;
            // Waits assignment and ev_assign_stop's ends
            CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
            float iter_assign_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&iter_assign_ms, ev_assign_start, ev_assign_stop));
            res.assign_ms += static_cast<double>(iter_assign_ms);

            if (h_changed == 0) {
                res.iterations = iter + 1;
                break;
            }
        }

        // Update step
        CUDA_CHECK(cudaEventRecord(ev_update_start, 0));
        CUDA_CHECK(cudaMemsetAsync(d_sums, 0, sums_bytes, 0));
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, counts_bytes, 0));

        if (use_update_smem) {
            accumulate_centroids_soa_shared_memory_kernel<<<points_grid, block, update_shared_memory_bytes>>>(
                d_points_soa, d_labels, d_sums, d_counts, N, D, K);
        } else {
            accumulate_centroids_soa_kernel<<<points_grid, block>>>(
                d_points_soa, d_labels, d_sums, d_counts, N, D);
        }
        CUDA_CHECK(cudaGetLastError());

        // Reuses naive third kernel
        normalize_centroids_kernel<<<centroids_grid, block>>>(
            d_centroids, d_sums, d_counts, D, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_update_stop, 0));

        // Waits iteration's end before read GPU's events
        CUDA_CHECK(cudaEventSynchronize(ev_update_stop));
        if (!early_exit) {
            float iter_assign_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&iter_assign_ms, ev_assign_start, ev_assign_stop));
            res.assign_ms += static_cast<double>(iter_assign_ms);
        }
        float iter_update_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&iter_update_ms, ev_update_start, ev_update_stop));
        res.update_ms += static_cast<double>(iter_update_ms);

        res.iterations = iter + 1;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t_loop_end = Clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_loop_end - t_loop_start).count();

    // D2H copy
    const auto t_d2h_start = Clock::now();
    CUDA_CHECK(cudaMemcpy(res.labels.data(), d_labels, labels_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.centroids.data(), d_centroids, centroids_bytes, cudaMemcpyDeviceToHost));
    const auto t_d2h_end = Clock::now();

    if (transfer_stats != nullptr) {
        transfer_stats->h2d_ms =
            std::chrono::duration<double, std::milli>(t_h2d_end - t_h2d_start).count();
        transfer_stats->transpose_ms = static_cast<double>(transpose_ms);
        transfer_stats->d2h_ms =
            std::chrono::duration<double, std::milli>(t_d2h_end - t_d2h_start).count();
    }

    CUDA_CHECK(cudaEventDestroy(ev_assign_start));
    CUDA_CHECK(cudaEventDestroy(ev_assign_stop));
    CUDA_CHECK(cudaEventDestroy(ev_update_start));
    CUDA_CHECK(cudaEventDestroy(ev_update_stop));

    CUDA_CHECK(cudaFree(d_points_soa));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_labels));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_changed));

    // Qualitative verification outside std::chrono
    res.sse = compute_sse(ds, res.centroids, res.labels);
    return res;
}