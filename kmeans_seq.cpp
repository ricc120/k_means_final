//
// Created by ricca on 21/12/2026.
//
#include "kmeans_seq.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <vector>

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

KMeansResult kmeans_seq(
    const Dataset& ds,
    const std::vector<float>& init_centroids,
    uint32_t K,
    int max_iters,
    bool early_exit)
{
    using Clock = std::chrono::steady_clock;

    const uint32_t N = ds.N;
    const uint32_t D = ds.D;

    KMeansResult res;
    res.centroids = init_centroids;
    res.labels.assign(N, -1);

    std::vector<double> sums(static_cast<std::size_t>(K) * D, 0.0);
    std::vector<std::size_t> counts(K, 0);

    const auto t_start = Clock::now();

    for (int iter = 0; iter < max_iters; ++iter) {
        std::size_t changed = 0;

        // Assignment step
        const auto t_assign_start = Clock::now();
        for (uint32_t i = 0; i < N; ++i) {
            const float* p = &ds.points[static_cast<std::size_t>(i) * D];

            // Avoids first comparison dist < FLT_MAX (also the <cfloat> import)
            float best_dist = 0.0f;
            int best_cluster = 0;
            const float* c0 = &res.centroids[0];
            for (uint32_t d = 0; d < D; ++d) {
                const float diff = p[d] - c0[d];
                best_dist += diff * diff;
            }

            for (uint32_t k = 1; k < K; ++k) {
                const float* c = &res.centroids[static_cast<std::size_t>(k) * D];
                float dist = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    const float diff = p[d] - c[d];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_cluster = static_cast<int>(k);
                }
            }

            if (res.labels[i] != best_cluster) {
                res.labels[i] = best_cluster;
                ++changed;
            }
        }
        const auto t_assign_end = Clock::now();
        res.assign_ms += std::chrono::duration<double, std::milli>(t_assign_end - t_assign_start).count();

        if (early_exit && changed == 0) {
            res.iterations = iter + 1;
            break;
        }

        // Update step
        const auto t_update_start = Clock::now();
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (uint32_t i = 0; i < N; ++i) {
            const auto cluster = static_cast<uint32_t>(res.labels[i]);
            ++counts[cluster];

            const float* p = &ds.points[static_cast<std::size_t>(i) * D];
            double* s = &sums[static_cast<std::size_t>(cluster) * D];
            for (uint32_t d = 0; d < D; ++d) {
                s[d] += static_cast<double>(p[d]);
            }
        }

        for (uint32_t k = 0; k < K; ++k) {
            // Avoids empty clusters and NaN values
            if (counts[k] > 0) {
                const double inv_count = 1.0 / static_cast<double>(counts[k]);
                float* c = &res.centroids[static_cast<std::size_t>(k) * D];
                const double* s = &sums[static_cast<std::size_t>(k) * D];
                for (uint32_t d = 0; d < D; ++d) {
                    c[d] = static_cast<float>(s[d] * inv_count); // Verify if really speedup the computation
                }
            }
        }
        const auto t_update_end = Clock::now();
        res.update_ms += std::chrono::duration<double, std::milli>(t_update_end - t_update_start).count();

        res.iterations = iter + 1;
    }

    const auto t_end = Clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.sse = compute_sse(ds, res.centroids, res.labels);
    return res;
}