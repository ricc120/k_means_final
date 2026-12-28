//
// Created by ricca on 21/12/2026.
//

/*
Helper functions and data structures shared between sequential and parallel versions
of k_means program (Header-only style)
*/

#ifndef K_MEANS_FINAL_KMEANS_COMMON_HPP
#define K_MEANS_FINAL_KMEANS_COMMON_HPP
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

struct Dataset {
    uint32_t N = 0;
    uint32_t D = 0;
    uint32_t K = 0;
    std::vector<float> points; // Row-major AoS: points[i * D + d]
};

struct KMeansResult {
    std::vector<float> centroids; // size: K * D
    std::vector<int> labels; // size: N
    double sse = 0.0; // Sum of Squared Errors (Inertia)
    int iterations = 0;
    double total_ms = 0.0;
    double assign_ms = 0.0;
    double update_ms = 0.0;
};

// Reads the binary file and populates a Dataset
inline Dataset load_dataset_bin(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Cannot open dataset file: " + path);
    }

    uint32_t header[3] = {0, 0, 0};
    if (!input.read(reinterpret_cast<char*>(header), sizeof(header))) {
        throw std::runtime_error("Failed to read binary header from: " + path);
    }

    Dataset ds;
    ds.N = header[0];
    ds.D = header[1];
    ds.K = header[2];

    const std::size_t total_floats = static_cast<std::size_t>(ds.N) * ds.D;
    ds.points.resize(total_floats);
    if (!input.read(reinterpret_cast<char*>(ds.points.data()),
                 static_cast<std::streamsize>(total_floats * sizeof(float)))) {
        throw std::runtime_error("Failed to read point payload from: " + path);
    }
    return ds;
}

// Extracts K centroids distinctly initialized (Forgy's method) in a deterministic way
inline std::vector<float> init_centroids_forgy(const Dataset& ds, uint32_t K, uint32_t seed) {
    if (K == 0 || K > ds.N) {
        throw std::invalid_argument("K must satisfy 1 <= K <= N");
    }

    std::mt19937 rng(seed); // Mersenne Twister algorithm
    std::uniform_int_distribution<uint32_t> dist(0, ds.N - 1);

    std::unordered_set<uint32_t> indices; // Verify if different permutations of centroids depending on compilers, could it affect the comparison?
    indices.reserve(K * 2); // Avoids rehash, making duplicated searches faster
    while (indices.size() < K) {
        indices.insert(dist(rng));
    }

    std::vector<float> centroids(static_cast<std::size_t>(K) * ds.D);
    std::size_t k = 0;
    for (uint32_t idx : indices) {
        const float* src = &ds.points[static_cast<std::size_t>(idx) * ds.D];
        float* dst = &centroids[k * ds.D];
        for (uint32_t d = 0; d < ds.D; ++d) {
            dst[d] = src[d];
        }
        ++k;
    }
    return centroids;
}

// Exports labels and centroids for a visual verification in Python
inline void save_result_bin(const std::string& labels_path, const std::string& centroids_path, const KMeansResult& res) {
    std::ofstream file_labels(labels_path, std::ios::binary);
    if (!file_labels.is_open()) {
        throw std::runtime_error("Cannot open labels file: " + labels_path);
    }
    file_labels.write(reinterpret_cast<const char*>(res.labels.data()),
             static_cast<std::streamsize>(res.labels.size() * sizeof(int)));

    std::ofstream file_centroids(centroids_path, std::ios::binary);
    if (!file_centroids.is_open()) {
        throw std::runtime_error("Cannot open centroids file: " + centroids_path);
    }
    file_centroids.write(reinterpret_cast<const char*>(res.centroids.data()),
             static_cast<std::streamsize>(res.centroids.size() * sizeof(float)));
}
#endif //K_MEANS_FINAL_KMEANS_COMMON_HPP
