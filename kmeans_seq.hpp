//
// Created by ricca on 21/12/2026.
//

#ifndef K_MEANS_FINAL_KMEANS_SEQ_HPP
#define K_MEANS_FINAL_KMEANS_SEQ_HPP
#pragma once

#include "kmeans_common.hpp"
#include <cstdint>
#include <vector>

KMeansResult kmeans_seq(
    const Dataset& ds,
    const std::vector<float>& init_centroids,
    uint32_t K,
    int max_iters,
    bool early_exit);
#endif //K_MEANS_FINAL_KMEANS_SEQ_HPP
