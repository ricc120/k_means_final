#include "kmeans_common.hpp"
#include "kmeans_seq.hpp"

#ifdef USE_CUDA
#include "kmeans_cuda.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
    void print_result(const std::string& label, const KMeansResult& res) {
        const double assign_pct = (res.total_ms > 0.0) ? (100.0 * res.assign_ms / res.total_ms) : 0.0;
        const double update_pct = (res.total_ms > 0.0) ? (100.0 * res.update_ms / res.total_ms) : 0.0;

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "\n--- " << label << " ---\n";
        std::cout << "Iterations : " << res.iterations << "\n";
        std::cout << "Total time : " << res.total_ms << " ms\n";
        std::cout << "  Assign   : " << res.assign_ms << " ms (" << assign_pct << "%)\n";
        std::cout << "  Update   : " << res.update_ms << " ms (" << update_pct << "%)\n";
        std::cout << std::setprecision(6) << "Final SSE  : " << res.sse << "\n";
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Uso: " << argv[0]
                  << " <dataset.bin> [max_iters=50] [early_exit=1] [seed=42]"
                  << " [save_out=0] [block_size=256]\n";
        return 1;
    }

    try {
        const std::string path = argv[1];
        const int max_iters = (argc >= 3) ? std::stoi(argv[2]) : 50;
        const bool early_exit = (argc >= 4) ? (std::stoi(argv[3]) != 0) : true;
        const uint32_t seed = (argc >= 5) ? static_cast<uint32_t>(std::stoul(argv[4])) : 42u;
        const bool save_out = (argc >= 6) ? (std::stoi(argv[5]) != 0) : false;
        const int block_size = (argc >= 7) ? std::stoi(argv[6]) : 256;

        const Dataset ds = load_dataset_bin(path);
        const std::vector<float> init_centroids = init_centroids_forgy(ds, ds.K, seed);

        std::cout << "Dataset: N=" << ds.N << ", D=" << ds.D << ", K=" << ds.K
                  << " | max_iters=" << max_iters
                  << ", early_exit=" << early_exit
                  << ", seed=" << seed
                  << ", block_size=" << block_size << "\n";

        // Sequential baseline CPU
        const KMeansResult seq = kmeans_seq(ds, init_centroids, ds.K, max_iters, early_exit);
        print_result("CPU Sequential (AoS)", seq);

        if (save_out) {
            save_result_bin("labels_seq.bin", "centroids_seq.bin", seq );
            std::cout << "Saved: labels_seq.bin, centroids_seq.bin\n";
        }

#ifdef USE_CUDA
        // CUDA naive baseline (AoS + global atomicAdd)
        CudaTransferStats xfer;
        const KMeansResult gpu = kmeans_cuda_naive(
            ds, init_centroids, ds.K, max_iters, early_exit, block_size, &xfer);

        print_result("CUDA Naive (AoS)", gpu);

        const double e2e_ms = xfer.h2d_ms + gpu.total_ms + xfer.d2h_ms;
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "  H2D copy : " << xfer.h2d_ms << " ms\n";
        std::cout << "  D2H copy : " << xfer.d2h_ms << " ms\n";
        std::cout << "  E2E time : " << e2e_ms << " ms (H2D + loop + D2H)\n";

        if (gpu.total_ms > 0.0 && e2e_ms > 0.0) {
            std::cout << std::setprecision(2);
            std::cout << "\nSpeedup (loop only) : " << (seq.total_ms / gpu.total_ms) << "x\n";
            std::cout << "Speedup (end-to-end): " << (seq.total_ms / e2e_ms) << "x\n";
        }

        // CPU vs GPU validation
        const double rel_sse_diff =
            std::fabs(gpu.sse - seq.sse) / std::max(1.0, std::fabs(seq.sse));

        double max_centroid_diff = 0.0;
        for (std::size_t i = 0; i < seq.centroids.size(); ++i) {
            const double diff = std::fabs(
                static_cast<double>(gpu.centroids[i]) - static_cast<double>(seq.centroids[i]));
            if (diff > max_centroid_diff) {
                max_centroid_diff = diff;
            }
        }

        std::size_t mismatched_labels = 0;
        for (std::size_t i = 0; i < seq.labels.size(); ++i) {
            if (gpu.labels[i] != seq.labels[i]) {
                ++mismatched_labels;
            }
        }
        const double mismatch_pct =
            100.0 * static_cast<double>(mismatched_labels) / static_cast<double>(ds.N);

        std::cout << "\n--- CPU vs CUDA validation ---\n";
        std::cout << std::scientific << std::setprecision(3);
        std::cout << "Rel SSE diff      : " << rel_sse_diff << "\n";
        std::cout << "Max centroid diff : " << max_centroid_diff << "\n";
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Mismatched labels : " << mismatched_labels
                  << " (" << mismatch_pct << "%)\n";
        std::cout << "SSE : "
                  << ((rel_sse_diff < 1e-4) ? "[OK]" : "[WARN]") << "\n";

        if (save_out) {
            save_result_bin( "labels_cuda_naive.bin", "centroids_cuda_naive.bin", gpu);
            std::cout << "Saved: labels_cuda_naive.bin, centroids_cuda_naive.bin\n";
        }
#else
        std::cout << "\n[INFO] Build only CPU (USE_CUDA not defined).\n";
#endif

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}