#include "kmeans_common.hpp"
#include "kmeans_seq.hpp"

#include <cstdint>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <dataset.bin> [max_iters=50] [early_exit=1] [seed=42] [save_out=0]\n";
        return 1;
    }
    // TODO: Add try/catch for unacceptable types
    const std::string path = argv[1];
    const int max_iters = (argc >= 3) ? std::stoi(argv[2]) : 50;
    const bool early_exit = (argc >= 4) ? (std::stoi(argv[3]) != 0) : true;
    const uint32_t seed = (argc >= 5) ? static_cast<uint32_t>(std::stoul(argv[4])) : 42;
    const bool save_out = (argc >= 6) ? (std::stoi(argv[5]) != 0) : false;

    const Dataset ds = load_dataset_bin(path);
    const std::vector<float> init_centroids = init_centroids_forgy(ds, ds.K, seed);

    const KMeansResult res = kmeans_seq(ds, init_centroids, ds.K, max_iters, early_exit);

    std::cout << "Dataset: N=" << ds.N << " D=" << ds.D << " K=" << ds.K << "\n"
              << "Iterations: " << res.iterations << " (early_exit=" << early_exit << ")\n"
              << "Total time:  " << res.total_ms << " ms\n"
              << "  Assign:    " << res.assign_ms << " ms ("
              << (100.0 * res.assign_ms / res.total_ms) << "%)\n"
              << "  Update:    " << res.update_ms << " ms ("
              << (100.0 * res.update_ms / res.total_ms) << "%)\n"
              << "Final SSE:   " << res.sse << "\n";

    if (save_out) {
        save_result_bin("labels_seq.bin", "centroids_seq.bin", res);
        std::cout << "Saved labels_seq.bin and centroids_seq.bin\n";
    }
    return 0;
}