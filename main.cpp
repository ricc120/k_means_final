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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    struct Config {
        std::string data_path;
        uint32_t K = 0; // 0 = ds.K
        int max_iters = 50;
        bool early_exit = false;
        uint32_t seed = 42;
        int warmup = 2; // Cold start
        int runs = 5;
        int block_size = 256;
        std::string mode = "both"; // "cpu", "cuda" or "both"
        std::string csv_path; // Empty = do not write CSV
        bool save_out = false;
        std::string variant = "naive"; // "naive", "soa" or "all"
    };

    struct Stats {
        double mean = 0.0;
        double std = 0.0;
        double min = 0.0;
        double max = 0.0;
    };

    void print_usage(const char* prog) {
        std::cerr
            << "Use: " << prog << " --data <dataset.bin> [options]\n"
            << "Options:\n"
            << "  --k <uint> Number of clusters (default: ds.K)\n"
            << "  --iters <int> Maximum iterations (default: 50)\n"
            << "  --early-exit <0|1> Stop if changed==0 (default: 0)\n"
            << "  --seed <uint> Seed for init Forgy (default: 42)\n"
            << "  --warmup <int> Warm-up run (default: 2)\n"
            << "  --runs <int> Run measured for statistics (default: 5)\n"
            << "  --block-size <int> Thread for CUDA block, 1..1024 (default: 256)\n"
            << "  --mode <m> cpu | cuda | both (default: both)\n"
            << "  --csv <file.csv> Saves the results in a CSV\n"
            << "  --save-out <0|1> Saves labels/centroids .bin (default: 0)\n"
            << "  --variant <v> CUDA Variant: naive | soa | soa_shared_memory | all (default: naive)\n";
    }

    Config parse_args(int argc, char** argv) {
        Config cfg;

        auto next_val = [&](int& i) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("Values missing after ") + argv[i]);
            }
            return argv[++i];
        };

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--data") cfg.data_path = next_val(i);
            else if (arg == "--k") cfg.K = static_cast<uint32_t>(std::stoul(next_val(i)));
            else if (arg == "--iters") cfg.max_iters = std::stoi(next_val(i));
            else if (arg == "--early-exit") cfg.early_exit = (std::stoi(next_val(i)) != 0);
            else if (arg == "--seed") cfg.seed = static_cast<uint32_t>(std::stoul(next_val(i)));
            else if (arg == "--warmup") cfg.warmup = std::stoi(next_val(i));
            else if (arg == "--runs") cfg.runs = std::stoi(next_val(i));
            else if (arg == "--block-size") cfg.block_size = std::stoi(next_val(i));
            else if (arg == "--mode") cfg.mode = next_val(i);
            else if (arg == "--csv") cfg.csv_path = next_val(i);
            else if (arg == "--save-out") cfg.save_out = (std::stoi(next_val(i)) != 0);
            else if (arg == "--variant") cfg.variant = (next_val(i));
            else throw std::invalid_argument("Flag unknown: " + arg);
        }

        if (cfg.data_path.empty()) {
            throw std::invalid_argument("Specify --data <dataset.bin>");
        }
        if (cfg.max_iters <= 0) {
            throw std::invalid_argument("--iters must be >= 1");
        }
        if (cfg.warmup < 0 || cfg.runs < 1) {
            throw std::invalid_argument("Required --warmup >= 0 and --runs >= 1");
        }
        if (cfg.block_size <= 0 || cfg.block_size > 1024) {
            throw std::invalid_argument("--block-size must between 1 and 1024");
        }
        if (cfg.mode != "cpu" && cfg.mode != "cuda" && cfg.mode != "both") {
            throw std::invalid_argument("--mode must be cpu, cuda or both");
        }
        if (cfg.variant != "naive" && cfg.variant != "soa" && cfg.variant != "soa_shared_memory" && cfg.variant != "all") {
            throw std::invalid_argument("--variant must be naive, soa, soa_shared_memory or all");
        }
        return cfg;
    }

    Stats compute_stats(const std::vector<double>& v) {
        Stats s;
        const auto [mn, mx] = std::minmax_element(v.begin(), v.end());
        s.min = *mn;
        s.max = *mx;
        s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());

        if (v.size() > 1) {
            double sq_sum = 0.0;
            for (double x : v) {
                const double d = x - s.mean;
                sq_sum += d * d;
            }
            s.std = std::sqrt(sq_sum / static_cast<double>(v.size() - 1));
        }
        return s;
    }

    void print_stats(const std::string& label,
                     const Stats& total,
                     const Stats& assign,
                     const Stats& update,
                     int iterations,
                     double sse) {
        const double assign_pct = (total.mean > 0.0) ? (100.0 * assign.mean / total.mean) : 0.0;
        const double update_pct = (total.mean > 0.0) ? (100.0 * update.mean / total.mean) : 0.0;

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "\n--- " << label << " ---\n";
        std::cout << "Iterations : " << iterations << "\n";
        std::cout << "Total time : " << total.mean << " +- " << total.std
                  << " ms (min=" << total.min << ", max=" << total.max << ")\n";
        std::cout << "  Assign   : " << assign.mean << " ms (" << assign_pct << "%)\n";
        std::cout << "  Update   : " << update.mean << " ms (" << update_pct << "%)\n";
        std::cout << std::setprecision(6) << "Final SSE  : " << sse << "\n";
    }

    void append_csv(const std::string& csv_path,
                    const std::string& variant,
                    const Dataset& ds,
                    uint32_t K,
                    const Config& cfg,
                    const Stats& total,
                    const Stats& assign,
                    const Stats& update,
                    double h2d_mean,
                    double d2h_mean,
                    double transpose_mean,
                    int iterations,
                    double sse) {
        std::ifstream check(csv_path, std::ios::binary | std::ios::ate);
        const bool write_header = !check.is_open() || check.tellg() == 0;
        check.close();

        std::ofstream out(csv_path, std::ios::app);
        if (!out.is_open()) {
            throw std::runtime_error("Cannot open CSV file: " + csv_path);
        }
        if (write_header) {
            out << "variant,N,D,K,iters,actual_iters,early_exit,seed,block_size,warmup,runs,"
                   "total_mean_ms,total_std_ms,total_min_ms,total_max_ms,"
                   "assign_mean_ms,update_mean_ms,h2d_mean_ms,transpose_mean_ms,d2h_mean_ms,sse\n";
        }

        const int bs_col = (variant == "cpu_seq") ? 0 : cfg.block_size;
        out << std::fixed << std::setprecision(4)
            << variant << ',' << ds.N << ',' << ds.D << ',' << K << ','
            << cfg.max_iters << ',' << iterations << ','
            << (cfg.early_exit ? 1 : 0) << ',' << cfg.seed << ','
            << bs_col << ',' << cfg.warmup << ',' << cfg.runs << ','
            << total.mean << ',' << total.std << ',' << total.min << ',' << total.max << ','
            << assign.mean << ',' << update.mean << ','
            << h2d_mean << ',' << transpose_mean << ',' << d2h_mean << ','
            << std::setprecision(6) << sse << '\n';
    }

    #ifdef USE_CUDA
    void print_validation(const KMeansResult& seq, const KMeansResult& gpu, uint32_t N) {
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
            100.0 * static_cast<double>(mismatched_labels) / static_cast<double>(N);

        std::cout << "\n--- CPU vs CUDA validation ---\n";
        std::cout << std::scientific << std::setprecision(3);
        std::cout << "Rel SSE diff      : " << rel_sse_diff << "\n";
        std::cout << "Max centroid diff : " << max_centroid_diff << "\n";
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Mismatched labels : " << mismatched_labels
                  << " (" << mismatch_pct << "%)\n";
        std::cout << "SSE : " << ((rel_sse_diff < 1e-4) ? "[OK]" : "[WARN]") << "\n";
    }
    #endif

}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        }
    }

    try {
        const Config cfg = parse_args(argc, argv);

        const Dataset ds = load_dataset_bin(cfg.data_path);
        const uint32_t K = (cfg.K > 0) ? cfg.K : ds.K;
        const std::vector<float> init_centroids = init_centroids_forgy(ds, K, cfg.seed);

        std::cout << "Dataset: N=" << ds.N << ", D=" << ds.D << ", K=" << K
                  << " | mode=" << cfg.mode
                  << ", iters=" << cfg.max_iters
                  << ", early_exit=" << (cfg.early_exit ? 1 : 0)
                  << ", seed=" << cfg.seed
                  << ", warmup=" << cfg.warmup
                  << ", runs=" << cfg.runs
                  << ", block_size=" << cfg.block_size << "\n";

        Stats seq_total;
        KMeansResult last_seq;

        // CPU Sequential (AoS)
        if (cfg.mode == "cpu" || cfg.mode == "both") {
            std::vector<double> totals, assigns, updates;
            totals.reserve(cfg.runs);
            assigns.reserve(cfg.runs);
            updates.reserve(cfg.runs);

            for (int r = 0; r < cfg.warmup + cfg.runs; ++r) {
                last_seq = kmeans_seq(ds, init_centroids, K, cfg.max_iters, cfg.early_exit);
                if (r >= cfg.warmup) {
                    totals.push_back(last_seq.total_ms);
                    assigns.push_back(last_seq.assign_ms);
                    updates.push_back(last_seq.update_ms);
                }
            }

            seq_total = compute_stats(totals);
            const Stats seq_assign = compute_stats(assigns);
            const Stats seq_update = compute_stats(updates);

            print_stats("CPU Sequential (AoS)", seq_total, seq_assign, seq_update,
                        last_seq.iterations, last_seq.sse);

            if (!cfg.csv_path.empty()) {
                append_csv(cfg.csv_path, "cpu_seq", ds, K, cfg,
                           seq_total, seq_assign, seq_update,
                           0.0, 0.0, 0.0, last_seq.iterations, last_seq.sse);
            }
            if (cfg.save_out) {
                save_result_bin("labels_seq.bin", "centroids_seq.bin", last_seq);
                std::cout << "Saved: labels_seq.bin, centroids_seq.bin\n";
            }
        }

        // CUDA parallel
        if (cfg.mode == "cuda" || cfg.mode == "both") {
#ifdef USE_CUDA
auto run_cuda = [&](const std::string& name, auto fn) {
    std::vector<double> totals, assigns, updates, h2ds, trs, d2hs;
    totals.reserve(cfg.runs);
    assigns.reserve(cfg.runs);
    updates.reserve(cfg.runs);
    h2ds.reserve(cfg.runs);
    trs.reserve(cfg.runs);
    d2hs.reserve(cfg.runs);

    KMeansResult last_gpu;
    for (int r = 0; r < cfg.warmup + cfg.runs; ++r) {
        CudaTransferStats xfer;
        last_gpu = fn(ds, init_centroids, K, cfg.max_iters, cfg.early_exit, cfg.block_size, &xfer);
        if (r >= cfg.warmup) {
            totals.push_back(last_gpu.total_ms);
            assigns.push_back(last_gpu.assign_ms);
            updates.push_back(last_gpu.update_ms);
            h2ds.push_back(xfer.h2d_ms);
            trs.push_back(xfer.transpose_ms);
            d2hs.push_back(xfer.d2h_ms);
        }
    }

    const Stats gpu_total = compute_stats(totals);
    const Stats gpu_assign = compute_stats(assigns);
    const Stats gpu_update = compute_stats(updates);
    const Stats gpu_h2d = compute_stats(h2ds);
    const Stats gpu_tr = compute_stats(trs);
    const Stats gpu_d2h = compute_stats(d2hs);
    const double e2e_mean = gpu_h2d.mean + gpu_tr.mean + gpu_total.mean + gpu_d2h.mean;

    print_stats(name, gpu_total, gpu_assign, gpu_update,
                last_gpu.iterations, last_gpu.sse);
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  H2D copy : " << gpu_h2d.mean << " ms\n";
    if (gpu_tr.mean > 0.0) {
        std::cout << "  Transpose: " << gpu_tr.mean << " ms\n";
    }
    std::cout << "  D2H copy : " << gpu_d2h.mean << " ms\n";
    std::cout << "  E2E mean : " << e2e_mean << " ms"
              << (gpu_tr.mean > 0.0 ? " (H2D + transpose + loop + D2H)\n" : " (H2D + loop + D2H)\n");
    if (cfg.mode == "both") {
        if (gpu_total.mean > 0.0 && e2e_mean > 0.0) {
            std::cout << std::setprecision(2);
            std::cout << "\nSpeedup (loop only) : " << (seq_total.mean / gpu_total.mean) << "x\n";
            std::cout << "Speedup (end-to-end): " << (seq_total.mean / e2e_mean) << "x\n";
        }
        print_validation(last_seq, last_gpu, ds.N);
    }

    if (!cfg.csv_path.empty()) {
        append_csv(cfg.csv_path, name, ds, K, cfg,
                   gpu_total, gpu_assign, gpu_update,
                   gpu_h2d.mean, gpu_tr.mean, gpu_d2h.mean,
                   last_gpu.iterations, last_gpu.sse);
    }
    if (cfg.save_out) {
        save_result_bin("labels_" + name + ".bin", "centroids_" + name + ".bin", last_gpu);
        std::cout << "Saved: labels_" << name << ".bin, centroids_" << name << ".bin\n";
    }
};

if (cfg.variant == "naive" || cfg.variant == "all") {
    run_cuda("cuda_naive", kmeans_cuda_naive);
}
if (cfg.variant == "soa" || cfg.variant == "all") {
    run_cuda("cuda_soa", kmeans_cuda_soa);
}
if (cfg.variant == "soa_shared_memory" || cfg.variant == "all") {
    run_cuda("cuda_soa_shared_memory", kmeans_cuda_soa_shared_memory);
}
#else
            std::cout << "\n[INFO] Build only on CPU (USE_CUDA not defined).\n";
            if (cfg.mode == "cuda") {
                return 1;
            }
#endif
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}