#!/usr/bin/env python3
"""
Generate synthetic k-means binary dataset:
  Header: 3 x uint32 little-endian [N, D, K] (12 byte)
  Body: N * D x float32 little-endian in row-major order (AoS)
"""

import argparse
from pathlib import Path
import numpy as np
from sklearn.datasets import make_blobs

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic k-means binary dataset.")
    parser.add_argument("--n", type=int, default=100_000, help="Number of points (N)")
    parser.add_argument("--d", type=int, default=2, help="Number of dimensions (D)")
    parser.add_argument("--k", type=int, default=8, help="Number of clusters (K)")
    parser.add_argument("--std", type=float, default=1.0, help="Cluster standard deviation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=Path, default=Path("data/blobs.bin"), help="Output .bin path")
    parser.add_argument("--plot", type=Path, default=None, help="Optional PNG preview path (only for D=2)")
    args = parser.parse_args()

    X, y, centers = make_blobs(
        n_samples=args.n,
        n_features=args.d,
        centers=args.k,
        cluster_std=args.std,
        random_state=args.seed,
        return_centers=True,
    )
    X_f32 = np.ascontiguousarray(X, dtype="<f4") # FP32, native of GPUs (e.g. T4 of Google Colab).

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        header = np.array([args.n, args.d, args.k], dtype="<u4")
        header.tofile(f)
        X_f32.tofile(f)

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved {args.out} | N={args.n}, D={args.d}, K={args.k} | {size_mb:.2f} MiB")

    if args.plot is not None:
        if args.d != 2:
            print("Warning: --plot is supported only for D=2; skipping plot.")
        else:
            import matplotlib.pyplot as plt

            args.plot.parent.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(args.seed)
            idx = rng.choice(args.n, size=min(args.n, 20_000), replace=False)

            plt.figure(figsize=(6, 5), dpi=150)
            plt.scatter(X_f32[idx, 0], X_f32[idx, 1], c=y[idx], s=3, alpha=0.5, cmap="tab20")
            plt.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=90, label="True centers")
            plt.title(f"Synthetic blobs (N={args.n}, D=2, K={args.k})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(args.plot, dpi=150)
            plt.close()
            print(f"Saved preview plot to {args.plot}")

if __name__ == "__main__":
    main()