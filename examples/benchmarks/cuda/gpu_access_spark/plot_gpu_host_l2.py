#!/usr/bin/env python3
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Plot GPU host-memory pointer-chasing latency.")
    parser.add_argument("csv_path", help="CSV from benchmark_cuda_gpu_host_l2")
    parser.add_argument("--out", default=None, help="Output PNG path")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required for plotting") from exc

    grouped = defaultdict(list)
    l2_size = None
    with open(args.csv_path, newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            key = (row["memory_type"], int(row["working_set_bytes"]))
            grouped[key].append(float(row["ns_per_access"]))
            l2_size = int(row["l2_cache_bytes"])

    if not grouped or l2_size is None:
        raise SystemExit("input CSV contains no samples")

    colors = {"pageable": "#4c78a8", "pinned": "#f58518", "registered": "#54a24b"}
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for memory_type in ("pageable", "pinned", "registered"):
        points = sorted(
            (size, statistics.median(values))
            for (kind, size), values in grouped.items()
            if kind == memory_type
        )
        if points:
            ax.plot([point[0] for point in points],
                    [point[1] for point in points],
                    marker="o", linewidth=1.8, markersize=4.5,
                    color=colors[memory_type], label=memory_type)

    ax.axvline(l2_size, color="#777777", linestyle="--", linewidth=1.2,
               label=f"reported L2 ({l2_size / 1024 / 1024:.1f} MiB)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Pointer-chain working set (bytes)")
    ax.set_ylabel("Median dependent-load latency (ns)")
    ax.grid(True, which="major", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()

    out_path = Path(args.out) if args.out else Path(args.csv_path).with_suffix(".png")
    fig.savefig(out_path, dpi=180)
    print(out_path)


if __name__ == "__main__":
    main()
