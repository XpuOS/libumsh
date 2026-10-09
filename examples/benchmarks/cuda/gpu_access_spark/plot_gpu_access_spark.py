#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def format_size(size):
    units = [
        (1024 ** 3, "GB"),
        (1024 ** 2, "MB"),
        (1024, "KB"),
    ]
    for scale, suffix in units:
        if size >= scale and size % scale == 0:
            return f"{size // scale}{suffix}"
    return f"{size}B"


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "size": int(row["size"]),
                "type": row["type"],
                "coh_config": row["coh_config"],
                "cached_config": row["cached_config"],
                "avg_ms": float(row["avg_ms"]),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Plot gpu_access_spark latency summary.")
    parser.add_argument("summary_csv", help="summary.csv from run_gpu_access_spark_matrix.sh")
    parser.add_argument("--out", default=None, help="Output PNG path")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required for plotting") from exc

    summary_csv = Path(args.summary_csv)
    out_path = Path(args.out) if args.out else summary_csv.with_suffix(".png")
    rows = load_rows(summary_csv)
    if not rows:
        raise SystemExit(f"no rows found in {summary_csv}")

    sizes = sorted({row["size"] for row in rows})
    series = [
        ("coh", "cached", "coh/cache", "#4c78a8", "o"),
        ("coh", "uncached", "coh/noncache", "#f58518", "^"),
        ("noncoh", "cached", "noncoh/cache", "#54a24b", "s"),
        ("noncoh", "uncached", "noncoh/noncache", "#e45756", "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, access_type, title in zip(axes, ["read", "write"], ["GPU Read", "GPU Write"]):
        for coh_config, cached_config, label, color, marker in series:
            points = {
                row["size"]: row["avg_ms"]
                for row in rows
                if row["type"] == access_type
                and row["coh_config"] == coh_config
                and row["cached_config"] == cached_config
            }
            y = [points.get(size) for size in sizes]
            if any(value is not None for value in y):
                ax.plot(sizes, y, label=label, color=color, marker=marker, linewidth=1.8, markersize=5)

        ax.set_title(title, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([format_size(size) for size in sizes], rotation=35, ha="right")
        ax.set_xlabel("Memory Region Size")
        ax.set_ylabel("Latency (ms)")
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    print(out_path)


if __name__ == "__main__":
    main()
