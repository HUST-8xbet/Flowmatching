import argparse
import csv
from pathlib import Path

import numpy as np


def read_hv_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {key: float(value) for key, value in rows[0].items() if value != ""}


def main():
    parser = argparse.ArgumentParser(
        description="Summarize HV mean/std across seed folders."
    )
    parser.add_argument(
        "--result-dir",
        required=True,
        help="Task result dir, e.g. results/dtlz1_5seeds/DTLZ1-Exact-v0",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    files = sorted(result_dir.glob("seed_*/hv_results.csv"))
    if not files:
        raise FileNotFoundError(f"No seed_*/hv_results.csv files found in {result_dir}")

    rows = [read_hv_csv(path) for path in files]
    keys = [key for key in rows[0] if key.startswith("hypervolume/")]

    summary = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows if key in row], dtype=float)
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "n": int(len(values)),
        }

    print(f"Found {len(files)} seeds in {result_dir}")
    for key, stats in summary.items():
        print(
            f"{key}: {stats['mean']:.6f} +/- {stats['std']:.6f} "
            f"(n={stats['n']})"
        )

    out = Path(args.out) if args.out else result_dir / "hv_summary.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean", "std", "n"])
        writer.writeheader()
        for key, stats in summary.items():
            writer.writerow({"metric": key, **stats})
    print(f"Saved summary to {out}")


if __name__ == "__main__":
    main()
