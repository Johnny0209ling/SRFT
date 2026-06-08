from __future__ import annotations

import argparse
import csv
from pathlib import Path

from core.common import write_csv


def metric_lookup(path):
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {row["Method"]: row for row in rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="experiments/metrics.csv")
    parser.add_argument("--out", default="experiments/runtime_cost.csv")
    args = parser.parse_args()

    metrics = metric_lookup(args.metrics)
    baseline = metrics.get("TATR baseline", {})
    msf = metrics.get("TATR + MSF-B", {})
    cleaning = metrics.get("cleaning_only", {})
    rows = [
        {
            "Method": "TATR baseline",
            "TATR inference count": 1,
            "Relative cost": 1.0,
            "Cell Precision": baseline.get("Cell Precision", ""),
            "Cell F1": baseline.get("Cell F1", ""),
            "Mean IoU": baseline.get("Mean IoU", ""),
            "Effect": "fast baseline",
        },
        {
            "Method": "Cleaning only",
            "TATR inference count": 1,
            "Relative cost": 1.0,
            "Cell Precision": cleaning.get("Cell Precision", ""),
            "Cell F1": cleaning.get("Cell F1", ""),
            "Mean IoU": cleaning.get("Mean IoU", ""),
            "Effect": "lightweight precision gain",
        },
        {
            "Method": "MSF-B",
            "TATR inference count": 3,
            "Relative cost": 3.0,
            "Cell Precision": msf.get("Cell Precision", ""),
            "Cell F1": msf.get("Cell F1", ""),
            "Mean IoU": msf.get("Mean IoU", ""),
            "Effect": "higher Precision/F1, higher offline cost",
        },
    ]
    write_csv(
        args.out,
        rows,
        ["Method", "TATR inference count", "Relative cost", "Cell Precision", "Cell F1", "Mean IoU", "Effect"],
    )

    md_path = Path(args.out).with_suffix(".md")
    lines = [
        "# Runtime / Cost Analysis",
        "",
        "| Method | TATR inference count | Relative cost | Cell Precision | Cell F1 | Mean IoU | Effect |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['Method']} | {row['TATR inference count']}x | {float(row['Relative cost']):.1f} | "
            f"{row['Cell Precision']} | {row['Cell F1']} | {row['Mean IoU']} | {row['Effect']} |"
        )
    lines.extend(
        [
            "",
            "MSF-B runs TATR three times for each image because it uses scales 0.85, 1.00, and 1.15. "
            "It is therefore more suitable for offline financial document processing where accuracy is more important than real-time speed. "
            "If inference speed is the primary requirement, Cleaning only can be used as a lightweight alternative.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


