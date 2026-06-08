from __future__ import annotations

import argparse

from core.common import read_json, write_csv
from evaluation.evaluate import evaluate_one
from module_b_mdscf.run_msf_B import build_predictions


SETTINGS = [
    ("1.00 only", [1.0], "baseline"),
    ("0.85 + 1.00", [0.85, 1.0], "wbf"),
    ("1.00 + 1.15", [1.0, 1.15], "wbf"),
    ("0.85 + 1.00 + 1.15", [0.85, 1.0, 1.15], "wbf"),
]


def filter_scales(scale_records, scales):
    wanted = set(scales)
    filtered = []
    for record in scale_records:
        new_record = dict(record)
        new_record["scale_outputs"] = [
            output for output in record.get("scale_outputs", []) if float(output.get("scale")) in wanted
        ]
        filtered.append(new_record)
    return filtered


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", default="data/FinTabNet.c/annotations/gt_test_converted.json")
    parser.add_argument("--baseline", default="experiments/baseline/baseline_predictions.json")
    parser.add_argument("--cache", default="experiments/msf_B/multiscale_raw_predictions.json")
    parser.add_argument("--out", default="experiments/scale_ablation.csv")
    parser.add_argument("--fusion_iou", type=float, default=0.45)
    args = parser.parse_args()

    gt = read_json(args.gt)
    baseline = read_json(args.baseline)
    scale_records = read_json(args.cache)
    rows = []
    for setting, scales, method in SETTINGS:
        if method == "baseline":
            metrics = evaluate_one(gt, baseline, setting)
            pred_cells = metrics["Pred Cells"]
            matched = metrics["Matched Cells"]
        else:
            predictions = build_predictions(filter_scales(scale_records, scales), "wbf", True, args.fusion_iou)
            metrics = evaluate_one(gt, predictions, setting)
            pred_cells = metrics["Pred Cells"]
            matched = metrics["Matched Cells"]
        rows.append(
            {
                "Scale setting": setting,
                "Inference count": len(scales),
                "Cell Precision": metrics["Cell Precision"],
                "Cell F1": metrics["Cell F1"],
                "Mean IoU": metrics["Mean IoU"],
                "Pred Cells": pred_cells,
                "Matched Cells": matched,
            }
        )
    write_csv(
        args.out,
        rows,
        [
            "Scale setting",
            "Inference count",
            "Cell Precision",
            "Cell F1",
            "Mean IoU",
            "Pred Cells",
            "Matched Cells",
        ],
    )
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


