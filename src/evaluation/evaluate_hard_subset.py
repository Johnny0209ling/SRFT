from __future__ import annotations

import argparse
from pathlib import Path

from core.common import cell_bbox, greedy_match, iou, read_json, write_csv, write_json
from evaluation.evaluate import evaluate_one


def duplicate_count(cells, threshold=0.8):
    count = 0
    for i, left in enumerate(cells):
        for right in cells[i + 1 :]:
            if iou(cell_bbox(left), cell_bbox(right)) > threshold:
                count += 1
    return count


def baseline_image_stats(gt_record, pred_record):
    gt_cells = gt_record.get("cells", [])
    pred_cells = pred_record.get("cells", [])
    matches = greedy_match(gt_cells, pred_cells)
    precision = len(matches) / len(pred_cells) if pred_cells else 0.0
    recall = len(matches) / len(gt_cells) if gt_cells else 0.0
    mean_iou = sum(m[2] for m in matches) / len(matches) if matches else 0.0
    gt_count = len(gt_cells)
    pred_count = len(pred_cells)
    ratio = pred_count / gt_count if gt_count else 0.0
    dup = duplicate_count(pred_cells)
    hard_reasons = []
    if precision < 0.85:
        hard_reasons.append("low_precision")
    if mean_iou < 0.85:
        hard_reasons.append("low_mean_iou")
    if dup > 0:
        hard_reasons.append("duplicate_boxes")
    if ratio < 0.75 or ratio > 1.25:
        hard_reasons.append("abnormal_pred_count")
    return {
        "image_id": gt_record["image_id"],
        "baseline_precision": round(precision, 6),
        "baseline_recall": round(recall, 6),
        "baseline_mean_iou": round(mean_iou, 6),
        "gt_cells": gt_count,
        "pred_cells": pred_count,
        "pred_gt_ratio": round(ratio, 6),
        "duplicate_pairs": dup,
        "hard_reasons": ";".join(hard_reasons),
        "is_hard": bool(hard_reasons),
    }


def subset_records(records, ids):
    id_set = set(ids)
    return [r for r in records if r["image_id"] in id_set]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", default="data/FinTabNet.c/annotations/gt_test_converted.json")
    parser.add_argument("--pred", default="experiments/baseline/baseline_predictions.json")
    parser.add_argument("--pred_b", default="experiments/baseline_plus_B/corrected_predictions.json")
    parser.add_argument("--ablation_dir", default="experiments/ablation")
    parser.add_argument("--out", default="experiments/hard_subset_metrics.csv")
    parser.add_argument("--out_ids", default="experiments/hard_subset_ids.json")
    parser.add_argument("--out_details", default="experiments/hard_subset_details.csv")
    args = parser.parse_args()

    gt = read_json(args.gt)
    baseline = read_json(args.pred)
    pred_b = read_json(args.pred_b)
    gt_map = {r["image_id"]: r for r in gt}
    pred_map = {r["image_id"]: r for r in baseline}
    details = [baseline_image_stats(gt_map[image_id], pred_map.get(image_id, {"cells": []})) for image_id in gt_map]
    hard_ids = [row["image_id"] for row in details if row["is_hard"]]

    rows = []
    hard_gt = subset_records(gt, hard_ids)
    if hard_ids:
        rows.append(evaluate_one(hard_gt, subset_records(baseline, hard_ids), "TATR baseline hard subset"))
        rows.append(evaluate_one(hard_gt, subset_records(pred_b, hard_ids), "TATR + MSF-B hard subset"))
        for path in sorted(Path(args.ablation_dir).glob("*.json")) if Path(args.ablation_dir).exists() else []:
            rows.append(evaluate_one(hard_gt, subset_records(read_json(path), hard_ids), f"{path.stem} hard subset"))

    fieldnames = [
        "Method",
        "Cell Precision",
        "Cell Recall",
        "Cell F1",
        "Mean IoU",
        "Row Pair Precision",
        "Row Pair Recall",
        "Row Pair F1",
        "Column Pair Precision",
        "Column Pair Recall",
        "Column Pair F1",
        "GT Cells",
        "Pred Cells",
        "Matched Cells",
    ]
    write_csv(args.out, rows, fieldnames)
    write_json(args.out_ids, hard_ids)
    write_csv(
        args.out_details,
        details,
        [
            "image_id",
            "baseline_precision",
            "baseline_recall",
            "baseline_mean_iou",
            "gt_cells",
            "pred_cells",
            "pred_gt_ratio",
            "duplicate_pairs",
            "hard_reasons",
            "is_hard",
        ],
    )
    print(f"Wrote {args.out} ({len(hard_ids)} hard samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


