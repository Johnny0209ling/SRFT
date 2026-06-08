from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from core.common import greedy_match, read_json, write_csv


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def pair_scores(gt_cells, pred_cells, matches, field):
    gt_by_pred = {pi: gt_cells[gi] for gi, pi, _ in matches}
    matched_preds = [pred_cells[pi] for _, pi, _ in matches]
    if len(matched_preds) < 2:
        return 0.0, 0.0, 0.0
    pred_pairs = set()
    gt_pairs = set()
    for a, b in itertools.combinations(range(len(matched_preds)), 2):
        pa, pb = matched_preds[a], matched_preds[b]
        if pa.get(field) is not None and pa.get(field) == pb.get(field):
            pred_pairs.add((a, b))
        ga, gb = gt_by_pred[[m[1] for m in matches][a]], gt_by_pred[[m[1] for m in matches][b]]
        if ga.get(field) is not None and ga.get(field) == gb.get(field):
            gt_pairs.add((a, b))
    tp = len(pred_pairs & gt_pairs)
    p = tp / len(pred_pairs) if pred_pairs else 0.0
    r = tp / len(gt_pairs) if gt_pairs else 0.0
    return p, r, f1(p, r)


def evaluate_one(gt_records, pred_records, method):
    gt_map = {r["image_id"]: r for r in gt_records}
    pred_map = {r["image_id"]: r for r in pred_records}
    total_gt = total_pred = total_match = 0
    ious = []
    row_ps = []
    row_rs = []
    row_f1s = []
    col_ps = []
    col_rs = []
    col_f1s = []
    for image_id, gt in gt_map.items():
        pred = pred_map.get(image_id, {"cells": []})
        gt_cells = gt.get("cells", [])
        pred_cells = pred.get("cells", [])
        matches = greedy_match(gt_cells, pred_cells)
        total_gt += len(gt_cells)
        total_pred += len(pred_cells)
        total_match += len(matches)
        ious.extend([m[2] for m in matches])
        rp, rr, rf = pair_scores(gt_cells, pred_cells, matches, "row_id")
        cp, cr, cf = pair_scores(gt_cells, pred_cells, matches, "col_id")
        row_ps.append(rp)
        row_rs.append(rr)
        row_f1s.append(rf)
        col_ps.append(cp)
        col_rs.append(cr)
        col_f1s.append(cf)
    precision = total_match / total_pred if total_pred else 0.0
    recall = total_match / total_gt if total_gt else 0.0
    return {
        "Method": method,
        "Cell Precision": round(precision, 6),
        "Cell Recall": round(recall, 6),
        "Cell F1": round(f1(precision, recall), 6),
        "Mean IoU": round(sum(ious) / len(ious), 6) if ious else 0.0,
        "Row Pair Precision": round(sum(row_ps) / len(row_ps), 6) if row_ps else 0.0,
        "Row Pair Recall": round(sum(row_rs) / len(row_rs), 6) if row_rs else 0.0,
        "Row Pair F1": round(sum(row_f1s) / len(row_f1s), 6) if row_f1s else 0.0,
        "Column Pair Precision": round(sum(col_ps) / len(col_ps), 6) if col_ps else 0.0,
        "Column Pair Recall": round(sum(col_rs) / len(col_rs), 6) if col_rs else 0.0,
        "Column Pair F1": round(sum(col_f1s) / len(col_f1s), 6) if col_f1s else 0.0,
        "GT Cells": total_gt,
        "Pred Cells": total_pred,
        "Matched Cells": total_match,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", default="data/FinTabNet.c/annotations/gt_test_converted.json")
    parser.add_argument("--pred", default="experiments/baseline/baseline_predictions.json")
    parser.add_argument("--pred_b", default="experiments/baseline_plus_B/corrected_predictions.json")
    parser.add_argument("--ablation_dir", default="experiments/ablation")
    parser.add_argument("--out", default="experiments/metrics.csv")
    args = parser.parse_args()
    gt = read_json(args.gt)
    rows = []
    if Path(args.pred).exists():
        rows.append(evaluate_one(gt, read_json(args.pred), "TATR baseline"))
    if Path(args.pred_b).exists():
        rows.append(evaluate_one(gt, read_json(args.pred_b), "TATR + MSF-B"))
    for path in sorted(Path(args.ablation_dir).glob("*.json")) if Path(args.ablation_dir).exists() else []:
        rows.append(evaluate_one(gt, read_json(path), path.stem))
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
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


