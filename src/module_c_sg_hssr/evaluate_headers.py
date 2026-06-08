from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from core.common import LABEL_COL, LABEL_COL_HEADER, LABEL_SPANNING, area, cell_bbox, center, greedy_match, iou, overlap_ratio
else:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from core.common import LABEL_COL, LABEL_COL_HEADER, LABEL_SPANNING, area, cell_bbox, center, greedy_match, iou, overlap_ratio


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def col_count_for_box(record: dict[str, Any], box: list[float]) -> int:
    cols = [o for o in record.get("raw_objects", []) if o.get("label") == LABEL_COL and area(o.get("bbox", [])) > 1]
    cols = sorted(cols, key=lambda o: center(o["bbox"])[0])
    covered = [idx for idx, col in enumerate(cols) if box[0] - 2 <= center(col["bbox"])[0] <= box[2] + 2]
    return max(1, len(covered))


def annotate_gt(gt_record: dict[str, Any]) -> list[dict[str, Any]]:
    header_boxes = [o["bbox"] for o in gt_record.get("raw_objects", []) if o.get("label") == LABEL_COL_HEADER]
    spanning_boxes = [o["bbox"] for o in gt_record.get("raw_objects", []) if o.get("label") == LABEL_SPANNING]
    out = []
    for cell in gt_record.get("cells", []):
        box = cell_bbox(cell)
        is_header = any(overlap_ratio(box, h) > 0.4 for h in header_boxes)
        span_hit = any(overlap_ratio(box, s) > 0.6 for s in spanning_boxes)
        clone = dict(cell)
        clone["gt_is_column_header"] = bool(is_header)
        clone["gt_colspan"] = col_count_for_box(gt_record, box) if span_hit or is_header else 1
        out.append(clone)
    return out


def evaluate(gt_records: list[dict[str, Any]], pred_records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gt_map = {r["image_id"]: r for r in gt_records}
    pred_map = {r["image_id"]: r for r in pred_records}
    tp = fp = fn = 0
    colspan_total = colspan_correct = 0
    span_tp = span_fp = span_fn = 0
    rows = []
    for image_id, gt_record in gt_map.items():
        pred_record = pred_map.get(image_id, {"cells": []})
        gt_cells = annotate_gt(gt_record)
        pred_cells = pred_record.get("cells", [])
        matches = greedy_match(gt_cells, pred_cells, threshold=0.5)
        image_tp = image_fp = image_fn = 0
        for gi, pi, _ in matches:
            gt_header = bool(gt_cells[gi].get("gt_is_column_header"))
            pred_header = bool(pred_cells[pi].get("is_column_header"))
            if pred_header and gt_header:
                tp += 1
                image_tp += 1
            elif pred_header and not gt_header:
                fp += 1
                image_fp += 1
            elif gt_header and not pred_header:
                fn += 1
                image_fn += 1
            gt_colspan = int(gt_cells[gi].get("gt_colspan") or 1)
            pred_colspan = int(pred_cells[pi].get("colspan") or 1)
            if gt_header or pred_header or gt_colspan > 1 or pred_colspan > 1:
                colspan_total += 1
                if gt_colspan == pred_colspan:
                    colspan_correct += 1
        gt_spans = [o for o in gt_record.get("raw_objects", []) if o.get("label") == LABEL_SPANNING]
        pred_spans = pred_record.get("spanning_annotations", [])
        span_matches = []
        for gi, gt_span in enumerate(gt_spans):
            for pi, pred_span in enumerate(pred_spans):
                score = iou(gt_span.get("bbox", []), pred_span.get("bbox", []))
                if score >= 0.5:
                    span_matches.append((score, gi, pi))
        used_gt = set()
        used_pred = set()
        image_span_tp = 0
        image_colspan_total = 0
        image_colspan_correct = 0
        for score, gi, pi in sorted(span_matches, reverse=True):
            if gi in used_gt or pi in used_pred:
                continue
            used_gt.add(gi)
            used_pred.add(pi)
            span_tp += 1
            image_span_tp += 1
            gt_colspan = col_count_for_box(gt_record, gt_spans[gi].get("bbox", []))
            pred_colspan = int(pred_spans[pi].get("colspan") or 1)
            image_colspan_total += 1
            if gt_colspan == pred_colspan:
                image_colspan_correct += 1
        span_fp += max(0, len(pred_spans) - len(used_pred))
        span_fn += max(0, len(gt_spans) - len(used_gt))
        rows.append(
            {
                "image_id": image_id,
                "matched_cells": len(matches),
                "header_tp": image_tp,
                "header_fp": image_fp,
                "header_fn": image_fn,
                "span_tp": image_span_tp,
                "span_colspan_total": image_colspan_total,
                "span_colspan_correct": image_colspan_correct,
            }
        )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    span_precision = span_tp / (span_tp + span_fp) if span_tp + span_fp else 0.0
    span_recall = span_tp / (span_tp + span_fn) if span_tp + span_fn else 0.0
    span_colspan_total = sum(int(r["span_colspan_total"]) for r in rows)
    span_colspan_correct = sum(int(r["span_colspan_correct"]) for r in rows)
    metrics = {
        "Header Precision": precision,
        "Header Recall": recall,
        "Header F1": f1(precision, recall),
        "Header TP": tp,
        "Header FP": fp,
        "Header FN": fn,
        "Colspan Accuracy": colspan_correct / colspan_total if colspan_total else 0.0,
        "Colspan Evaluated Cells": colspan_total,
        "Spanning Precision": span_precision,
        "Spanning Recall": span_recall,
        "Spanning F1": f1(span_precision, span_recall),
        "Spanning TP": span_tp,
        "Spanning FP": span_fp,
        "Spanning FN": span_fn,
        "Spanning Colspan Accuracy": span_colspan_correct / span_colspan_total if span_colspan_total else 0.0,
        "Matched Spanning Cells": span_colspan_total,
    }
    return metrics, rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate lightweight header/colspan refinement.")
    parser.add_argument("--gt", default="data/FinTabNet.c/annotations/gt_test_converted.json")
    parser.add_argument("--pred", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per_table", default="")
    args = parser.parse_args()

    gt_records = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    pred_records = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    metrics, rows = evaluate(gt_records, pred_records)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)
    if args.per_table:
        with open(args.per_table, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


