from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from core.common import LABEL_COL, LABEL_COL_HEADER, LABEL_SPANNING, area, cell_bbox, center, iou, overlap_ratio, write_json
else:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from core.common import LABEL_COL, LABEL_COL_HEADER, LABEL_SPANNING, area, cell_bbox, center, iou, overlap_ratio, write_json


def column_intervals(record: dict[str, Any]) -> list[tuple[int, list[float]]]:
    cols = [o for o in record.get("raw_objects", []) if o.get("label") == LABEL_COL and area(o.get("bbox", [])) > 1]
    cols = sorted(cols, key=lambda o: center(o["bbox"])[0])
    if cols:
        return [(idx, col["bbox"]) for idx, col in enumerate(cols)]
    cells = record.get("cells", [])
    max_col = max([int(c.get("col_id") or 0) for c in cells], default=-1)
    out = []
    for col_id in range(max_col + 1):
        col_cells = [c for c in cells if int(c.get("col_id") or 0) == col_id]
        if not col_cells:
            continue
        xs0 = [cell_bbox(c)[0] for c in col_cells]
        xs1 = [cell_bbox(c)[2] for c in col_cells]
        ys0 = [cell_bbox(c)[1] for c in col_cells]
        ys1 = [cell_bbox(c)[3] for c in col_cells]
        out.append((col_id, [min(xs0), min(ys0), max(xs1), max(ys1)]))
    return out


def infer_header_rows(record: dict[str, Any]) -> set[int]:
    cells = record.get("cells", [])
    raw_headers = [o["bbox"] for o in record.get("raw_objects", []) if o.get("label") == LABEL_COL_HEADER]
    by_row: dict[int, list[dict[str, Any]]] = {}
    for cell in cells:
        by_row.setdefault(int(cell.get("row_id") or 0), []).append(cell)

    header_rows: set[int] = set()
    for row_id, row_cells in by_row.items():
        if row_id > 4:
            continue
        total = max(len(row_cells), 1)
        role_counts: dict[str, int] = {}
        raw_hits = 0
        for cell in row_cells:
            role = str(cell.get("role") or "")
            role_counts[role] = role_counts.get(role, 0) + 1
            if any(overlap_ratio(cell_bbox(cell), box) > 0.4 for box in raw_headers):
                raw_hits += 1
        header_ratio = role_counts.get("header", 0) / total
        unit_ratio = role_counts.get("unit", 0) / total
        amount_ratio = role_counts.get("amount", 0) / total
        item_ratio = role_counts.get("item", 0) / total
        total_ratio = role_counts.get("total", 0) / total
        raw_ratio = raw_hits / total
        data_like_ratio = amount_ratio + item_ratio + total_ratio
        if unit_ratio >= 0.5:
            continue
        if data_like_ratio >= 0.5 and header_ratio < 0.4:
            continue
        if header_ratio >= 0.35 or (raw_ratio >= 0.6 and data_like_ratio < 0.5):
            header_rows.add(row_id)

    if not header_rows:
        return set()
    first_rows = set()
    for row_id in sorted(header_rows):
        if row_id <= max(header_rows):
            first_rows.add(row_id)
    return first_rows


def raw_tatr_header_rows(record: dict[str, Any]) -> set[int]:
    cells = record.get("cells", [])
    raw_headers = [o["bbox"] for o in record.get("raw_objects", []) if o.get("label") == LABEL_COL_HEADER]
    rows = set()
    for cell in cells:
        if any(overlap_ratio(cell_bbox(cell), box) > 0.4 for box in raw_headers):
            rows.add(int(cell.get("row_id") or 0))
    return rows


def is_raw_tatr_header_cell(record: dict[str, Any], cell: dict[str, Any]) -> bool:
    raw_headers = [o["bbox"] for o in record.get("raw_objects", []) if o.get("label") == LABEL_COL_HEADER]
    return any(overlap_ratio(cell_bbox(cell), box) > 0.4 for box in raw_headers)


def infer_colspan_from_box(box: list[float], cols: list[tuple[int, list[float]]]) -> tuple[int, int, int]:
    covered = []
    for col_id, col_box in cols:
        cx = center(col_box)[0]
        col_width = max(col_box[2] - col_box[0], 1.0)
        horizontal_overlap = max(0.0, min(box[2], col_box[2]) - max(box[0], col_box[0]))
        horizontal_hit = box[0] - 2 <= cx <= box[2] + 2
        overlap = horizontal_overlap / col_width > 0.35
        if horizontal_hit or overlap:
            covered.append(col_id)
    if not covered:
        return 1, 0, 0
    return max(1, len(set(covered))), min(covered), max(covered)


def infer_colspan(cell: dict[str, Any], cols: list[tuple[int, list[float]]]) -> tuple[int, int, int]:
    box = cell_bbox(cell)
    colspan, start_col, end_col = infer_colspan_from_box(box, cols)
    if not cols:
        col_id = int(cell.get("col_id") or 0)
        return 1, col_id, col_id
    return colspan, start_col, end_col


def row_ids_for_box(record: dict[str, Any], box: list[float]) -> list[int]:
    rows = []
    for cell in record.get("cells", []):
        row_id = int(cell.get("row_id") or 0)
        cy = center(cell_bbox(cell))[1]
        if box[1] - 2 <= cy <= box[3] + 2:
            rows.append(row_id)
    return sorted(set(rows))


def semantic_span_support(record: dict[str, Any], box: list[float], header_rows: set[int]) -> tuple[float, str]:
    touched = []
    for cell in record.get("cells", []):
        cbox = cell_bbox(cell)
        if overlap_ratio(cbox, box) > 0.35 or overlap_ratio(box, cbox) > 0.2:
            touched.append(cell)
    if not touched:
        return 0.0, "no_overlapping_cells"
    total = len(touched)
    header_like = sum(1 for c in touched if c.get("role") == "header")
    unit_like = sum(1 for c in touched if c.get("role") == "unit")
    data_like = sum(1 for c in touched if c.get("role") in {"amount", "item", "total"})
    rows = {int(c.get("row_id") or 0) for c in touched}
    header_overlap = bool(rows & header_rows)
    support = 0.0
    reasons = []
    if header_overlap:
        support += 0.25
        reasons.append("overlaps_header_rows")
    if header_like / total >= 0.3:
        support += 0.35
        reasons.append("header_role_support")
    if unit_like / total >= 0.5:
        support -= 0.25
        reasons.append("mostly_unit")
    if data_like / total >= 0.75 and not header_overlap:
        support -= 0.35
        reasons.append("mostly_data_like")
    return max(-0.5, min(0.75, support)), ",".join(reasons) or "neutral"


def risk_level(score: float, semantic_support: float) -> str:
    final_score = score + semantic_support
    if score >= 0.8:
        return "low"
    if final_score >= 0.65:
        return "low"
    if final_score >= 0.45:
        return "medium"
    return "high"


def build_spanning_annotations(record: dict[str, Any], cols: list[tuple[int, list[float]]], header_rows: set[int]) -> list[dict[str, Any]]:
    annotations = []
    for idx, obj in enumerate(record.get("raw_objects", [])):
        if obj.get("label") != LABEL_SPANNING:
            continue
        score = float(obj.get("score", 1.0))
        if score < 0.2:
            continue
        box = obj.get("bbox") or [0, 0, 0, 0]
        rows = row_ids_for_box(record, box)
        colspan, start_col, end_col = infer_colspan_from_box(box, cols)
        if colspan <= 1:
            continue
        support, reason = semantic_span_support(record, box, header_rows)
        final_score = score + support
        risk = risk_level(score, support)
        keep = score >= 0.8 or final_score >= 0.35
        if not keep:
            continue
        annotations.append(
            {
                "span_id": f"{record.get('image_id', 'table')}_span_{idx:04d}",
                "bbox": box,
                "score": score,
                "semantic_support": support,
                "semantic_reason": reason,
                "final_score": final_score,
                "semantic_risk": risk,
                "colspan": int(colspan),
                "col_start": int(start_col),
                "col_end": int(end_col),
                "row_start": min(rows) if rows else None,
                "row_end": max(rows) if rows else None,
                "source": "module_c_semantic_reranked_spanning_object",
            }
        )
    return annotations


def refine_record(record: dict[str, Any]) -> dict[str, Any]:
    cols = column_intervals(record)
    semantic_header_rows = infer_header_rows(record)
    raw_header_rows = raw_tatr_header_rows(record)
    output_header_rows = raw_header_rows
    spanning_annotations = build_spanning_annotations(record, cols, semantic_header_rows or output_header_rows)
    spanning_boxes = [span["bbox"] for span in spanning_annotations]
    row_to_level = {row_id: idx for idx, row_id in enumerate(sorted(output_header_rows))}
    for cell in record.get("cells", []):
        row_id = int(cell.get("row_id") or 0)
        role = cell.get("role")
        box = cell_bbox(cell)
        if raw_header_rows:
            is_header = is_raw_tatr_header_cell(record, cell)
        else:
            is_header = row_id in output_header_rows
        has_spanning_object = any(iou(box, span) > 0.35 or overlap_ratio(box, span) > 0.6 for span in spanning_boxes)
        colspan, start_col, end_col = infer_colspan(cell, cols)
        if has_spanning_object and colspan < 2:
            span = max(spanning_boxes, key=lambda b: overlap_ratio(box, b), default=None)
            if span:
                colspan, start_col, end_col = infer_colspan_from_box(span, cols)
        cell["is_column_header"] = bool(is_header)
        cell["header_level"] = row_to_level.get(row_id) if is_header else None
        cell["colspan"] = int(colspan if has_spanning_object else 1)
        cell["col_start"] = int(start_col)
        cell["col_end"] = int(end_col)
        cell["has_spanning_evidence"] = bool(has_spanning_object)
    record["spanning_annotations"] = spanning_annotations
    record["module_c"] = {
        "header_rows": sorted(output_header_rows),
        "semantic_header_rows": sorted(semantic_header_rows),
        "raw_header_rows": sorted(raw_header_rows),
        "header_strategy": "preserve_raw_tatr_header_then_semantic_fallback",
        "num_columns": len(cols),
        "num_column_header_cells": sum(1 for c in record.get("cells", []) if c.get("is_column_header")),
        "num_colspan_cells": sum(1 for c in record.get("cells", []) if int(c.get("colspan") or 1) > 1),
        "num_spanning_annotations": len(spanning_annotations),
        "num_high_risk_spans": sum(1 for s in spanning_annotations if s.get("semantic_risk") == "high"),
        "num_medium_risk_spans": sum(1 for s in spanning_annotations if s.get("semantic_risk") == "medium"),
        "num_low_risk_spans": sum(1 for s in spanning_annotations if s.get("semantic_risk") == "low"),
    }
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Refine column header and colspan attributes.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary", default="")
    args = parser.parse_args()

    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    refined = [refine_record(record) for record in records]
    write_json(args.out, refined)
    summary = {
        "input": args.input,
        "out": args.out,
        "tables": len(refined),
        "column_header_cells": sum(r["module_c"]["num_column_header_cells"] for r in refined),
        "colspan_cells": sum(r["module_c"]["num_colspan_cells"] for r in refined),
        "spanning_annotations": sum(r["module_c"]["num_spanning_annotations"] for r in refined),
        "high_risk_spans": sum(r["module_c"]["num_high_risk_spans"] for r in refined),
        "medium_risk_spans": sum(r["module_c"]["num_medium_risk_spans"] for r in refined),
        "low_risk_spans": sum(r["module_c"]["num_low_risk_spans"] for r in refined),
    }
    if args.summary:
        write_json(args.summary, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


