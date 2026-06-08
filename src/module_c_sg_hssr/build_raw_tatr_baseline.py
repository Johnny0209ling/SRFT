from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from core.common import LABEL_COL_HEADER, LABEL_SPANNING, cell_bbox, overlap_ratio, write_json
    from module_c_sg_hssr.refine_headers import column_intervals, infer_colspan_from_box, row_ids_for_box
else:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from core.common import LABEL_COL_HEADER, LABEL_SPANNING, cell_bbox, overlap_ratio, write_json
    from .refine_headers import column_intervals, infer_colspan_from_box, row_ids_for_box


def baseline_record(record: dict) -> dict:
    cols = column_intervals(record)
    raw_header_boxes = [o["bbox"] for o in record.get("raw_objects", []) if o.get("label") == LABEL_COL_HEADER]
    header_rows = set()
    for cell in record.get("cells", []):
        is_header = any(overlap_ratio(cell_bbox(cell), box) > 0.4 for box in raw_header_boxes)
        cell["is_column_header"] = bool(is_header)
        if is_header:
            header_rows.add(int(cell.get("row_id") or 0))
        cell["header_level"] = None
        cell["colspan"] = 1
        cell["col_start"] = int(cell.get("col_id") or 0)
        cell["col_end"] = int(cell.get("col_id") or 0)
        cell["has_spanning_evidence"] = False
    row_to_level = {row_id: idx for idx, row_id in enumerate(sorted(header_rows))}
    for cell in record.get("cells", []):
        if cell.get("is_column_header"):
            cell["header_level"] = row_to_level.get(int(cell.get("row_id") or 0))

    spans = []
    for idx, obj in enumerate(record.get("raw_objects", [])):
        if obj.get("label") != LABEL_SPANNING:
            continue
        box = obj.get("bbox") or [0, 0, 0, 0]
        colspan, start_col, end_col = infer_colspan_from_box(box, cols)
        rows = row_ids_for_box(record, box)
        if colspan <= 1:
            continue
        spans.append(
            {
                "span_id": f"{record.get('image_id', 'table')}_raw_span_{idx:04d}",
                "bbox": box,
                "score": float(obj.get("score", 1.0)),
                "colspan": int(colspan),
                "col_start": int(start_col),
                "col_end": int(end_col),
                "row_start": min(rows) if rows else None,
                "row_end": max(rows) if rows else None,
                "source": "raw_tatr_spanning_object",
            }
        )
    record["spanning_annotations"] = spans
    record["module_c"] = {
        "baseline": "raw_tatr",
        "header_rows": sorted(header_rows),
        "num_columns": len(cols),
        "num_column_header_cells": sum(1 for c in record.get("cells", []) if c.get("is_column_header")),
        "num_colspan_cells": 0,
        "num_spanning_annotations": len(spans),
    }
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Build raw TATR header/spanning baseline.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary", default="")
    args = parser.parse_args()
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out = [baseline_record(record) for record in records]
    write_json(args.out, out)
    summary = {
        "input": args.input,
        "out": args.out,
        "tables": len(out),
        "column_header_cells": sum(r["module_c"]["num_column_header_cells"] for r in out),
        "spanning_annotations": sum(r["module_c"]["num_spanning_annotations"] for r in out),
    }
    if args.summary:
        write_json(args.summary, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


