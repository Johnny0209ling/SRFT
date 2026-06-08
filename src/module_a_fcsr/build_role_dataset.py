from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from module_a_fcsr.role_rules import ROLE_LABELS, assign_role
else:
    from .role_rules import ROLE_LABELS, assign_role


FIELDNAMES = [
    "image_id",
    "image_path",
    "table_id",
    "cell_id",
    "text",
    "bbox",
    "row_id",
    "col_id",
    "max_row",
    "max_col",
    "image_width",
    "image_height",
    "role",
]


def flatten_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        cells = record.get("cells", [])
        max_row = max([int(c.get("row_id") or 0) for c in cells], default=0)
        max_col = max([int(c.get("col_id") or 0) for c in cells], default=0)
        for cell in cells:
            bbox = cell.get("corrected_bbox") or cell.get("bbox") or [0, 0, 0, 0]
            role = assign_role(cell)
            rows.append(
                {
                    "image_id": record.get("image_id", ""),
                    "image_path": record.get("image_path", ""),
                    "table_id": record.get("image_id", ""),
                    "cell_id": cell.get("cell_id", ""),
                    "text": str(cell.get("text", "") or "").strip(),
                    "bbox": " ".join(str(float(v)) for v in bbox),
                    "row_id": int(cell.get("row_id") or 0),
                    "col_id": int(cell.get("col_id") or 0),
                    "max_row": max_row,
                    "max_col": max_col,
                    "image_width": int(record.get("width") or 0),
                    "image_height": int(record.get("height") or 0),
                    "role": role,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Build weakly labeled financial role dataset.")
    parser.add_argument("--input", required=True, help="GT or prediction JSON with cells.")
    parser.add_argument("--out", required=True, help="Output CSV path.")
    parser.add_argument("--summary", default="", help="Optional JSON summary path.")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        records = json.load(f)
    rows = flatten_records(records)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["role"] for row in rows)
    summary = {
        "input": args.input,
        "output": args.out,
        "num_tables": len(records),
        "num_cells": len(rows),
        "role_counts": {role: counts.get(role, 0) for role in ROLE_LABELS},
    }
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


