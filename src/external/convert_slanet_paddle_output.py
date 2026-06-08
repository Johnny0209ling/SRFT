from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from core.common import normalize_bbox, read_json, write_json


def polygon_to_bbox(points: list[float], width: int | None = None, height: int | None = None) -> list[float]:
    xs = [float(points[i]) for i in range(0, len(points), 2)]
    ys = [float(points[i]) for i in range(1, len(points), 2)]
    return normalize_bbox([min(xs), min(ys), max(xs), max(ys)], width, height)


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def median_size(cells: list[dict[str, Any]], axis: str) -> float:
    if axis == "y":
        values = [c["bbox"][3] - c["bbox"][1] for c in cells]
    else:
        values = [c["bbox"][2] - c["bbox"][0] for c in cells]
    values = [v for v in values if v > 0]
    return statistics.median(values) if values else 12.0


def assign_axis_ids(cells: list[dict[str, Any]], axis: str, field: str) -> None:
    idx = 1 if axis == "y" else 0
    threshold = max(6.0, median_size(cells, axis) * 0.45)
    ordered = sorted(cells, key=lambda c: center(c["bbox"])[idx])
    groups: list[list[dict[str, Any]]] = []
    for cell in ordered:
        value = center(cell["bbox"])[idx]
        if not groups:
            groups.append([cell])
            continue
        group_values = [center(c["bbox"])[idx] for c in groups[-1]]
        if abs(value - statistics.median(group_values)) <= threshold:
            groups[-1].append(cell)
        else:
            groups.append([cell])
    for group_id, group in enumerate(groups):
        for cell in group:
            cell[field] = group_id


def load_result(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "res" in data and isinstance(data["res"], dict):
        return data["res"]
    return data


def image_id_from_result(path: Path, result: dict[str, Any]) -> str:
    input_path = result.get("input_path")
    if input_path:
        return Path(str(input_path)).stem
    name = path.stem
    return name.removesuffix("_res")


def convert_one(path: Path, gt_map: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    result = load_result(path)
    image_id = image_id_from_result(path, result)
    gt_record = gt_map.get(image_id)
    if gt_record is None:
        return None
    width = int(gt_record.get("width") or 0)
    height = int(gt_record.get("height") or 0)
    cells = []
    for idx, points in enumerate(result.get("bbox", []) or []):
        if not isinstance(points, list) or len(points) != 8:
            continue
        bbox = polygon_to_bbox(points, width, height)
        if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) < 4:
            continue
        cells.append(
            {
                "cell_id": f"slanet_{idx:04d}",
                "bbox": bbox,
                "score": float(result.get("structure_score", 1.0)),
                "row_id": None,
                "col_id": None,
                "text": "",
                "label": "cell",
            }
        )
    assign_axis_ids(cells, "y", "row_id")
    assign_axis_ids(cells, "x", "col_id")
    cells.sort(key=lambda c: (c["row_id"], c["col_id"], c["bbox"][1], c["bbox"][0]))
    for idx, cell in enumerate(cells):
        cell["cell_id"] = f"slanet_{idx:04d}"
    return {
        "image_id": image_id,
        "image_path": gt_record.get("image_path") or result.get("input_path", ""),
        "table_bbox": gt_record.get("table_bbox", [0, 0, width, height]),
        "width": width,
        "height": height,
        "cells": cells,
        "structure": result.get("structure", []),
        "structure_score": float(result.get("structure_score", 1.0)),
        "source": "SLANet_plus_paddle_static",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert PaddleOCR SLANet_plus JSON outputs to the unified cell format.")
    parser.add_argument("--input_dir", default="experiments/slanet_plus_paddle")
    parser.add_argument("--gt", default="data/FinTabNet.c/annotations/gt_test_converted.json")
    parser.add_argument("--out", default="experiments/slanet_plus_paddle/slanet_plus_predictions.json")
    args = parser.parse_args()

    gt_records = read_json(args.gt)
    gt_map = {r["image_id"]: r for r in gt_records}
    input_dir = Path(args.input_dir)
    predictions = []
    skipped = []
    for path in sorted(input_dir.glob("*_res.json")):
        converted = convert_one(path, gt_map)
        if converted is None:
            skipped.append(str(path))
        else:
            predictions.append(converted)

    write_json(args.out, predictions)
    summary = {
        "input_dir": str(input_dir),
        "output": args.out,
        "converted_records": len(predictions),
        "skipped_records": len(skipped),
        "total_pred_cells": sum(len(r.get("cells", [])) for r in predictions),
        "skipped_files": skipped,
    }
    write_json(str(Path(args.out).with_suffix(".summary.json")), summary)
    print(f"Wrote {args.out}")
    print(f"Converted records: {len(predictions)}")
    print(f"Pred cells: {summary['total_pred_cells']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


