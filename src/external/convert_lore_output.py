from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from core.common import normalize_bbox, read_json, write_json


def parse_center_line(line: str) -> list[float] | None:
    points = []
    for part in line.strip().split(";"):
        if not part:
            continue
        xy = part.split(",")
        if len(xy) != 2:
            return None
        points.append((float(xy[0]), float(xy[1])))
    if len(points) != 4:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def parse_logi_line(line: str) -> tuple[int, int, int, int] | None:
    parts = [p.strip() for p in line.strip().split(",") if p.strip()]
    if len(parts) != 4:
        return None
    vals = tuple(int(float(p)) for p in parts)
    return vals


def candidate_names(image_path: str) -> list[str]:
    name = Path(image_path).name
    stem = Path(image_path).stem
    return [name, f"{name}.txt", f"{stem}.txt"]


def find_output_file(directory: Path, image_path: str) -> Path | None:
    for name in candidate_names(image_path):
        path = directory / name
        if path.exists():
            return path
    return None


def convert_record(item: dict, center_dir: Path, logi_dir: Path) -> dict:
    center_path = find_output_file(center_dir, item["image_path"])
    logi_path = find_output_file(logi_dir, item["image_path"])
    image = Image.open(item["image_path"])
    width, height = image.size
    cells = []

    if center_path and logi_path:
        center_lines = center_path.read_text(encoding="utf-8").splitlines()
        logi_lines = logi_path.read_text(encoding="utf-8").splitlines()
        for idx, (center_line, logi_line) in enumerate(zip(center_lines, logi_lines)):
            bbox = parse_center_line(center_line)
            logi = parse_logi_line(logi_line)
            if bbox is None or logi is None:
                continue
            row_start, col_start, row_end, col_end = logi
            cells.append(
                {
                    "cell_id": f"lore_{idx:04d}",
                    "bbox": normalize_bbox(bbox, width, height),
                    "score": 1.0,
                    "row_id": row_start,
                    "col_id": col_start,
                    "row_start": row_start,
                    "col_start": col_start,
                    "row_end": row_end,
                    "col_end": col_end,
                    "text": "",
                    "label": "cell",
                }
            )

    return {
        "image_id": item["image_id"],
        "image_path": item["image_path"],
        "table_bbox": [0, 0, width, height],
        "width": width,
        "height": height,
        "cells": cells,
        "raw_objects": [],
        "diagnostics": {
            "cells": len(cells),
            "center_file": str(center_path) if center_path else "",
            "logi_file": str(logi_path) if logi_path else "",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/FinTabNet.c/small_manifest.json")
    parser.add_argument("--center_dir", required=True)
    parser.add_argument("--logi_dir", required=True)
    parser.add_argument("--out", default="experiments/lore/lore_predictions.json")
    args = parser.parse_args()

    manifest = read_json(args.manifest)
    center_dir = Path(args.center_dir)
    logi_dir = Path(args.logi_dir)
    records = [convert_record(item, center_dir, logi_dir) for item in manifest]
    write_json(args.out, records)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


