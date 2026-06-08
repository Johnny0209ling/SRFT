from __future__ import annotations

import csv
import json
import math
import os
import statistics
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")


LABEL_ROW = "table row"
LABEL_COL = "table column"
LABEL_TABLE = "table"
LABEL_SPANNING = "table spanning cell"
LABEL_COL_HEADER = "table column header"
LABEL_PROJECTED_HEADER = "table projected row header"


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data: Any) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_log(path: str | Path, text: str) -> None:
    ensure_parent(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def resolve_model_dir(model_dir: str | Path) -> Path:
    root = Path(model_dir)
    if (root / "config.json").exists():
        return root
    matches = [p.parent for p in root.rglob("config.json")]
    for p in matches:
        if (p / "model.safetensors").exists() and (p / "preprocessor_config.json").exists():
            return p
    return root


def structure_tar_path(data_dir: str | Path) -> Path:
    data_dir = Path(data_dir)
    return data_dir / "FinTabNet.c-Structure.tar.gz"


def is_lfs_pointer(path: str | Path) -> bool:
    p = Path(path)
    if not p.exists() or p.is_dir() or p.stat().st_size > 4096:
        return False
    try:
        with open(p, "rb") as f:
            head = f.read(256)
        return head.startswith(b"version https://git-lfs.github.com/spec/v1")
    except OSError:
        return False


def bbox_from_xml_object(obj: ET.Element) -> list[float]:
    box = obj.find("bndbox")
    if box is None:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        float(box.findtext("xmin", "0")),
        float(box.findtext("ymin", "0")),
        float(box.findtext("xmax", "0")),
        float(box.findtext("ymax", "0")),
    ]


def parse_xml_annotation(xml_bytes: bytes) -> dict[str, Any]:
    root = ET.fromstring(xml_bytes)
    width = int(float(root.findtext("size/width", "0")))
    height = int(float(root.findtext("size/height", "0")))
    filename = root.findtext("filename", "")
    objects: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name", "") or "").strip()
        objects.append({"label": name, "bbox": bbox_from_xml_object(obj), "score": 1.0})
    table_boxes = [o["bbox"] for o in objects if o["label"] == LABEL_TABLE]
    table_bbox = table_boxes[0] if table_boxes else [0.0, 0.0, float(width), float(height)]
    return {
        "filename": filename,
        "width": width,
        "height": height,
        "table_bbox": table_bbox,
        "objects": objects,
    }


def normalize_bbox(box: list[float], width: float | None = None, height: float | None = None) -> list[float]:
    x0, y0, x1, y1 = [float(v) for v in box]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if width is not None:
        x0, x1 = max(0.0, x0), min(float(width), x1)
    if height is not None:
        y0, y1 = max(0.0, y0), min(float(height), y1)
    return [x0, y0, x1, y1]


def area(box: list[float]) -> float:
    x0, y0, x1, y1 = box
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def intersection(box_a: list[float], box_b: list[float]) -> list[float]:
    return [
        max(box_a[0], box_b[0]),
        max(box_a[1], box_b[1]),
        min(box_a[2], box_b[2]),
        min(box_a[3], box_b[3]),
    ]


def iou(box_a: list[float], box_b: list[float]) -> float:
    inter = area(intersection(box_a, box_b))
    if inter <= 0:
        return 0.0
    union = area(box_a) + area(box_b) - inter
    return inter / union if union > 0 else 0.0


def overlap_ratio(box_a: list[float], box_b: list[float]) -> float:
    inter = area(intersection(box_a, box_b))
    denom = min(area(box_a), area(box_b))
    return inter / denom if denom > 0 else 0.0


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def median(values: list[float], default: float = 0.0) -> float:
    return statistics.median(values) if values else default


def objects_to_cells(objects: list[dict[str, Any]], image_id: str, width: int, height: int) -> list[dict[str, Any]]:
    rows = [o for o in objects if o.get("label") == LABEL_ROW and area(o.get("bbox", [])) > 1]
    cols = [o for o in objects if o.get("label") == LABEL_COL and area(o.get("bbox", [])) > 1]
    rows = sorted(rows, key=lambda o: center(o["bbox"])[1])
    cols = sorted(cols, key=lambda o: center(o["bbox"])[0])
    cells: list[dict[str, Any]] = []
    for r_idx, row in enumerate(rows):
        for c_idx, col in enumerate(cols):
            box = normalize_bbox(intersection(row["bbox"], col["bbox"]), width, height)
            if area(box) < 4:
                continue
            score = min(float(row.get("score", 1.0)), float(col.get("score", 1.0)))
            cells.append(
                {
                    "cell_id": f"{image_id}_cell_{len(cells):04d}",
                    "bbox": box,
                    "score": score,
                    "row_id": r_idx,
                    "col_id": c_idx,
                    "text": "",
                    "label": "cell",
                }
            )
    return cells


def assign_text_from_words(cells: list[dict[str, Any]], words: list[dict[str, Any]]) -> None:
    for cell in cells:
        parts = []
        for word in words:
            wbox = word.get("bbox") or []
            if len(wbox) == 4 and overlap_ratio(cell["bbox"], wbox) > 0.5:
                text = str(word.get("text", "")).strip()
                if text:
                    parts.append(text)
        cell["text"] = " ".join(parts)


def cell_bbox(cell: dict[str, Any]) -> list[float]:
    return cell.get("corrected_bbox") or cell.get("bbox") or [0, 0, 0, 0]


def greedy_match(gt_cells: list[dict[str, Any]], pred_cells: list[dict[str, Any]], threshold: float = 0.5) -> list[tuple[int, int, float]]:
    candidates = []
    for gi, gt in enumerate(gt_cells):
        for pi, pred in enumerate(pred_cells):
            score = iou(cell_bbox(gt), cell_bbox(pred))
            if score >= threshold:
                candidates.append((score, gi, pi))
    matches = []
    used_gt = set()
    used_pred = set()
    for score, gi, pi in sorted(candidates, reverse=True):
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches.append((gi, pi, score))
    return matches


def cluster_by_center(cells: list[dict[str, Any]], axis: str, threshold: float) -> dict[int, list[dict[str, Any]]]:
    idx = 1 if axis == "y" else 0
    ordered = sorted(cells, key=lambda c: center(cell_bbox(c))[idx])
    groups: list[list[dict[str, Any]]] = []
    for cell in ordered:
        value = center(cell_bbox(cell))[idx]
        if not groups:
            groups.append([cell])
            continue
        group_values = [center(cell_bbox(c))[idx] for c in groups[-1]]
        if abs(value - statistics.median(group_values)) <= threshold:
            groups[-1].append(cell)
        else:
            groups.append([cell])
    return {i: group for i, group in enumerate(groups)}


def list_tar_members(tar_path: Path, limit: int = 100) -> tuple[dict[str, int], list[str]]:
    counts: dict[str, int] = {}
    names: list[str] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            ext = Path(member.name).suffix.lower() or "<dir>"
            counts[ext] = counts.get(ext, 0) + 1
            if len(names) < limit:
                names.append(member.name)
    return counts, names


def find_structure_members(tar_path: Path, split: str = "test") -> list[str]:
    prefix = f"FinTabNet.c-Structure/{split}/"
    with tarfile.open(tar_path, "r:gz") as tf:
        return sorted(m.name for m in tf if m.name.startswith(prefix) and m.name.endswith(".xml"))


def write_failure_report(path: str | Path, step: str, command: str, error: str, can_continue: bool) -> None:
    text = f"""# TATR Experiment Failure Report

## Failed step
{step}

## Command
```text
{command}
```

## Error
```text
{error.strip()}
```

## Possible cause
The local model and data are present, but this Python environment is missing a runtime dependency required for real TATR inference.

## Human input needed
Install or provide a local/offline `transformers` package compatible with `TableTransformerForObjectDetection`, then rerun `src/baseline/run_tatr_baseline.py`.

## Can later modules continue?
{"Yes, if a real baseline_predictions.json is produced." if can_continue else "No, B/evaluation/visualization require real baseline predictions."}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


