from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from core.common import (
    LABEL_COL,
    LABEL_TABLE,
    area,
    cell_bbox,
    iou,
    normalize_bbox,
    objects_to_cells,
    read_json,
    resolve_model_dir,
    write_json,
)
from baseline.run_tatr_baseline import load_tatr


STRUCTURE_LABELS = [
    "table",
    "table row",
    "table column",
    "table column header",
    "table projected row header",
    "table spanning cell",
]


def parse_scales(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def remap_box(box: list[float], scale: float, width: int, height: int) -> list[float]:
    return normalize_bbox([box[0] / scale, box[1] / scale, box[2] / scale, box[3] / scale], width, height)


def run_multiscale_inference(model_dir: str, manifest_path: str, scales: list[float], score_threshold: float, local_files_only: bool):
    import torch

    processor, model = load_tatr(resolve_model_dir(model_dir), local_files_only)
    id2label = getattr(model.config, "id2label", {})
    records = []
    for item in read_json(manifest_path):
        image = Image.open(item["image_path"]).convert("RGB")
        scale_outputs = []
        for scale in scales:
            if scale == 1.0:
                scaled = image
            else:
                scaled_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
                scaled = image.resize(scaled_size, Image.Resampling.BICUBIC)
            inputs = processor(images=scaled, return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs)
            target_sizes = torch.tensor([scaled.size[::-1]])
            processed = processor.post_process_object_detection(outputs, threshold=score_threshold, target_sizes=target_sizes)[0]
            raw_objects = []
            for score, label, box in zip(processed["scores"], processed["labels"], processed["boxes"]):
                label_id = int(label.item())
                raw_objects.append(
                    {
                        "bbox": remap_box([float(v) for v in box.tolist()], scale, image.width, image.height),
                        "score": float(score.item()),
                        "label": id2label.get(label_id, str(label_id)),
                        "scale": scale,
                    }
                )
            scale_outputs.append({"scale": scale, "raw_objects": raw_objects})
        records.append(
            {
                "image_id": item["image_id"],
                "image_path": item["image_path"],
                "width": image.width,
                "height": image.height,
                "scale_outputs": scale_outputs,
            }
        )
    return records


def nms_objects(objects: list[dict], iou_threshold: float) -> list[dict]:
    kept = []
    for obj in sorted(objects, key=lambda o: float(o.get("score", 0.0)), reverse=True):
        if all(iou(obj["bbox"], other["bbox"]) <= iou_threshold for other in kept):
            kept.append(dict(obj))
    return kept


def wbf_objects(objects: list[dict], iou_threshold: float, min_votes: int = 1) -> list[dict]:
    remaining = sorted(objects, key=lambda o: float(o.get("score", 0.0)), reverse=True)
    fused = []
    while remaining:
        seed = remaining.pop(0)
        cluster = [seed]
        rest = []
        for obj in remaining:
            if iou(seed["bbox"], obj["bbox"]) >= iou_threshold:
                cluster.append(obj)
            else:
                rest.append(obj)
        remaining = rest
        if len(cluster) < min_votes:
            continue
        weights = [max(float(o.get("score", 0.0)), 1e-6) for o in cluster]
        total = sum(weights)
        box = [sum(w * o["bbox"][i] for w, o in zip(weights, cluster)) / total for i in range(4)]
        fused.append(
            {
                "bbox": box,
                "score": sum(float(o.get("score", 0.0)) for o in cluster) / len(cluster),
                "label": seed["label"],
                "votes": len(cluster),
                "source_scales": sorted({o.get("scale") for o in cluster}),
                "fusion": "wbf",
            }
        )
    return fused


def fuse_structure_objects(scale_outputs: list[dict], method: str, iou_threshold: float, min_votes: int) -> list[dict]:
    by_label = {label: [] for label in STRUCTURE_LABELS}
    for output in scale_outputs:
        for obj in output.get("raw_objects", []):
            label = obj.get("label")
            if label in by_label:
                by_label[label].append(obj)
    fused = []
    for label, objects in by_label.items():
        if method == "wbf":
            fused.extend(wbf_objects(objects, iou_threshold, min_votes))
        elif method == "nms":
            fused.extend(nms_objects(objects, iou_threshold))
        else:
            fused.extend([dict(o) for o in objects])
    return fused


def clean_cells(cells: list[dict], width: int, height: int, score_threshold: float, nms_iou_threshold: float):
    filtered = []
    for cell in cells:
        box = normalize_bbox(cell_bbox(cell), width, height)
        if float(cell.get("score", 1.0)) < score_threshold or area(box) < 4:
            continue
        new_cell = dict(cell)
        new_cell["bbox"] = box
        filtered.append(new_cell)
    kept = []
    for cell in sorted(filtered, key=lambda c: float(c.get("score", 1.0)), reverse=True):
        if all(iou(cell_bbox(cell), cell_bbox(other)) <= nms_iou_threshold for other in kept):
            kept.append(cell)
    kept.sort(key=lambda c: (c.get("row_id", 10**9), c.get("col_id", 10**9)))
    return kept


def prediction_from_objects(record: dict, raw_objects: list[dict], method_name: str, clean: bool):
    cells = objects_to_cells(raw_objects, record["image_id"], record["width"], record["height"])
    if clean:
        cells = clean_cells(cells, record["width"], record["height"], score_threshold=0.3, nms_iou_threshold=0.8)
    for idx, cell in enumerate(cells):
        cell["cell_id"] = f"pred_{idx:04d}"
    table_boxes = [o["bbox"] for o in raw_objects if o.get("label") == LABEL_TABLE]
    table_bbox = table_boxes[0] if table_boxes else [0, 0, record["width"], record["height"]]
    rows = [o for o in raw_objects if o.get("label") == "table row"]
    cols = [o for o in raw_objects if o.get("label") == LABEL_COL]
    return {
        "image_id": record["image_id"],
        "image_path": record["image_path"],
        "table_bbox": table_bbox,
        "width": record["width"],
        "height": record["height"],
        "cells": cells,
        "raw_objects": raw_objects,
        "diagnostics": {"rows": len(rows), "columns": len(cols), "cells": len(cells), "method": method_name},
    }


def build_predictions(scale_records: list[dict], method: str, clean: bool, iou_threshold: float = 0.55, min_votes: int = 1):
    predictions = []
    for record in scale_records:
        if method == "single":
            output = min(record["scale_outputs"], key=lambda o: abs(float(o["scale"]) - 1.0))
            raw_objects = output["raw_objects"]
        else:
            raw_objects = fuse_structure_objects(record["scale_outputs"], method, iou_threshold, min_votes)
        predictions.append(prediction_from_objects(record, raw_objects, f"MSF-{method}", clean))
    return predictions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="models/table-transformer-structure-recognition-v1.1-fin")
    parser.add_argument("--manifest", default="data/FinTabNet.c/small_manifest.json")
    parser.add_argument("--out", default="experiments/baseline_plus_B/corrected_predictions.json")
    parser.add_argument("--cache", default="experiments/msf_B/multiscale_raw_predictions.json")
    parser.add_argument("--scales", default="0.85,1.0,1.15")
    parser.add_argument("--method", choices=["single", "nms", "wbf"], default="wbf")
    parser.add_argument("--score_threshold", type=float, default=0.3)
    parser.add_argument("--fusion_iou", type=float, default=0.55)
    parser.add_argument("--min_votes", type=int, default=1)
    parser.add_argument("--disable_cleaning", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--force_infer", action="store_true")
    args = parser.parse_args()

    cache_path = Path(args.cache)
    if cache_path.exists() and not args.force_infer:
        scale_records = read_json(cache_path)
    else:
        scale_records = run_multiscale_inference(
            args.model_dir,
            args.manifest,
            parse_scales(args.scales),
            args.score_threshold,
            args.local_files_only,
        )
        write_json(cache_path, scale_records)
    predictions = build_predictions(
        scale_records,
        args.method,
        clean=not args.disable_cleaning,
        iou_threshold=args.fusion_iou,
        min_votes=args.min_votes,
    )
    write_json(args.out, predictions)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


