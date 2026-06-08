from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from PIL import Image

from core.common import (
    LABEL_COL,
    LABEL_ROW,
    LABEL_TABLE,
    append_log,
    objects_to_cells,
    read_json,
    resolve_model_dir,
    write_failure_report,
    write_json,
)


def load_tatr(model_dir: Path, local_files_only: bool):
    try:
        from transformers import AutoImageProcessor, TableTransformerForObjectDetection
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency `transformers`. Real TATR baseline cannot run in this Python environment."
        ) from exc

    load_dir = make_transformers_compatible_model_dir(model_dir)
    processor = AutoImageProcessor.from_pretrained(load_dir, local_files_only=local_files_only)
    model = TableTransformerForObjectDetection.from_pretrained(load_dir, local_files_only=local_files_only)
    model.eval()
    return processor, model


def make_transformers_compatible_model_dir(model_dir: Path) -> Path:
    config_path = model_dir / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    changed = False
    if (
        config.get("backbone") == "resnet18"
        and not config.get("backbone_config")
        and importlib.util.find_spec("timm") is None
    ):
        fallback = Path("models/table-transformer-structure-recognition-v1.1-fin/table-transformer-structure-recognition-v1.1-fin/config.json")
        if fallback.exists():
            with open(fallback, "r", encoding="utf-8") as f:
                fallback_config = json.load(f)
            config["backbone"] = None
            config["backbone_config"] = fallback_config.get("backbone_config")
            config["use_timm_backbone"] = False
            config["use_pretrained_backbone"] = False
            changed = True
    if config.get("dilation") is None:
        config["dilation"] = False
        changed = True
    backbone_config = config.get("backbone_config")
    if isinstance(backbone_config, dict) and backbone_config.get("dilation") is None:
        backbone_config["dilation"] = False
        changed = True
    if not changed:
        return model_dir

    patched_dir = Path("experiments/runtime_model_config") / model_dir.name
    patched_dir.mkdir(parents=True, exist_ok=True)
    with open(patched_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    patch_preprocessor_config(model_dir / "preprocessor_config.json", patched_dir / "preprocessor_config.json")
    for name in ["model.safetensors", "pytorch_model.bin", "README.md"]:
        src = model_dir / name
        dst = patched_dir / name
        if src.exists() and (not dst.exists() or src.stat().st_size != dst.stat().st_size):
            shutil.copy2(src, dst)
    return patched_dir


def patch_preprocessor_config(src: Path, dst: Path) -> None:
    with open(src, "r", encoding="utf-8") as f:
        config = json.load(f)
    size = config.get("size")
    if isinstance(size, dict) and "longest_edge" in size and "shortest_edge" not in size:
        longest = int(size["longest_edge"])
        size["shortest_edge"] = longest
        size["longest_edge"] = longest
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="models/table-transformer-structure-recognition-v1.1-fin")
    parser.add_argument("--manifest", default="data/FinTabNet.c/small_manifest.json")
    parser.add_argument("--out", default="experiments/baseline/baseline_predictions.json")
    parser.add_argument("--score_threshold", type=float, default=0.3)
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()

    command = " ".join(sys.argv)
    model_dir = resolve_model_dir(args.model_dir)
    try:
        import torch

        processor, model = load_tatr(model_dir, args.local_files_only)
    except Exception as exc:
        write_failure_report(
            "tatr_experiment_failure_report.md",
            "TATR baseline inference",
            command,
            repr(exc),
            can_continue=False,
        )
        append_log(
            "logs/run_log.md",
            f"\n## Baseline failed\n\n- Command: `{command}`\n- Error: `{repr(exc)}`\n- Failure report: `tatr_experiment_failure_report.md`\n",
        )
        print(f"Baseline failed: {exc}", file=sys.stderr)
        return 2

    manifest = read_json(args.manifest)
    predictions = []
    id2label = getattr(model.config, "id2label", {})
    for item in manifest:
        image = Image.open(item["image_path"]).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]])
        processed = processor.post_process_object_detection(
            outputs, threshold=args.score_threshold, target_sizes=target_sizes
        )[0]
        raw_objects = []
        for score, label, box in zip(processed["scores"], processed["labels"], processed["boxes"]):
            label_id = int(label.item())
            raw_objects.append(
                {
                    "bbox": [float(v) for v in box.tolist()],
                    "score": float(score.item()),
                    "label": id2label.get(label_id, str(label_id)),
                }
            )

        rows = [o for o in raw_objects if o["label"] == LABEL_ROW]
        cols = [o for o in raw_objects if o["label"] == LABEL_COL]
        cells = objects_to_cells(raw_objects, item["image_id"], image.width, image.height)
        for idx, cell in enumerate(cells):
            cell["cell_id"] = f"pred_{idx:04d}"
        table_boxes = [o["bbox"] for o in raw_objects if o["label"] == LABEL_TABLE]
        table_bbox = table_boxes[0] if table_boxes else [0, 0, image.width, image.height]
        predictions.append(
            {
                "image_id": item["image_id"],
                "image_path": item["image_path"],
                "table_bbox": table_bbox,
                "width": image.width,
                "height": image.height,
                "cells": cells,
                "raw_objects": raw_objects,
                "diagnostics": {"rows": len(rows), "columns": len(cols), "cells": len(cells)},
            }
        )

    write_json(args.out, predictions)
    append_log(
        "logs/run_log.md",
        f"\n## Baseline\n\n- Command: `{command}`\n- Model path: `{model_dir}`\n- Samples: {len(predictions)}\n- Output: `{args.out}`\n",
    )
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


