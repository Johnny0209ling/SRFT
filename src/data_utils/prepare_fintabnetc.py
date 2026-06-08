from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path

from core.common import (
    assign_text_from_words,
    find_structure_members,
    objects_to_cells,
    parse_xml_annotation,
    structure_tar_path,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/FinTabNet.c")
    parser.add_argument("--out_manifest", default="data/FinTabNet.c/small_manifest.json")
    parser.add_argument("--out_gt", default="data/FinTabNet.c/annotations/gt_test_converted.json")
    parser.add_argument("--max_samples", type=int, default=50)
    parser.add_argument("--split", default="test")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    tar_path = structure_tar_path(data_dir)
    if not tar_path.exists():
        raise FileNotFoundError(tar_path)

    if not args.force and Path(args.out_manifest).exists() and Path(args.out_gt).exists():
        manifest = json.loads(Path(args.out_manifest).read_text(encoding="utf-8"))
        gt = json.loads(Path(args.out_gt).read_text(encoding="utf-8"))
        if len(manifest) >= args.max_samples and len(gt) >= args.max_samples:
            print(f"Reusing {args.out_manifest} ({len(manifest)} samples)")
            print(f"Reusing {args.out_gt} ({sum(len(x.get('cells', [])) for x in gt)} cells)")
            return 0

    image_dir = data_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    xml_members = find_structure_members(tar_path, args.split)[: args.max_samples]

    manifest = []
    gt = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for xml_name in xml_members:
            image_id = Path(xml_name).stem
            xml_bytes = tf.extractfile(xml_name).read()
            ann = parse_xml_annotation(xml_bytes)
            image_member = f"FinTabNet.c-Structure/images/{image_id}.jpg"
            words_member = f"FinTabNet.c-Structure/words/{image_id}_words.json"
            image_path = image_dir / f"{image_id}.jpg"
            with tf.extractfile(image_member) as src, open(image_path, "wb") as dst:
                shutil.copyfileobj(src, dst)

            words = []
            try:
                with tf.extractfile(words_member) as wf:
                    words = json.loads(wf.read().decode("utf-8"))
            except KeyError:
                words = []

            cells = objects_to_cells(ann["objects"], image_id, ann["width"], ann["height"])
            assign_text_from_words(cells, words)
            for idx, cell in enumerate(cells):
                cell["cell_id"] = f"gt_{idx:04d}"
                cell.pop("score", None)

            rel_image = image_path.as_posix()
            manifest.append({"image_id": image_id, "image_path": rel_image, "annotation_id": image_id})
            gt.append(
                {
                    "image_id": image_id,
                    "image_path": rel_image,
                    "table_bbox": ann["table_bbox"],
                    "width": ann["width"],
                    "height": ann["height"],
                    "cells": cells,
                    "raw_objects": ann["objects"],
                }
            )

    write_json(args.out_manifest, manifest)
    write_json(args.out_gt, gt)
    print(f"Wrote {args.out_manifest} ({len(manifest)} samples)")
    print(f"Wrote {args.out_gt} ({sum(len(x['cells']) for x in gt)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


