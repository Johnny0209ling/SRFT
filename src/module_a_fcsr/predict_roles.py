from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from module_a_fcsr.features import extract_numeric_features
    from module_a_fcsr.model import CharCNNRoleClassifier
else:
    from .features import extract_numeric_features
    from .model import CharCNNRoleClassifier


def encode_text(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(ch, vocab.get("<unk>", 1)) for ch in str(text)[:max_len]]
    return ids + [0] * max(0, max_len - len(ids))


def row_from_cell(record: dict[str, Any], cell: dict[str, Any], max_row: int, max_col: int) -> dict[str, Any]:
    bbox = cell.get("corrected_bbox") or cell.get("bbox") or [0, 0, 0, 0]
    return {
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
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict financial semantic roles for cells.")
    parser.add_argument("--model", required=True, help="best_model.pt from a Module A run.")
    parser.add_argument("--input_json", required=True, help="JSON records with cells.")
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--out_csv", default="")
    args = parser.parse_args()

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    vocab = checkpoint["vocab"]
    label_to_id = checkpoint["label_to_id"]
    id_to_label = {int(v): k for k, v in label_to_id.items()}
    mean = np.asarray(checkpoint["numeric_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["numeric_std"], dtype=np.float32)

    model = CharCNNRoleClassifier(
        vocab_size=len(vocab),
        numeric_dim=len(config["feature_names"]),
        num_classes=len(label_to_id),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    records = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    flat_rows = []
    with torch.no_grad():
        for record in records:
            cells = record.get("cells", [])
            max_row = max([int(c.get("row_id") or 0) for c in cells], default=0)
            max_col = max([int(c.get("col_id") or 0) for c in cells], default=0)
            for cell in cells:
                row = row_from_cell(record, cell, max_row, max_col)
                char_ids = torch.tensor([encode_text(row["text"], vocab, int(config["max_text_len"]))], dtype=torch.long)
                numeric_values = np.asarray([extract_numeric_features(row, config["feature_set"])], dtype=np.float32)
                if numeric_values.shape[1] > 0:
                    numeric_values = (numeric_values - mean) / std
                numeric = torch.tensor(numeric_values, dtype=torch.float32)
                probs = torch.softmax(model(char_ids, numeric), dim=1).squeeze(0)
                pred_id = int(torch.argmax(probs).item())
                role = id_to_label[pred_id]
                confidence = float(probs[pred_id].item())
                cell["role"] = role
                cell["role_confidence"] = confidence
                flat_rows.append({**row, "role": role, "role_confidence": confidence})

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            fieldnames = list(flat_rows[0].keys()) if flat_rows else ["image_id", "cell_id", "role", "role_confidence"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)

    print(json.dumps({"input": args.input_json, "out_json": args.out_json, "cells": len(flat_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


