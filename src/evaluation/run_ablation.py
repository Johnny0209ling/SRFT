from __future__ import annotations

import argparse
from pathlib import Path

from core.common import read_json, write_json
from module_b_mdscf.run_msf_B import build_predictions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="experiments/baseline/baseline_predictions.json")
    parser.add_argument("--cache", default="experiments/msf_B/multiscale_raw_predictions.json")
    parser.add_argument("--out_dir", default="experiments/ablation")
    parser.add_argument("--fusion_iou", type=float, default=0.55)
    args = parser.parse_args()

    baseline = read_json(args.baseline)
    scale_records = read_json(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments = {
        "baseline": baseline,
        "cleaning_only": build_predictions(scale_records, "single", clean=True, iou_threshold=args.fusion_iou),
        "multiscale_nms": build_predictions(scale_records, "nms", clean=True, iou_threshold=args.fusion_iou),
        "multiscale_wbf": build_predictions(scale_records, "wbf", clean=True, iou_threshold=args.fusion_iou),
        "full_MSF_B": build_predictions(scale_records, "wbf", clean=True, iou_threshold=args.fusion_iou),
    }
    for name, records in experiments.items():
        write_json(out_dir / f"{name}.json", records)
        print(f"Wrote {out_dir / f'{name}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


