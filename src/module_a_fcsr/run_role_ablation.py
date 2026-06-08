from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


FEATURE_SETS = [
    ("Text only DL", "text"),
    ("Text + Position DL", "text_position"),
    ("Text + Geometry DL", "text_geometry"),
    ("Full A DL", "full"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Module A feature ablation.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out_root", default="experiments/module_a")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="tatr-module-a")
    parser.add_argument("--wandb_entity", default="")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    train_script = Path(__file__).with_name("train_role_classifier.py")
    for method, feature_set in FEATURE_SETS:
        cmd = [
            sys.executable,
            str(train_script),
            "--dataset",
            args.dataset,
            "--out_root",
            args.out_root,
            "--feature_set",
            feature_set,
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--learning_rate",
            str(args.learning_rate),
            "--seed",
            str(args.seed),
            "--run_name",
            method.replace(" ", "_").replace("+", "plus"),
        ]
        if args.use_wandb:
            cmd.extend(["--use_wandb", "--wandb_project", args.wandb_project])
            if args.wandb_entity:
                cmd.extend(["--wandb_entity", args.wandb_entity])
        subprocess.run(cmd, check=True)
        latest = json.loads((out_root / "latest_run.json").read_text(encoding="utf-8"))
        metrics = latest["metrics"]
        summary_rows.append(
            {
                "Method": method,
                "Feature Set": feature_set,
                "Text Features": "yes",
                "Position Features": "yes" if feature_set in {"text_position", "full"} else "no",
                "Geometry Features": "yes" if feature_set in {"text_geometry", "full"} else "no",
                "Accuracy": metrics["accuracy"],
                "Macro-F1": metrics["macro_f1"],
                "Weighted-F1": metrics["weighted_f1"],
                "Best Epoch": metrics["best_epoch"],
                "Run Dir": latest["run_dir"],
            }
        )

    out_csv = out_root / "role_ablation_summary.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    full_rows = [row for row in summary_rows if row["Feature Set"] == "full"]
    if full_rows:
        (out_root / "full_a_model_path.txt").write_text(str(Path(full_rows[0]["Run Dir"]) / "best_model.pt"), encoding="utf-8")
    print(out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


