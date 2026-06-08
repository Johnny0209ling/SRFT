from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from module_a_fcsr.features import extract_numeric_features, feature_names
    from module_a_fcsr.model import CharCNNRoleClassifier
    from module_a_fcsr.role_rules import ROLE_LABELS
else:
    from .features import extract_numeric_features, feature_names
    from .model import CharCNNRoleClassifier
    from .role_rules import ROLE_LABELS


FEATURE_SETS = ["text", "text_position", "text_geometry", "full"]


def maybe_import_wandb():
    try:
        import wandb  # type: ignore

        return wandb
    except Exception:
        return None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_run_dir(root: Path, feature_set: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / "runs" / f"{stamp}_{feature_set}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def build_vocab(texts: list[str], min_freq: int = 1) -> dict[str, int]:
    counts = Counter()
    for text in texts:
        counts.update(str(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for char, count in sorted(counts.items()):
        if count >= min_freq and char not in vocab:
            vocab[char] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(ch, vocab["<unk>"]) for ch in str(text)[:max_len]]
    return ids + [0] * max(0, max_len - len(ids))


def split_by_table(df: pd.DataFrame, seed: int, train_ratio: float, val_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = sorted(df["table_id"].astype(str).unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train : n_train + n_val])
    test_ids = set(ids[n_train + n_val :])
    if not test_ids:
        test_ids = set(ids[-1:])
        train_ids.discard(ids[-1])
    return (
        df[df["table_id"].astype(str).isin(train_ids)].reset_index(drop=True),
        df[df["table_id"].astype(str).isin(val_ids)].reset_index(drop=True),
        df[df["table_id"].astype(str).isin(test_ids)].reset_index(drop=True),
    )


class RoleDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        feature_set: str,
        vocab: dict[str, int],
        label_to_id: dict[str, int],
        max_text_len: int,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.vocab = vocab
        self.label_to_id = label_to_id
        self.max_text_len = max_text_len
        self.numeric = np.asarray(
            [extract_numeric_features(row, feature_set) for row in self.frame.to_dict("records")],
            dtype=np.float32,
        )
        if self.numeric.shape[1] > 0:
            self.numeric = (self.numeric - mean) / std
        self.labels = [label_to_id[str(role)] for role in self.frame["role"].tolist()]

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        text = str(self.frame.loc[idx, "text"])
        char_ids = torch.tensor(encode_text(text, self.vocab, self.max_text_len), dtype=torch.long)
        numeric = torch.tensor(self.numeric[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return char_ids, numeric, label


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int], float]:
    model.eval()
    preds: list[int] = []
    labels: list[int] = []
    total_loss = 0.0
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        for char_ids, numeric, y in loader:
            char_ids = char_ids.to(device)
            numeric = numeric.to(device)
            y = y.to(device)
            logits = model(char_ids, numeric)
            total_loss += float(loss_fn(logits, y).item()) * len(y)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(y.cpu().tolist())
    avg_loss = total_loss / max(len(labels), 1)
    return labels, preds, avg_loss


def metrics_dict(y_true: list[int], y_pred: list[int], id_to_label: dict[int, str]) -> dict[str, Any]:
    names = [id_to_label[i] for i in range(len(id_to_label))]
    report = classification_report(y_true, y_pred, labels=list(range(len(names))), target_names=names, output_dict=True, zero_division=0)
    out: dict[str, Any] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=list(range(len(names))), zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=list(range(len(names))), zero_division=0),
        "classification_report": report,
    }
    for name in names:
        out[f"{name}_precision"] = report[name]["precision"]
        out[f"{name}_recall"] = report[name]["recall"]
        out[f"{name}_f1"] = report[name]["f1-score"]
        out[f"{name}_support"] = report[name]["support"]
    return out


def save_frame(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Char-CNN + MLP financial role classifier.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out_root", default="experiments/module_a")
    parser.add_argument("--feature_set", choices=FEATURE_SETS, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_text_len", type=int, default=96)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="tatr-module-a")
    parser.add_argument("--wandb_entity", default="")
    parser.add_argument("--run_name", default="")
    args = parser.parse_args()

    set_seed(args.seed)
    out_root = Path(args.out_root)
    run_dir = make_run_dir(out_root, args.feature_set)
    start = time.time()

    df = pd.read_csv(args.dataset, keep_default_na=False)
    df = df[df["role"].isin(ROLE_LABELS)].reset_index(drop=True)
    train_df, val_df, test_df = split_by_table(df, args.seed, 0.7, 0.15)
    save_frame(run_dir / "dataset.csv", df)
    save_frame(run_dir / "train_cells.csv", train_df)
    save_frame(run_dir / "val_cells.csv", val_df)
    save_frame(run_dir / "test_cells.csv", test_df)

    label_to_id = {label: i for i, label in enumerate(ROLE_LABELS)}
    id_to_label = {i: label for label, i in label_to_id.items()}
    vocab = build_vocab(train_df["text"].astype(str).tolist())
    train_numeric = np.asarray([extract_numeric_features(row, args.feature_set) for row in train_df.to_dict("records")], dtype=np.float32)
    if train_numeric.shape[1] > 0:
        mean = train_numeric.mean(axis=0)
        std = train_numeric.std(axis=0)
        std[std < 1e-6] = 1.0
    else:
        mean = np.asarray([], dtype=np.float32)
        std = np.asarray([], dtype=np.float32)

    train_ds = RoleDataset(train_df, args.feature_set, vocab, label_to_id, args.max_text_len, mean, std)
    val_ds = RoleDataset(val_df, args.feature_set, vocab, label_to_id, args.max_text_len, mean, std)
    test_ds = RoleDataset(test_df, args.feature_set, vocab, label_to_id, args.max_text_len, mean, std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharCNNRoleClassifier(
        vocab_size=len(vocab),
        numeric_dim=len(feature_names(args.feature_set)),
        num_classes=len(ROLE_LABELS),
    ).to(device)
    train_counts = Counter(train_ds.labels)
    weights = torch.tensor(
        [len(train_ds) / max(len(ROLE_LABELS) * train_counts.get(i, 1), 1) for i in range(len(ROLE_LABELS))],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    config = {
        "dataset": args.dataset,
        "feature_set": args.feature_set,
        "feature_names": feature_names(args.feature_set),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "max_text_len": args.max_text_len,
        "device": str(device),
        "label_to_id": label_to_id,
        "num_cells": len(df),
        "train_cells": len(train_df),
        "val_cells": len(val_df),
        "test_cells": len(test_df),
        "train_tables": int(train_df["table_id"].nunique()),
        "val_tables": int(val_df["table_id"].nunique()),
        "test_tables": int(test_df["table_id"].nunique()),
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    wandb_run = None
    wandb = maybe_import_wandb() if args.use_wandb else None
    if wandb is not None:
        init_kwargs = {"project": args.wandb_project, "name": args.run_name or run_dir.name, "config": config}
        if args.wandb_entity:
            init_kwargs["entity"] = args.wandb_entity
        try:
            wandb_run = wandb.init(**init_kwargs)
        except Exception as exc:
            wandb_run = None
            with open(run_dir / "run_log.md", "a", encoding="utf-8") as f:
                f.write(f"- wandb init skipped: {exc}\n")

    best_macro = -1.0
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    stalled = 0
    train_log: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0
        for char_ids, numeric, y in train_loader:
            char_ids = char_ids.to(device)
            numeric = numeric.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(char_ids, numeric)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        val_true, val_pred, val_loss = evaluate(model, val_loader, device)
        val_metrics = metrics_dict(val_true, val_pred, id_to_label)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_seen, 1),
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
        }
        train_log.append(row)
        if wandb_run is not None:
            wandb_run.log(row)
        if val_metrics["macro_f1"] > best_macro:
            best_macro = float(val_metrics["macro_f1"])
            best_epoch = epoch
            stalled = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            stalled += 1
        if stalled >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_true, test_pred, test_loss = evaluate(model, test_loader, device)
    test_metrics = metrics_dict(test_true, test_pred, id_to_label)
    test_metrics["test_loss"] = test_loss
    test_metrics["best_epoch"] = best_epoch
    test_metrics["runtime_seconds"] = time.time() - start

    checkpoint = {
        "state_dict": model.state_dict(),
        "config": config,
        "vocab": vocab,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "numeric_mean": mean.tolist(),
        "numeric_std": std.tolist(),
    }
    torch.save(checkpoint, run_dir / "best_model.pt")

    pd.DataFrame(train_log).to_csv(run_dir / "training_log.csv", index=False)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)

    report = classification_report(test_true, test_pred, labels=list(range(len(ROLE_LABELS))), target_names=ROLE_LABELS, zero_division=0)
    with open(run_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(test_true, test_pred, labels=list(range(len(ROLE_LABELS))))
    pd.DataFrame(cm, index=ROLE_LABELS, columns=ROLE_LABELS).to_csv(run_dir / "confusion_matrix.csv", encoding="utf-8")

    pred_df = test_df.copy()
    pred_df["pred_role"] = [id_to_label[i] for i in test_pred]
    pred_df["true_role"] = [id_to_label[i] for i in test_true]
    pred_df.to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8")

    with open(run_dir / "run_log.md", "a", encoding="utf-8") as f:
        f.write("# Module A Role Classifier Run\n\n")
        f.write(f"- Feature set: `{args.feature_set}`\n")
        f.write(f"- Model: Char-CNN + MLP fusion\n")
        f.write(f"- Best epoch: {best_epoch}\n")
        f.write(f"- Test Accuracy: {test_metrics['accuracy']:.6f}\n")
        f.write(f"- Test Macro-F1: {test_metrics['macro_f1']:.6f}\n")
        f.write(f"- Test Weighted-F1: {test_metrics['weighted_f1']:.6f}\n")
        f.write(f"- Runtime seconds: {test_metrics['runtime_seconds']:.2f}\n")
        f.write(f"- wandb: {'enabled' if wandb_run is not None else 'not used or unavailable'}\n")

    if wandb_run is not None:
        wandb_run.log({f"test/{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})
        try:
            artifact = wandb.Artifact(run_dir.name, type="module_a_run")
            for name in ["config.json", "metrics.json", "training_log.csv", "classification_report.txt", "confusion_matrix.csv", "predictions.csv", "best_model.pt"]:
                artifact.add_file(str(run_dir / name))
            wandb_run.log_artifact(artifact)
        except Exception:
            pass
        wandb_run.finish()

    summary_path = out_root / "latest_run.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"run_dir": str(run_dir), "feature_set": args.feature_set, "metrics": test_metrics}, f, ensure_ascii=False, indent=2)

    print(json.dumps({"run_dir": str(run_dir), "metrics": {k: test_metrics[k] for k in ["accuracy", "macro_f1", "weighted_f1", "best_epoch"]}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


