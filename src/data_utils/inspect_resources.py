from __future__ import annotations

import argparse
from pathlib import Path

from core.common import is_lfs_pointer, list_tar_members, resolve_model_dir


def human_size(n: int) -> str:
    value = float(n)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{n} B"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="models/table-transformer-structure-recognition-v1.1-fin")
    parser.add_argument("--data_dir", default="data/FinTabNet.c")
    parser.add_argument("--out", default="logs/resource_check.md")
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model_dir)
    data_dir = Path(args.data_dir)
    required = ["config.json", "model.safetensors", "preprocessor_config.json"]
    model_status = {name: (model_dir / name).exists() for name in required}

    files = sorted([p for p in data_dir.rglob("*") if p.is_file()], key=lambda p: str(p)) if data_dir.exists() else []
    total_size = sum(p.stat().st_size for p in files)
    lfs_pointers = [str(p) for p in files if is_lfs_pointer(p)]

    tar_summaries = []
    for tar_name in ["FinTabNet.c-Structure.tar.gz", "FinTabNet.c-PDF_Annotations.tar.gz"]:
        tar_path = data_dir / tar_name
        if tar_path.exists() and not is_lfs_pointer(tar_path):
            counts, names = list_tar_members(tar_path, 100)
            tar_summaries.append((tar_name, human_size(tar_path.stat().st_size), counts, names))
        else:
            tar_summaries.append((tar_name, "missing or LFS pointer", {}, []))

    lines = [
        "# Resource Check",
        "",
        f"- Model input path: `{args.model_dir}`",
        f"- Resolved model path: `{model_dir}`",
        f"- Data path: `{data_dir}`",
        "",
        "## Model Files",
    ]
    for name, ok in model_status.items():
        size = human_size((model_dir / name).stat().st_size) if ok else "missing"
        lines.append(f"- `{name}`: {'OK' if ok else 'MISSING'} ({size})")

    lines.extend(
        [
            "",
            "## Data Directory",
            f"- Exists: {data_dir.exists()}",
            f"- File count: {len(files)}",
            f"- Total file size: {human_size(total_size)}",
            f"- LFS pointer files: {len(lfs_pointers)}",
            "",
            "## First 100 Files",
        ]
    )
    for p in files[:100]:
        lines.append(f"- `{p.relative_to(data_dir)}` ({human_size(p.stat().st_size)})")

    lines.extend(["", "## Archive Summaries"])
    for name, size, counts, names in tar_summaries:
        lines.append(f"### {name}")
        lines.append(f"- Size: {size}")
        lines.append(f"- Member counts by extension: `{counts}`")
        lines.append("- First members:")
        for member in names[:100]:
            lines.append(f"  - `{member}`")

    lines.extend(
        [
            "",
            "## Resource Verdict",
            f"- Model complete: {all(model_status.values())}",
            f"- Structure archive present: {(data_dir / 'FinTabNet.c-Structure.tar.gz').exists()}",
            f"- PDF annotation archive present: {(data_dir / 'FinTabNet.c-PDF_Annotations.tar.gz').exists()}",
            f"- Real LFS content: {len(lfs_pointers) == 0}",
        ]
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0 if all(model_status.values()) and data_dir.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())


