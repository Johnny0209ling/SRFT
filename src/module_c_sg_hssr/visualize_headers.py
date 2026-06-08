from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def draw(record: dict, out_path: Path) -> None:
    img = Image.open(record["image_path"]).convert("RGB")
    canvas = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default()
    for cell in record.get("cells", []):
        box = cell.get("corrected_bbox") or cell.get("bbox") or [0, 0, 0, 0]
        is_header = bool(cell.get("is_column_header"))
        colspan = int(cell.get("colspan") or 1)
        role = cell.get("role", "")
        color = (25, 118, 210, 90) if is_header else (46, 125, 50, 45)
        outline = (13, 71, 161, 220) if is_header else (46, 125, 50, 150)
        if colspan > 1:
            color = (245, 124, 0, 110)
            outline = (230, 81, 0, 230)
        canvas.rectangle(box, fill=color, outline=outline, width=2)
        label = f"{role} c{colspan}"
        canvas.text((box[0] + 2, box[1] + 2), label, fill=(0, 0, 0, 255), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize Module C header/colspan output.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_images", type=int, default=20)
    args = parser.parse_args()

    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    for record in records[: args.max_images]:
        draw(record, out_dir / f"{record['image_id']}_module_c.png")
    print(f"Wrote visualizations to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


