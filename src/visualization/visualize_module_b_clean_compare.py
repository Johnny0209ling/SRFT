from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def resolve_image_path(project_dir: Path, image_path: str) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path
    return project_dir / path


def intersects(box: list[float], crop: tuple[int, int, int, int] | None) -> bool:
    if crop is None:
        return True
    left, top, right, bottom = crop
    return box[0] < right and box[2] > left and box[1] < bottom and box[3] > top


def shift_box(box: list[float], crop: tuple[int, int, int, int] | None) -> list[float]:
    if crop is None:
        return box
    left, top, _, _ = crop
    return [box[0] - left, box[1] - top, box[2] - left, box[3] - top]


def draw_cells(
    image: Image.Image,
    cells: list[dict],
    color: tuple[int, int, int],
    fill_alpha: int = 28,
    crop: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    if crop is not None:
        image = image.crop(crop)
    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out, "RGBA")
    fill = (*color, fill_alpha)
    outline = (*color, 235)
    for cell in cells:
        box = cell.get("corrected_bbox") or cell.get("bbox")
        if not box:
            continue
        if not intersects(box, crop):
            continue
        draw.rectangle(shift_box(box, crop), fill=fill, outline=outline, width=2)
    return out


def make_comparison(
    project_dir: Path,
    baseline: dict,
    plus_b: dict,
    out_path: Path,
    crop: tuple[int, int, int, int] | None = None,
) -> None:
    image = Image.open(resolve_image_path(project_dir, baseline["image_path"])).convert("RGB")
    left = draw_cells(image, baseline.get("cells", []), (220, 45, 45), crop=crop)
    right = draw_cells(image, plus_b.get("cells", []), (30, 120, 235), crop=crop)

    gap = 28
    top = 48
    bottom = 28
    width = left.width + right.width + gap
    height = max(left.height, right.height) + top + bottom
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    subtitle_font = load_font(14)
    note_font = load_font(12)

    draw.text((12, 16), "TATR-v1.1-Fin", fill=(220, 45, 45), font=subtitle_font)
    draw.text((left.width + gap + 12, 16), "MDSCF", fill=(30, 120, 235), font=subtitle_font)
    draw.text(
        (12, height - 22),
        "Only cell boundaries are shown: red = baseline, blue = after multi-scale structure fusion.",
        fill=(60, 60, 60),
        font=note_font,
    )

    canvas.paste(left, (0, top))
    canvas.paste(right, (left.width + gap, top))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw clean side-by-side Module B baseline comparison.")
    parser.add_argument("--project_dir", default=".")
    parser.add_argument("--baseline", default="experiments/baseline/baseline_predictions.json")
    parser.add_argument("--plus_b", default="experiments/baseline_plus_B/corrected_predictions.json")
    parser.add_argument("--out_dir", default="figures/module_b_clean_baseline_vs_plus_b")
    parser.add_argument("--max_images", type=int, default=50)
    parser.add_argument("--image_id", default="")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    baseline_records = json.loads((project_dir / args.baseline).read_text(encoding="utf-8"))
    plus_b_records = json.loads((project_dir / args.plus_b).read_text(encoding="utf-8"))
    plus_b_by_id = {record["image_id"]: record for record in plus_b_records}

    written = 0
    crop = tuple(args.crop) if args.crop else None
    for baseline in baseline_records:
        if written >= args.max_images:
            break
        if args.image_id and baseline["image_id"] != args.image_id:
            continue
        plus_b = plus_b_by_id.get(baseline["image_id"])
        if plus_b is None:
            continue
        suffix = "_module_b_clean_side_by_side.png" if crop is None else "_module_b_clean_zoom_side_by_side.png"
        make_comparison(
            project_dir,
            baseline,
            plus_b,
            project_dir / args.out_dir / f"{baseline['image_id']}{suffix}",
            crop=crop,
        )
        written += 1
    print(f"Wrote {written} clean Module B comparison visualizations to {project_dir / args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


